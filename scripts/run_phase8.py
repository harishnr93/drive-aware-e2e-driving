"""Phase 8: risk-adaptive control in closed loop (RQ5 / H4), protocol in docs/phase8_protocol.md.

Stages (each cached in the run directory, so an interrupted run resumes with ``--run-dir``):
1. fit triggers per seed (head from Phase 6; heuristic and oracle refitted as in Phase 6) and
   check the refit against the Phase 6 calibration parameters;
2. selection grid on val + intro_val: D over FPR x cap, and the constant slowdown over k;
3. choose the operating point (max driving score; ties -> fewer interventions/km) and match k;
4. test_id x 3 seeds for C, D, S, H, O (+ the full D grid on test, exploratory);
5. paired statistics and the H4 verdict.

Usage:  python scripts/run_phase8.py [--seeds 0 1 2] [--workers 6] [--run-dir DIR] [--quick N]
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import yaml

from driveaware.adaptation.agent import AdaptSpec
from driveaware.adaptation.triggers import fit_triggers, load_artifacts, save_artifacts
from driveaware.core.logging import setup_logging
from driveaware.core.run import REPO_ROOT, create_run_dir
from driveaware.core.seeding import seed_everything
from driveaware.evaluation.closed_loop import AgentSpec, _run, bootstrap_ci, scenario_set
from driveaware.introspection import data as D
from driveaware.introspection.rollouts import load_rollouts
from driveaware.sim.lightweight.scenario import BENCHMARKS, ScenarioSpec

EVAL_CONFIG = REPO_ROOT / "configs/evaluation/closed_loop_v2.yaml"
# Pinned runs: the policies and heads of Phases 5-7 (benchmark v2).
B_RUNS = {
    0: "20261102-225055_model_b_h4_v2_seed0",
    1: "20261102-225320_model_b_h4_v2_seed1",
    2: "20261103-100750_model_b_h4_v2_seed2",
}
A_RUNS = {
    0: "20261102-220948_model_a_v2_seed0",
    1: "20261102-222331_model_a_v2_seed1",
    2: "20261102-223742_model_a_v2_seed2",
}
PHASE6_RUN = "20261103-123352_introspection_v2"
PHASE5_RUN = "20261103-101001_closed_loop_test_id_v2"

FPRS = (0.05, 0.10, 0.20)
CAPS = (5.0, 3.0, 0.0)
# 0.925-0.975 added after the smoke run (deviation log): slowing this policy compounds, so
# k = 0.9 already loses ~40% of the mean speed and 0.9-1.0 needs finer steps.
SLOWDOWNS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.925, 0.95, 0.975)
SPEED_MATCH_TOL = 0.03  # relative; one refinement run if the interpolated k misses
SELECTION_SETS = ("val", "intro_val")
FAILURE_KEYS = ("collision", "off_road", "route_deviation", "red_light", "stall")
TIE = 0.005


@dataclass
class Phase8Config:
    seeds: list[int]
    workers: int
    fprs: tuple = FPRS
    caps: tuple = CAPS
    slowdowns: tuple = SLOWDOWNS
    selection_sets: tuple = SELECTION_SETS
    test_set: str = "test_id"
    quick: int = 0  # >0: only the first N routes per set (smoke runs, never reported)
    extra: dict = field(default_factory=dict)


def scenarios(name: str, quick: int = 0) -> list[ScenarioSpec]:
    cfg = yaml.safe_load(EVAL_CONFIG.read_text())
    sc = cfg["sets"][name]
    base = ScenarioSpec(
        0,
        0,
        0,
        route_length=cfg["route_length"],
        max_duration=cfg["max_duration"],
        map=BENCHMARKS[cfg.get("benchmark", "v1")],
    )
    maps = list(range(sc["map_seed_start"], sc["map_seed_start"] + sc["num_maps"]))
    out = scenario_set(name, maps, sc["routes_per_map"], base, cfg["seed"])
    return out[:quick] if quick else out


def is_failure(r: dict) -> bool:
    return any(r.get(f"n_{k}", 0) > 0 for k in FAILURE_KEYS)


# --- stage 1: triggers ----------------------------------------------------------------------


def fit_seed(seed: int, run_dir: Path, log) -> Path:
    path = run_dir / f"triggers_seed{seed}.pkl"
    if path.exists():
        return path
    seed_everything(seed)
    data = REPO_ROOT / "data/introspection" / B_RUNS[seed]
    eps = {n: load_rollouts(sorted((data / n).glob("*.npz"))) for n in ("intro_train", "intro_cal")}
    feats = np.load(REPO_ROOT / "experiments" / A_RUNS[seed] / "features/train.npy", mmap_mode="r")
    rng = np.random.default_rng(seed)  # same draw as scripts/run_introspection.py
    pick = np.sort(rng.choice(len(feats), size=min(50_000, len(feats)), replace=False))
    novelty = D.NoveltyModel.fit(np.asarray(feats[pick]))
    head = REPO_ROOT / "experiments" / PHASE6_RUN / f"introspection_head_seed{seed}.pt"
    art = fit_triggers(eps["intro_train"], eps["intro_cal"], head, novelty, FPRS)
    # Sanity: the refit must reproduce Phase 6 (same data, same procedure).
    p6 = json.loads(
        (REPO_ROOT / "experiments" / PHASE6_RUN / f"results_seed{seed}.json").read_text()
    )
    check = {
        "head_threshold_10pct": (art["head"]["thresholds"][0.10], art["head"]["phase6_threshold"]),
    }
    for kind, name in (("heuristic", "all heuristics"), ("oracle", "oracle (privileged)")):
        ref = p6["predictors"][name]
        check[f"{kind}_platt"] = (
            (art[kind]["calibration"].a, art[kind]["calibration"].c),
            (ref["calibration"]["a"], ref["calibration"]["c"]),
        )
        check[f"{kind}_threshold_10pct"] = (
            art[kind]["thresholds"][0.10],
            ref["event_level"]["threshold"],
        )
    art["phase6_check"] = check
    log.info("seed %d trigger refit vs Phase 6: %s", seed, check)
    save_artifacts(art, path)
    return path


# --- running arms ---------------------------------------------------------------------------


def spec_for(seed: int, adapt: AdaptSpec | None) -> AgentSpec:
    ckpt = REPO_ROOT / "experiments" / B_RUNS[seed] / "best.pt"
    return AgentSpec("policy", str(ckpt), adapt=adapt)


class Runner:
    """Runs (label, seed, set) batches through one process pool; caches rows as JSON."""

    def __init__(self, run_dir: Path, workers: int, quick: int, log) -> None:
        self.dir = run_dir / "episodes"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.workers, self.quick, self.log = workers, quick, log
        self.pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None

    def close(self) -> None:
        if self.pool is not None:
            self.pool.shutdown()

    def rows(self, label: str, seed: int, set_name: str, adapt: AdaptSpec | None) -> list[dict]:
        f = self.dir / f"{label}__seed{seed}__{set_name}.json"
        if f.exists():
            return json.loads(f.read_text())
        t0 = time.perf_counter()
        spec = spec_for(seed, adapt)
        jobs = [(s, spec) for s in scenarios(set_name, self.quick)]
        out = list(self.pool.map(_run, jobs)) if self.pool else [_run(j) for j in jobs]
        f.write_text(json.dumps(out))
        self.log.info(
            "%-28s seed %d %-9s %3d eps  fail %.3f  DS %.3f  v %.2f  %.0fs",
            label,
            seed,
            set_name,
            len(out),
            np.mean([is_failure(r) for r in out]),
            np.mean([r["driving_score"] for r in out]),
            np.mean([r["mean_speed"] for r in out]),
            time.perf_counter() - t0,
        )
        return out

    def pooled(self, label, seeds, sets, adapt_fn) -> list[dict]:
        out = []
        for s in seeds:
            for n in sets:
                out += [dict(r, seed=s, set=n) for r in self.rows(label, s, n, adapt_fn(s))]
        return out


# --- metrics --------------------------------------------------------------------------------


def arm_summary(rows: list[dict], ref: list[dict] | None = None) -> dict:
    km = sum(r["distance_km"] for r in rows)
    dur = sum(r["duration_s"] for r in rows)
    fail = np.array([is_failure(r) for r in rows], float)
    coll = np.array([r.get("n_collision", 0) > 0 for r in rows], float)
    out = {
        "episodes": len(rows),
        "failure_rate": float(fail.mean()),
        "failure_rate_ci95": bootstrap_ci(fail),
        "collision_rate": float(coll.mean()),
        "route_completion": float(np.mean([r["completion"] for r in rows])),
        "success_rate": float(np.mean([r["outcome"] == "ROUTE_COMPLETE" for r in rows])),
        "driving_score": float(np.mean([r["driving_score"] for r in rows])),
        "mean_speed": float(np.mean([r["mean_speed"] for r in rows])),
        "distance_km": km,
    }
    if "n_interventions" in rows[0]:
        n_int = sum(r["n_interventions"] for r in rows)
        out["interventions_per_km"] = n_int / km if km > 0 else None
        out["caution_time_fraction"] = sum(r["caution_time_s"] for r in rows) / max(dur, 1e-9)
        out["caution_episodes_per_km"] = (
            sum(r["n_caution_episodes"] for r in rows) / km if km > 0 else None
        )
        if ref is not None:  # interventions on routes the unmodified policy drove cleanly
            clean = [
                a
                for a, c in zip(rows, ref, strict=True)
                if c["outcome"] == "ROUTE_COMPLETE" and not is_failure(c)
            ]
            km_c = sum(r["distance_km"] for r in clean)
            out["clean_routes"] = len(clean)
            out["unnecessary_interventions_per_km"] = (
                sum(r["n_interventions"] for r in clean) / km_c if km_c > 0 else None
            )
            out["clean_routes_with_intervention"] = (
                float(np.mean([r["n_interventions"] > 0 for r in clean])) if clean else None
            )
    return out


def paired(a: list[dict], b: list[dict]) -> dict:
    key = [(r["seed"], r["map_seed"], r["route_seed"]) for r in a]
    assert key == [(r["seed"], r["map_seed"], r["route_seed"]) for r in b], "rows not paired"
    out = {}
    metrics = {
        "failure": lambda r: float(is_failure(r)),
        "collision": lambda r: float(r.get("n_collision", 0) > 0),
        "completion": lambda r: r["completion"],
        "driving_score": lambda r: r["driving_score"],
        "mean_speed": lambda r: r["mean_speed"],
    }
    for name, fn in metrics.items():
        d = np.array([fn(x) - fn(y) for x, y in zip(a, b, strict=True)])
        out[name] = {"mean": float(d.mean()), "ci95": bootstrap_ci(d, 10_000, 0)}
    return out


def per_seed(rows: list[dict], seeds) -> dict:
    return {s: arm_summary([r for r in rows if r["seed"] == s]) for s in seeds}


# --- main -----------------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--run-dir", default=None, help="resume an existing run directory")
    parser.add_argument("--quick", type=int, default=0, help="first N routes per set (smoke)")
    parser.add_argument("--no-test-grid", action="store_true")
    args = parser.parse_args()
    cfg = Phase8Config(args.seeds, args.workers, quick=args.quick)
    run_dir = Path(args.run_dir) if args.run_dir else create_run_dir("phase8", cfg)
    log = setup_logging(run_dir)
    seeds = args.seeds
    arts = {s: fit_seed(s, run_dir, log) for s in seeds}
    runner = Runner(run_dir, args.workers, args.quick, log)
    res: dict = {"config": asdict(cfg), "phase6_check": {}}
    for s in seeds:
        res["phase6_check"][s] = load_artifacts(arts[s])["phase6_check"]

    def adapt(trigger, fpr, cap):
        return lambda s: AdaptSpec(trigger, str(arts[s]), fpr, cap)

    def slow(k):
        return lambda s: AdaptSpec(speed_scale=k)

    try:
        # --- stage 2: selection grid --------------------------------------------------------
        sel = {}
        sel["C"] = runner.pooled("C", seeds, SELECTION_SETS, lambda s: None)
        for fpr in FPRS:
            for cap in CAPS:
                lab = f"D_fpr{fpr:.2f}_cap{cap:g}"
                sel[lab] = runner.pooled(lab, seeds, SELECTION_SETS, adapt("head", fpr, cap))
        for k in SLOWDOWNS:
            sel[f"S_k{k:.2f}"] = runner.pooled(f"S_k{k:.2f}", seeds, SELECTION_SETS, slow(k))
        res["selection"] = {lab: arm_summary(r, sel["C"]) for lab, r in sel.items()}

        # --- stage 3: choose operating point and matched slowdown ---------------------------
        grid = {lab: v for lab, v in res["selection"].items() if lab.startswith("D_")}
        best_ds = max(v["driving_score"] for v in grid.values())
        cands = [lab for lab, v in grid.items() if v["driving_score"] >= best_ds - TIE]
        chosen = min(cands, key=lambda lab: grid[lab]["interventions_per_km"])
        fpr = float(chosen.split("_fpr")[1].split("_")[0])
        cap = float(chosen.split("_cap")[1])
        target_v = grid[chosen]["mean_speed"]
        pts = {k: res["selection"][f"S_k{k:.2f}"]["mean_speed"] for k in SLOWDOWNS}
        pts[1.0] = res["selection"]["C"]["mean_speed"]

        def interp_k() -> float:
            ks = np.array(sorted(pts, key=pts.get))
            return float(np.interp(target_v, [pts[k] for k in ks], ks))

        k_star = round(interp_k(), 3)
        match = {"target_speed": target_v, "steps": []}
        for _ in range(2):  # check the interpolated k on the selection set; refine once
            rows = runner.pooled(f"S_k{k_star:.3f}", seeds, SELECTION_SETS, slow(k_star))
            pts[k_star] = arm_summary(rows)["mean_speed"]
            match["steps"].append({"k": k_star, "mean_speed": pts[k_star]})
            if abs(pts[k_star] - target_v) <= SPEED_MATCH_TOL * target_v:
                break
            k_star = round(interp_k(), 3)
        # Use the run k whose selection-set speed is closest to D's (never an unverified k).
        k_star = min(match["steps"], key=lambda st: abs(st["mean_speed"] - target_v))["k"]
        res["choice"] = {"label": chosen, "fpr": fpr, "cap": cap, "k_matched": k_star}
        res["speed_match"] = match
        log.info(
            "chosen %s (fpr %.2f cap %g); matched k = %.3f %s", chosen, fpr, cap, k_star, match
        )

        # --- stage 4: test ------------------------------------------------------------------
        ts = [cfg.test_set]
        test = {
            "C": runner.pooled("C", seeds, ts, lambda s: None),
            "D": runner.pooled(f"D_fpr{fpr:.2f}_cap{cap:g}", seeds, ts, adapt("head", fpr, cap)),
            "S": runner.pooled(f"S_k{k_star:.3f}", seeds, ts, slow(k_star)),
            "H": runner.pooled(
                f"H_fpr{fpr:.2f}_cap{cap:g}", seeds, ts, adapt("heuristic", fpr, cap)
            ),
            "O": runner.pooled(f"O_fpr{fpr:.2f}_cap{cap:g}", seeds, ts, adapt("oracle", fpr, cap)),
        }
        res["test"] = {arm: arm_summary(r, test["C"]) for arm, r in test.items()}
        res["test_per_seed"] = {arm: per_seed(r, seeds) for arm, r in test.items()}
        res["paired"] = {
            f"{a}-{b}": paired(test[a], test[b])
            for a, b in (("D", "C"), ("D", "S"), ("D", "H"), ("D", "O"), ("S", "C"))
        }
        fd = res["paired"]
        supported = fd["D-C"]["failure"]["ci95"][1] < 0 and fd["D-S"]["failure"]["ci95"][1] < 0
        res["h4_supported"] = bool(supported)

        # Arm C must reproduce the Phase 5 episodes exactly (same policy, same simulator).
        repro = {}
        for s in seeds:
            f = REPO_ROOT / "experiments" / PHASE5_RUN / f"episodes_{B_RUNS[s]}.json"
            c = [r for r in test["C"] if r["seed"] == s]
            if f.exists() and not args.quick:
                p5 = json.loads(f.read_text())
                repro[s] = float(
                    np.max(
                        np.abs(
                            np.array([r["completion"] for r in p5])
                            - np.array([r["completion"] for r in c])
                        )
                    )
                )
        res["arm_c_vs_phase5_max_completion_diff"] = repro
        log.info("arm C vs Phase 5: %s", repro)
        log.info("test: %s", json.dumps(res["test"], indent=1, default=str))
        log.info("paired: %s", json.dumps(res["paired"], indent=1, default=str))
        log.info("H4 supported: %s", supported)
        (run_dir / "results.json").write_text(json.dumps(res, indent=1, default=str))

        # --- exploratory: the whole D grid on test (cost-benefit curve, not used for choice) ---
        if not args.no_test_grid:
            res["test_grid"] = {}
            for f_ in FPRS:
                for c_ in CAPS:
                    lab = f"D_fpr{f_:.2f}_cap{c_:g}"
                    rows = runner.pooled(lab, seeds, ts, adapt("head", f_, c_))
                    res["test_grid"][lab] = arm_summary(rows, test["C"])
                    res["test_grid"][lab]["vs_C"] = paired(rows, test["C"])
            (run_dir / "results.json").write_text(json.dumps(res, indent=1, default=str))
    finally:
        runner.close()
    log.info("done: %s", run_dir)


if __name__ == "__main__":
    main()
