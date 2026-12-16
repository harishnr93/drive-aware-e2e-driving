"""Phase 9: a competent driver from target points + DAgger.

Per seed:
  iter 0  train model B with the GPS-style target point (B-TP) on the expert data;
  iter i  drive the current policy on fresh maps (seeds 7000+), label every 3rd visited state
          with the expert's trajectory from a snapshotted simulator (data/dagger.py), aggregate
          with all earlier data, retrain from the frozen model-A encoder.
Every policy is scored closed-loop on ``val``; the final and the iteration-0 policies are also
evaluated on the 150 ``test_id`` routes (same scenarios as Phases 5 and 8).
Each step is cached, so ``--run-dir`` resumes.

Prerequisite (once): python scripts/add_target_points.py data/expert_v2/train data/expert_v2/val

Usage:  python scripts/run_dagger.py [--seeds 0] [--iters 3] [--routes 120] [--workers 8]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from driveaware.core.config import load_config
from driveaware.core.logging import setup_logging
from driveaware.core.run import REPO_ROOT, create_run_dir
from driveaware.data.collection import EpisodeRequest, NoiseConfig, plan_requests, save_episode
from driveaware.data.dagger import DaggerConfig, collect_dagger_episode
from driveaware.data.storage import consolidate_split
from driveaware.evaluation.closed_loop import AgentSpec, _make_agent, evaluate, summarize
from driveaware.sim.lightweight.env import LightweightDrivingSim, SimConfig
from driveaware.sim.lightweight.scenario import BENCHMARKS, ScenarioSpec
from driveaware.training.bc import TrainConfig
from driveaware.training.temporal import train_temporal

EXPERT_ROOT = REPO_ROOT / "data/expert_v2"
DAGGER_ROOT = REPO_ROOT / "data/dagger_v2"
A_RUNS = {
    0: "20261102-220948_model_a_v2_seed0",
    1: "20261102-222331_model_a_v2_seed1",
    2: "20261102-223742_model_a_v2_seed2",
}
DAGGER_MAP_START = 7000  # reserved range, disjoint from all other splits
FAILURE_KEYS = ("collision", "off_road", "route_deviation", "red_light", "stall")


@dataclass
class DaggerRunConfig:
    seeds: list[int]
    iters: int
    routes: int
    workers: int
    label_every: int = 3


def base_spec() -> ScenarioSpec:
    cfg = yaml.safe_load((REPO_ROOT / "configs/data/expert_v2.yaml").read_text())
    return ScenarioSpec(
        0,
        0,
        0,
        route_length=cfg["route_length"],
        max_duration=cfg["max_duration"],
        map=BENCHMARKS["v2"],
    )


# --- collection (worker side) ---------------------------------------------------------------

_W: dict[str, Any] = {}


def _collect(args: tuple[EpisodeRequest, str, DaggerConfig, str]) -> dict:
    req, ckpt, cfg, out_dir = args
    stem = Path(out_dir) / f"{req.split}_{req.episode_id:05d}"
    if stem.with_suffix(".npz").exists():
        return json.loads(stem.with_suffix(".json").read_text())
    if _W.get("ckpt") != ckpt:
        _W.update(
            ckpt=ckpt,
            policy=_make_agent(AgentSpec("policy", ckpt)),
            sim=LightweightDrivingSim(SimConfig()),
            label_sim=LightweightDrivingSim(SimConfig(render=False)),
        )
    data = collect_dagger_episode(req, _W["policy"], cfg, _W["sim"], _W["label_sim"])
    save_episode(data, out_dir)
    return data.meta


def collect_iteration(seed: int, it: int, ckpt: Path, cfg: DaggerRunConfig, log) -> Path:
    split = f"dagger_s{seed}_i{it}"
    out = DAGGER_ROOT / f"seed{seed}" / f"iter{it}" / "episodes"
    out.mkdir(parents=True, exist_ok=True)
    maps_per_iter = cfg.routes // 3
    first = DAGGER_MAP_START + 1000 * seed + maps_per_iter * (it - 1)
    reqs = plan_requests(
        split,
        list(range(first, first + maps_per_iter)),
        3,
        base_spec(),
        NoiseConfig(episode_prob=0.0),
        dataset_seed=seed,
    )
    dcfg = DaggerConfig(label_every=cfg.label_every)
    jobs = [(r, str(ckpt), dcfg, str(out)) for r in reqs]
    t0 = time.perf_counter()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with ProcessPoolExecutor(max_workers=cfg.workers) as pool:
        metas = list(pool.map(_collect, jobs, chunksize=1))
    log.info(
        "seed %d iter %d: collected %d episodes, %d labels, policy failure %.2f, "
        "takeover fraction %.3f (%.0f s)",
        seed,
        it,
        len(metas),
        sum(m["num_labelled"] for m in metas),
        np.mean([m["policy_failure"] for m in metas]),
        np.mean([m["takeover_fraction"] for m in metas]),
        time.perf_counter() - t0,
    )
    return out


# --- aggregation + training -----------------------------------------------------------------


def aggregate(seed: int, it: int, log) -> Path:
    """data/dagger_v2/seed{s}/agg{i}/ with train_* (expert + dagger iters 1..i) and val."""
    root = DAGGER_ROOT / f"seed{seed}" / f"agg{it}"
    split = root / f"train_dagger_s{seed}_i{it}"  # unique name: features are cached by name
    if (split / "frames.npz").exists():
        return root
    ep_dir = split / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    sources = [EXPERT_ROOT / "train" / "episodes"] + [
        DAGGER_ROOT / f"seed{seed}" / f"iter{k}" / "episodes" for k in range(1, it + 1)
    ]
    for src in sources:
        for f in src.iterdir():
            link = ep_dir / f.name
            if not link.exists():
                link.symlink_to(f.resolve())
    if not (root / "val").exists():
        (root / "val").symlink_to((EXPERT_ROOT / "val").resolve())
    # Expert episodes predate target points: take them from the augmented expert split.
    summary = consolidate_split(split, target_points=expert_target_points())
    log.info(
        "seed %d agg %d: %d episodes, %d labels",
        seed,
        it,
        summary["num_episodes"],
        summary["num_labelled"],
    )
    return root


def expert_target_points() -> dict[str, np.ndarray]:
    """Per-episode target points of the expert split (added by add_target_points.py)."""
    with np.load(EXPERT_ROOT / "train" / "frames.npz") as z:
        if "target_point" not in z.files:
            raise RuntimeError("run scripts/add_target_points.py on data/expert_v2 first")
        tp = z["target_point"]
    exp = json.loads((EXPERT_ROOT / "train" / "episodes.json").read_text())
    return {e["file"]: tp[e["start"] : e["end"]] for e in exp["episodes"]}


def train_policy(seed: int, data_root: Path, train_split: str, name: str) -> Path:
    enc = REPO_ROOT / "experiments" / A_RUNS[seed] / "best.pt"
    cfg = load_config(
        TrainConfig,
        REPO_ROOT / "configs/training/model_b.yaml",
        {
            "name": name,
            "seed": seed,
            "data_root": str(data_root),
            "train_split": train_split,
            "encoder_checkpoint": str(enc),
            "temporal.target_point": True,
        },
    )
    runs = sorted(REPO_ROOT.glob(f"experiments/*_{name}_seed{seed}"))
    if runs and (runs[-1] / "best.pt").exists() and (runs[-1] / "result.json").exists():
        return runs[-1] / "best.pt"
    run_dir = create_run_dir(f"{name}_seed{seed}", cfg)
    train_temporal(cfg, run_dir)
    return run_dir / "best.pt"


# --- evaluation -----------------------------------------------------------------------------


def scenarios(name: str) -> list[ScenarioSpec]:
    from driveaware.evaluation.closed_loop import scenario_set

    cfg = yaml.safe_load((REPO_ROOT / "configs/evaluation/closed_loop_v2.yaml").read_text())
    sc = cfg["sets"][name]
    maps = list(range(sc["map_seed_start"], sc["map_seed_start"] + sc["num_maps"]))
    return scenario_set(name, maps, sc["routes_per_map"], base_spec(), cfg["seed"])


def closed_loop(ckpt: Path, set_name: str, run_dir: Path, workers: int, log) -> dict:
    f = run_dir / f"episodes_{ckpt.parent.name}_{set_name}.json"
    if f.exists():
        rows = json.loads(f.read_text())
    else:
        rows = evaluate(scenarios(set_name), AgentSpec("policy", str(ckpt)), workers)
        f.write_text(json.dumps(rows))
    s = summarize(rows)
    s["failure_rate"] = float(
        np.mean([any(r.get(f"n_{k}", 0) > 0 for k in FAILURE_KEYS) for r in rows])
    )
    log.info(
        "%s %s: completion %.3f success %.3f failure %.3f collision %.3f DS %.3f",
        ckpt.parent.name,
        set_name,
        s["route_completion"],
        s["success_rate"],
        s["failure_rate"],
        s["collision_episode_rate"],
        s["driving_score"],
    )
    return s


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="*", default=[0])
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--routes", type=int, default=120, help="DAgger routes per iteration")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--no-test", action="store_true")
    args = parser.parse_args()
    cfg = DaggerRunConfig(args.seeds, args.iters, args.routes, args.workers)
    run_dir = Path(args.run_dir) if args.run_dir else create_run_dir("dagger", cfg)
    log = setup_logging(run_dir)
    results: dict = {"config": cfg.__dict__, "seeds": {}}
    for seed in args.seeds:
        res: dict = {"iters": {}}
        ckpt = train_policy(seed, EXPERT_ROOT, "train", "model_b_tp_i0")
        res["iters"][0] = {
            "checkpoint": str(ckpt),
            "val": closed_loop(ckpt, "val", run_dir, args.workers, log),
        }
        ckpts = [ckpt]
        for it in range(1, args.iters + 1):
            collect_iteration(seed, it, ckpts[-1], cfg, log)
            root = aggregate(seed, it, log)
            ck = train_policy(seed, root, f"train_dagger_s{seed}_i{it}", f"model_b_dagger_i{it}")
            ckpts.append(ck)
            res["iters"][it] = {
                "checkpoint": str(ck),
                "val": closed_loop(ck, "val", run_dir, args.workers, log),
            }
            (run_dir / "results.json").write_text(
                json.dumps(
                    results | {"seeds": {**results["seeds"], seed: res}}, indent=1, default=str
                )
            )
        if not args.no_test:
            res["test_id"] = {
                k: closed_loop(ckpts[k], "test_id", run_dir, args.workers, log)
                for k in (0, len(ckpts) - 1)
            }
        results["seeds"][seed] = res
        (run_dir / "results.json").write_text(json.dumps(results, indent=1, default=str))
    log.info("done: %s", run_dir)


if __name__ == "__main__":
    main()
