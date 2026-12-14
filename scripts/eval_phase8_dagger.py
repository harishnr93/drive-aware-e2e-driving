"""Phase 8 on the competent (DAgger) driver: does acting on the alarm still help? (exploratory)

Same arms and planner as Phase 8, but the policy is the Phase 9 DAgger driver (iteration 3) and
the triggers are fitted from its own introspection run (``run_introspection.py --tag dagger``).
Not pre-registered: one seed, test set only, and a few operating points side by side, because a
driver that rarely fails pays the price of a stop on every false alarm.

Arms:
  C          the DAgger policy
  D_f05_c0   head trigger, 5% FPR, stop        (the Phase 8 choice, unchanged)
  D_f05_c3   head trigger, 5% FPR, cap 3 m/s
  D_f01_c0   head trigger, 1% FPR, stop        (stricter alarm budget)
  D_f01_c3   head trigger, 1% FPR, cap 3 m/s
  S_k0.95    constant slowdown, k = 0.95

    python scripts/eval_phase8_dagger.py --seeds 0 --workers 6
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_phase8 as P8  # noqa: E402
from driveaware.adaptation.agent import AdaptSpec  # noqa: E402
from driveaware.core.run import create_run_dir  # noqa: E402

DAGGER_RUNS = {0: "20261213-181123_model_b_dagger_i3_seed0"}
INTRO_RUN = "20261213-184913_introspection_v2_dagger"
FPRS = (0.01, 0.02, 0.05, 0.10, 0.20)


@dataclass(frozen=True)
class DaggerPhase8Config:
    seeds: list[int]
    workers: int
    set: str
    policy_runs: dict
    introspection_run: str


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--set", default="test_id")
    ap.add_argument("--run-dir", type=Path, default=None)
    args = ap.parse_args()

    conf = DaggerPhase8Config(args.seeds, args.workers, args.set, DAGGER_RUNS, INTRO_RUN)
    run_dir = args.run_dir or create_run_dir("phase8_dagger", conf)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(run_dir / "run.log")],
    )
    log = logging.getLogger("phase8_dagger")

    # Point Phase 8's pinned runs at the DAgger driver and its introspection head.
    P8.B_RUNS = dict(DAGGER_RUNS)
    P8.PHASE6_RUN = INTRO_RUN
    P8.FPRS = FPRS
    arts = {s: P8.fit_seed(s, run_dir, log) for s in args.seeds}

    arms = {
        "C": lambda s: None,
        "D_f05_c0": lambda s: AdaptSpec("head", str(arts[s]), 0.05, 0.0),
        "D_f05_c3": lambda s: AdaptSpec("head", str(arts[s]), 0.05, 3.0),
        "D_f01_c0": lambda s: AdaptSpec("head", str(arts[s]), 0.01, 0.0),
        "D_f01_c3": lambda s: AdaptSpec("head", str(arts[s]), 0.01, 3.0),
        "S_k0.95": lambda s: AdaptSpec(speed_scale=0.95),
    }
    runner = P8.Runner(run_dir, args.workers, 0, log)
    try:
        rows = {a: runner.pooled(a, args.seeds, [args.set], fn) for a, fn in arms.items()}
    finally:
        runner.close()
    out = {
        "config": asdict(conf),
        "arms": {a: P8.arm_summary(r, rows["C"] if a != "C" else None) for a, r in rows.items()},
        "paired": {f"{a}-C": P8.paired(rows[a], rows["C"]) for a in arms if a != "C"},
    }
    (run_dir / "results.json").write_text(json.dumps(out, indent=2))
    for a, s in out["arms"].items():
        log.info(
            "%-9s failure %.3f  collision %.3f  DS %.3f  completion %.3f  v %.2f  int/km %s",
            a, s["failure_rate"], s["collision_rate"], s["driving_score"],
            s["route_completion"], s["mean_speed"], s.get("interventions_per_km"),
        )  # fmt: skip
    for k, d in out["paired"].items():
        f, ds = d["failure"], d["driving_score"]
        log.info(
            "%-12s failure %+.3f [%+.3f, %+.3f]  DS %+.3f [%+.3f, %+.3f]",
            k, f["mean"], *f["ci95"], ds["mean"], *ds["ci95"],
        )  # fmt: skip
    log.info("results: %s", run_dir / "results.json")


if __name__ == "__main__":
    main()
