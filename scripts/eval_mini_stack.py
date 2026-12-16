"""Robustness check of the Phase 8 result on the Autoware-style mini stack (exploratory).

Re-runs the Phase 8 arms with the car driven by ``interop/mini_stack.py`` instead of the
project's controller and vehicle: the trajectory the ROS monitor would publish, restricted in
CAUTION as the C++ safety gate does, is tracked by pure pursuit + PID (30 Hz) on a vehicle with
Autoware's actuator dead time and lag (``simulator.param.yaml``). Deterministic and offline, so
the comparison is paired over the full test set without real-time effects.

Arms (Phase 8 definitions, ``docs/results/phase8_risk_adaptive.json``):
  C  the policy                                      D  head trigger, 5% FPR, stop (the choice)
  S  constant slowdown with Phase 8's k = 0.869 (matched there, not re-matched here)

    python scripts/eval_mini_stack.py --seeds 0 1 2 --workers 6
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_phase8 as P8  # noqa: E402
from driveaware.adaptation.agent import AdaptSpec  # noqa: E402
from driveaware.core.run import REPO_ROOT, create_run_dir  # noqa: E402

PHASE8_RUN = REPO_ROOT / "experiments/20261211-172727_phase8"
RESULTS = REPO_ROOT / "docs/results/phase8_risk_adaptive.json"


@dataclass(frozen=True)
class MiniStackEvalConfig:
    seeds: list[int]
    workers: int
    vehicle: str
    delay_comp: float
    set: str


class MiniRunner(P8.Runner):
    """Phase 8's cached runner with the vehicle backend swapped."""

    def __init__(self, *a, vehicle: str, delay_comp: float, **kw) -> None:
        super().__init__(*a, **kw)
        self.vehicle, self.delay_comp = vehicle, delay_comp

    def rows(self, label, seed, set_name, adapt):
        orig = P8.spec_for
        P8.spec_for = lambda s, ad: replace(
            orig(s, ad), vehicle=self.vehicle, delay_comp=self.delay_comp
        )
        try:
            return super().rows(label, seed, set_name, adapt)
        finally:
            P8.spec_for = orig


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--vehicle", default="mini", choices=["mini", "mini_nodelay"])
    ap.add_argument("--delay-comp", type=float, default=0.2)
    ap.add_argument("--set", default="test_id")
    ap.add_argument("--run-dir", type=Path, default=None)
    args = ap.parse_args()

    conf = MiniStackEvalConfig(args.seeds, args.workers, args.vehicle, args.delay_comp, args.set)
    cfg = asdict(conf)
    run_dir = args.run_dir or create_run_dir(f"mini_stack_{args.vehicle}", conf)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(run_dir / "run.log")],
    )
    log = logging.getLogger("mini_stack")
    choice = json.loads(RESULTS.read_text())["choice"]
    arts = {s: PHASE8_RUN / f"triggers_seed{s}.pkl" for s in args.seeds}
    arms = {
        "C": lambda s: None,
        "D": lambda s: AdaptSpec("head", str(arts[s]), choice["fpr"], choice["cap"]),
        "S": lambda s: AdaptSpec(speed_scale=choice["k_matched"]),
    }
    runner = MiniRunner(
        run_dir, args.workers, 0, log, vehicle=args.vehicle, delay_comp=args.delay_comp
    )
    try:
        rows = {a: runner.pooled(a, args.seeds, [args.set], fn) for a, fn in arms.items()}
    finally:
        runner.close()
    out = {
        "config": {**cfg, "choice": choice},
        "arms": {a: P8.arm_summary(r, rows["C"] if a == "D" else None) for a, r in rows.items()},
        "paired": {"D-C": P8.paired(rows["D"], rows["C"]), "D-S": P8.paired(rows["D"], rows["S"])},
    }
    (run_dir / "results.json").write_text(json.dumps(out, indent=2))
    for a, s in out["arms"].items():
        log.info(
            "%s: failure %.3f  collision %.3f  DS %.3f  completion %.3f  v %.2f",
            a, s["failure_rate"], s["collision_rate"], s["driving_score"],
            s["route_completion"], s["mean_speed"],
        )  # fmt: skip
    for k, d in out["paired"].items():
        f = d["failure"]
        log.info("%s failure %+.3f [%+.3f, %+.3f]", k, f["mean"], *f["ci95"])
    log.info("results: %s", run_dir / "results.json")


if __name__ == "__main__":
    main()
