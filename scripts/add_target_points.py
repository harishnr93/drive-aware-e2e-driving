"""Add GPS-style target points (Phase 9) to an already consolidated expert split.

Rebuilds each episode's route from its stored scenario spec (deterministic) and computes the
target point per frame from the recorded route progress and ego pose, exactly as the simulator
now does online. Only adds the ``target_point`` array to ``frames.npz``; nothing else changes.

Usage:  python scripts/add_target_points.py data/expert_v2/train data/expert_v2/val ...
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from driveaware.core.frames import Pose2D
from driveaware.data.collection import load_episode
from driveaware.sim.lightweight.env import LightweightDrivingSim, SimConfig
from driveaware.sim.lightweight.navigation import target_point
from driveaware.sim.lightweight.scenario import scenario_from_dict


def add_to_split(split_dir: Path) -> None:
    summary = json.loads((split_dir / "episodes.json").read_text())
    with np.load(split_dir / "frames.npz") as z:
        frames = {k: z[k] for k in z.files}
    sim = LightweightDrivingSim(SimConfig(render=False))
    tp = np.full((len(frames["speed"]), 2), np.nan, np.float32)
    for meta in summary["episodes"]:
        route = sim.reset(scenario_from_dict(meta["spec"])).privileged.extra["route"]
        ep = load_episode(split_dir / "episodes" / meta["file"]).arrays
        for k, (s, pose) in enumerate(zip(ep["route_progress"], ep["ego_pose"], strict=True)):
            tp[meta["start"] + k] = target_point(route, float(s), Pose2D(*map(float, pose)))
    assert np.isfinite(tp).all()
    frames["target_point"] = tp
    tmp = split_dir / "frames.tmp.npz"
    np.savez(tmp, **frames)
    os.replace(tmp, split_dir / "frames.npz")
    med = np.median(np.linalg.norm(tp, axis=1))
    print(f"{split_dir}: {len(tp)} frames, median |target point| {med:.1f} m")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("splits", nargs="+")
    for s in parser.parse_args().splits:
        add_to_split(Path(s))


if __name__ == "__main__":
    main()
