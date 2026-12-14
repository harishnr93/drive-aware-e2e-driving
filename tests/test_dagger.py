"""Phase 9: target points and DAgger collection."""

from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np

from driveaware.core.types import ControlCommand
from driveaware.data.collection import EpisodeRequest, save_episode
from driveaware.data.dagger import DaggerConfig, collect_dagger_episode
from driveaware.data.storage import consolidate_split
from driveaware.sim.lightweight.env import LightweightDrivingSim, SimConfig
from driveaware.sim.lightweight.navigation import target_arc_length
from driveaware.sim.lightweight.scenario import BENCHMARKS, ScenarioSpec, scenario_from_dict

SPEC = ScenarioSpec(3001, 5, 6, route_length=80.0, max_duration=12.0, map=BENCHMARKS["v2"])


def test_target_arc_length_is_sparse_and_ahead():
    assert target_arc_length(300.0, 0.0) == 25.0
    assert target_arc_length(300.0, 19.9) == 25.0
    assert target_arc_length(300.0, 20.1) == 50.0  # closer than 5 m ahead is skipped
    assert target_arc_length(60.0, 58.0) == 60.0  # clamped at the route end


def test_scenario_roundtrip_and_observation_target_point():
    assert scenario_from_dict(json.loads(json.dumps(asdict(SPEC)))) == SPEC
    res = LightweightDrivingSim(SimConfig(render=False)).reset(SPEC)
    tp = res.observation.target_point
    assert tp is not None and tp.shape == (2,) and 15.0 < np.linalg.norm(tp) < 30.0


class _Drifter:
    """Policy that steers off to one side, so the expert has to take over."""

    def reset(self):
        pass

    def __call__(self, obs):
        return ControlCommand(0.4, 0.5, 0.0)


def test_dagger_episode_labels_and_takeover(tmp_path):
    cfg = DaggerConfig(label_every=4)
    data = collect_dagger_episode(
        EpisodeRequest("dagger", 0, SPEC, False, 0),
        _Drifter(),
        cfg,
        LightweightDrivingSim(SimConfig(render=False)),
    )
    a, m = data.arrays, data.meta
    n = m["num_frames"]
    labelled = np.isfinite(a["label_waypoints"]).all(axis=(1, 2))
    assert labelled.sum() > 0 and not labelled[1::4].any()  # only every 4th frame
    assert m["takeovers"] > 0 and not m["expert_failure"]
    assert a["target_point"].shape == (n, 2)
    # Expert labels point forward along the route (first waypoint ahead of the ego).
    assert (a["label_waypoints"][labelled][:, -1, 0] > 0).all()
    save_episode(data, tmp_path / "train" / "episodes")
    summary = consolidate_split(tmp_path / "train")
    with np.load(tmp_path / "train" / "frames.npz") as z:
        assert z["label_valid"].sum() == labelled.sum() == summary["num_labelled"]
        assert "target_point" in z.files
