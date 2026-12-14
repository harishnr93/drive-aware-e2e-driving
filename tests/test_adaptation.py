"""Phase 8: planner, alarm rule, online features and the adaptive agent."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from driveaware.adaptation.agent import AdaptiveAgent, AdaptSpec
from driveaware.adaptation.planner import RiskAdaptivePlanner
from driveaware.adaptation.triggers import AlarmRule, HeuristicFeatures, oracle_row
from driveaware.introspection import data as D


def test_planner_escalates_immediately_and_releases_after_hold_off():
    p = RiskAdaptivePlanner(cap=3.0, release_s=0.3, dt=0.1)
    assert p.step(True) and p.target(10.0) == 3.0
    assert p.step(False) and p.step(False)  # 0.2 s off: still CAUTION
    assert p.step(True)  # alarm again resets the release timer
    assert p.step(False) and p.step(False)
    assert not p.step(False)  # 0.3 s off without interruption: released
    assert p.target(10.0) == 10.0


def test_planner_only_caps_and_validates():
    p = RiskAdaptivePlanner(cap=5.0)
    p.step(True)
    assert p.target(2.0) == 2.0  # never speeds up
    with pytest.raises(ValueError):
        RiskAdaptivePlanner(cap=-1.0)


def test_alarm_rule_needs_hold_consecutive_steps():
    a = AlarmRule(0.5, hold=2)
    assert [a(p) for p in (0.6, 0.4, 0.6, 0.7, 0.8, 0.5)] == [
        False,
        False,
        False,
        True,
        True,
        False,
    ]


def _episode(n=12, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "speed": rng.uniform(0, 10, n).astype(np.float32),
        "command": rng.integers(0, 4, n).astype(np.int8),
        "waypoints": rng.normal(0, 3, (n, 10, 2)).astype(np.float32),
        "feature": rng.normal(0, 1, (n, 6)).astype(np.float16),
        "gap": np.r_[rng.uniform(1, 80, n - 1), np.inf].astype(np.float32),
        "closing_speed": rng.normal(0, 3, n).astype(np.float32),
        "lateral": rng.uniform(0, 2, n).astype(np.float32),
        "in_junction": rng.integers(0, 2, n).astype(bool),
    }


def test_online_heuristic_features_match_offline():
    ep = _episode()
    nov = D.NoveltyModel.fit(np.random.default_rng(1).normal(0, 1, (200, 6)))
    hf = D.heuristic_features(ep, nov)
    keys = ("context", "novelty", "inconsistency", "predicted_turn")
    offline = np.column_stack([hf[k] for k in keys])
    online = HeuristicFeatures(nov)
    rows = [
        online(float(ep["speed"][t]), int(ep["command"][t]), ep["waypoints"][t], ep["feature"][t])
        for t in range(len(ep["speed"]))
    ]
    np.testing.assert_allclose(np.array(rows), offline, rtol=1e-6, atol=1e-6)


def test_online_oracle_features_match_offline():
    ep = _episode()
    offline = D.oracle_features(ep)
    online = np.array(
        [
            oracle_row(
                float(ep["gap"][t]),
                float(ep["closing_speed"][t]),
                float(ep["lateral"][t]),
                bool(ep["in_junction"][t]),
                float(ep["speed"][t]),
            )
            for t in range(len(ep["speed"]))
        ]
    )
    np.testing.assert_allclose(online, offline, rtol=1e-6)


class _Policy:
    """Stand-in for WaypointPolicyAgent: fixed target speed, records the controller input."""

    last_latency_ms = 0.0
    last_hidden = np.zeros(4, np.float32)
    last_feature = np.zeros(4, np.float32)

    def __init__(self, target=8.0):
        self.target, self.seen = target, []

    def reset(self):
        self.seen.clear()

    def predict(self, obs):
        self.last_prediction = SimpleNamespace(
            waypoints=np.zeros((10, 2)), target_speed=self.target
        )
        return self.last_prediction

    def controller(self, waypoints, target, speed):
        self.seen.append(target)
        return target


class _Trigger:
    privileged = False

    def __init__(self, probs):
        self.probs = list(probs)

    def reset(self):
        pass

    def probability(self, step):
        return self.probs.pop(0)


def _res():
    return SimpleNamespace(observation=SimpleNamespace(speed=5.0, command=0))


def test_adaptive_agent_slowdown_only():
    pol = _Policy(8.0)
    agent = AdaptiveAgent(pol, AdaptSpec(speed_scale=0.5))
    agent(_res())
    assert pol.seen == [4.0]
    assert agent.stats()["n_interventions"] == 0


def test_adaptive_agent_counts_interventions_and_caution_time():
    pol = _Policy(8.0)
    agent = AdaptiveAgent(pol, AdaptSpec(cap=3.0, release_s=0.2), dt=0.1)
    agent.trigger = _Trigger([0.9, 0.9, 0.9, 0.1, 0.1, 0.1, 0.9, 0.9])
    agent.alarm = AlarmRule(0.5, hold=2)
    for _ in range(8):
        agent(_res())
    # alarm at steps 1,2 -> CAUTION 1..3 (released after 0.2 s off), alarm again at step 7
    assert pol.seen == [8.0, 3.0, 3.0, 3.0, 8.0, 8.0, 8.0, 3.0]
    s = agent.stats()
    assert s["n_caution_episodes"] == 2 and s["n_interventions"] == 2
    assert s["caution_time_s"] == pytest.approx(0.4)
    agent.reset()
    assert agent.stats()["n_interventions"] == 0


def test_cap_above_target_is_not_an_intervention():
    pol = _Policy(2.0)
    agent = AdaptiveAgent(pol, AdaptSpec(cap=3.0))
    agent.trigger = _Trigger([0.9] * 4)
    agent.alarm = AlarmRule(0.5, hold=1)
    for _ in range(4):
        agent(_res())
    assert agent.stats()["n_caution_episodes"] == 1 and agent.stats()["n_interventions"] == 0
