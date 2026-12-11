import numpy as np
import torch

from driveaware.introspection.data import learned_features
from driveaware.introspection.models import HeadConfig, IntrospectionHead, PlattCalibrator
from driveaware.introspection.runtime import FailureMonitor, RiskLevel, monitor_features


def _episode(n=5, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "hidden": rng.normal(size=(n, 256)).astype(np.float16),
        "speed": rng.uniform(0, 10, n).astype(np.float32),
        "command": rng.integers(0, 4, n).astype(np.int8),
        "waypoints": rng.normal(size=(n, 10, 2)).astype(np.float32),
    }


def test_monitor_features_match_offline_layout():
    ep = _episode()
    offline = learned_features(ep)
    for i in range(len(ep["speed"])):
        online = monitor_features(
            ep["hidden"][i], float(ep["speed"][i]), int(ep["command"][i]), ep["waypoints"][i]
        )
        np.testing.assert_allclose(online, offline[i], rtol=1e-6)
    assert offline.shape[1] == 256 + 1 + 4 + 20


class _Const(IntrospectionHead):
    """Head whose logit is the first input feature (lets the test drive the probability)."""

    def forward(self, x):
        return x[:, 0]


def _monitor(threshold=0.3, hold=2):
    head = _Const(4, HeadConfig())
    return FailureMonitor(head, PlattCalibrator(1.0, 0.0), threshold, hold=hold, error_prob=0.8)


def _x(p):
    return np.array([np.log(p / (1 - p)), 0, 0, 0], np.float32)


def test_alarm_needs_hold_consecutive_steps():
    m = _monitor()
    levels = [m.update(_x(p)).level for p in (0.5, 0.1, 0.5, 0.5, 0.9, 0.9, 0.1)]
    assert levels == [
        RiskLevel.OK,
        RiskLevel.OK,
        RiskLevel.OK,
        RiskLevel.WARN,
        RiskLevel.WARN,
        RiskLevel.ERROR,
        RiskLevel.OK,
    ]


def test_probability_is_calibrated_sigmoid():
    m = _monitor()
    assert abs(m.update(_x(0.25)).probability - 0.25) < 1e-6


def test_load_roundtrip(tmp_path):
    head = IntrospectionHead(281, HeadConfig())
    path = tmp_path / "head.pt"
    torch.save(
        {
            "state_dict": head.state_dict(),
            "in_dim": 281,
            "config": HeadConfig(),
            "calibration": {"a": 0.7, "c": -1.2},
            "threshold": 0.2,
            "policy_checkpoint": "x/best.pt",
        },
        path,
    )
    m = FailureMonitor.load(path)
    x = np.random.default_rng(1).normal(size=281).astype(np.float32)
    with torch.no_grad():
        logit = float(head.eval()(torch.as_tensor(x[None]))[0])
    expected = 1 / (1 + np.exp(-(0.7 * logit - 1.2)))
    assert abs(m.probability(x) - expected) < 1e-6
    assert m.threshold == 0.2 and m.policy_checkpoint == "x/best.pt"
