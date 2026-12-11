"""Online use of a trained introspection head (model C) as a runtime monitor.

Wraps the checkpoint written by ``scripts/run_introspection.py``: the head, its Platt
calibration and the alarm threshold fixed on ``intro_cal``. Per decision step it turns the
policy's non-privileged state into a calibrated failure probability and an alarm level, using
the same feature layout (:func:`driveaware.introspection.data.learned_features`) and the same
alarm rule (threshold exceeded for ``hold`` consecutive steps) as the offline evaluation.

No ROS dependency: the ROS 2 node in ``ros2/driveaware_autoware`` is a thin adapter around this.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

import numpy as np
import torch

from driveaware.introspection.models import IntrospectionHead, PlattCalibrator

NUM_COMMANDS = 4


class RiskLevel(IntEnum):
    """Same ordering as diagnostic_msgs/DiagnosticStatus levels (OK=0, WARN=1, ERROR=2)."""

    OK = 0
    WARN = 1  # alarm at the evaluated operating point (threshold from intro_cal, 10% frame FPR)
    ERROR = 2  # high-confidence alarm (p >= error_prob); demo choice, not separately evaluated


@dataclass(frozen=True)
class RiskEstimate:
    probability: float
    level: RiskLevel
    threshold: float


def monitor_features(
    hidden: np.ndarray, speed: float, command: int, waypoints: np.ndarray
) -> np.ndarray:
    """One step of ``learned_features``: [GRU state, speed/10, one-hot command, waypoints/10]."""
    cmd = np.zeros(NUM_COMMANDS, dtype=np.float32)
    cmd[int(command)] = 1.0
    return np.concatenate(
        [
            np.asarray(hidden, np.float32).ravel(),
            np.array([speed / 10.0], np.float32),
            cmd,
            (np.asarray(waypoints, np.float32).ravel() / 10.0),
        ]
    )


class FailureMonitor:
    def __init__(
        self,
        head: IntrospectionHead,
        calibration: PlattCalibrator,
        threshold: float,
        hold: int = 2,
        error_prob: float = 0.5,
        policy_checkpoint: str | None = None,
    ) -> None:
        self.head = head.eval()
        self.cal = calibration
        self.threshold = float(threshold)
        self.hold = hold
        self.error_prob = max(float(error_prob), self.threshold)
        self.policy_checkpoint = policy_checkpoint
        self._run_warn = 0
        self._run_error = 0

    @classmethod
    def load(cls, path: str | Path, **kwargs) -> FailureMonitor:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        head = IntrospectionHead(int(ck["in_dim"]), ck["config"])
        head.load_state_dict(ck["state_dict"])
        cal = PlattCalibrator(float(ck["calibration"]["a"]), float(ck["calibration"]["c"]))
        return cls(
            head,
            cal,
            float(ck["threshold"]),
            policy_checkpoint=ck.get("policy_checkpoint"),
            **kwargs,
        )

    def reset(self) -> None:
        self._run_warn = self._run_error = 0

    @torch.no_grad()
    def probability(self, features: np.ndarray) -> float:
        x = torch.as_tensor(np.asarray(features, np.float32)[None])
        return float(self.cal(self.head(x).numpy().astype(np.float64))[0])

    def update(self, features: np.ndarray) -> RiskEstimate:
        p = self.probability(features)
        self._run_warn = self._run_warn + 1 if p > self.threshold else 0
        self._run_error = self._run_error + 1 if p >= self.error_prob else 0
        if self._run_error >= self.hold:
            level = RiskLevel.ERROR
        elif self._run_warn >= self.hold:
            level = RiskLevel.WARN
        else:
            level = RiskLevel.OK
        return RiskEstimate(p, level, self.threshold)
