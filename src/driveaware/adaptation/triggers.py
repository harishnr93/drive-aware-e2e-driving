"""Online failure triggers for risk-adaptive control (Phase 8).

Three triggers share one interface: per decision step they return a calibrated failure
probability, and :class:`AlarmRule` turns it into an alarm with the Phase 6 rule (probability
above the threshold for ``hold`` consecutive steps). Thresholds are fixed per trigger at a
frame-level false-positive rate on ``intro_cal``, so different triggers are compared at the same
false-alarm budget.

- ``head``: the Phase 6 introspection head (model C), loaded unchanged from its checkpoint.
- ``heuristic``: Phase 6 "all heuristics" (speed + command, novelty, inconsistency, predicted
  turn), logistic + Platt, refitted with the Phase 6 procedure.
- ``oracle``: Phase 6 privileged oracle (TTC, gap, lateral offset, junction, speed); reference
  only, it reads simulator state that a deployed system would not have.

Offline rollouts store the GRU state and the encoder feature as float16; the online features
are cast the same way so that the offline thresholds apply unchanged.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from driveaware.introspection import data as D
from driveaware.introspection.metrics import threshold_at_fpr
from driveaware.introspection.models import LogisticModel, PlattCalibrator
from driveaware.introspection.runtime import monitor_features

TRIGGERS = ("head", "heuristic", "oracle")
HEURISTIC_KEYS = ("context", "novelty", "inconsistency", "predicted_turn")


@dataclass
class AlarmRule:
    threshold: float
    hold: int = 2
    _run: int = field(default=0, repr=False)

    def reset(self) -> None:
        self._run = 0

    def __call__(self, p: float) -> bool:
        self._run = self._run + 1 if p > self.threshold else 0
        return self._run >= self.hold


# --- feature extraction, one step at a time (mirrors introspection.data on whole episodes) ----


class HeuristicFeatures:
    """Online version of ``heuristic_features`` + ``inconsistency`` (needs the previous step)."""

    def __init__(self, novelty: D.NoveltyModel) -> None:
        self.novelty = novelty
        self.reset()

    def reset(self) -> None:
        self._prev_wp: np.ndarray | None = None
        self._prev_v = 0.0

    def __call__(
        self, speed: float, command: int, waypoints: np.ndarray, feature: np.ndarray
    ) -> np.ndarray:
        wp = np.asarray(waypoints, np.float32).astype(np.float64)
        v = float(np.linalg.norm(wp[2] - wp[0]) / 0.4)
        if self._prev_wp is None:
            inc = 0.0
        else:
            inc = float(np.abs(wp[:, 1] - self._prev_wp[:, 1]).mean() + 0.1 * abs(v - self._prev_v))
        self._prev_wp, self._prev_v = wp, v
        cmd = np.eye(4)[int(command)]
        nov = self.novelty.score(np.asarray(feature, np.float16)[None])[0]
        s = float(np.float32(speed))
        return np.array([s, *cmd[1:], nov, inc, abs(wp[-1, 1])], np.float64)


def oracle_row(gap: float, closing: float, lateral: float, junction: bool, speed: float):
    """Online version of ``oracle_features`` (float32 storage as in the rollouts)."""
    g = min(float(np.float32(gap)), 60.0)
    c = float(np.float32(closing))
    ttc = g / max(c, 0.1) if c > 0.1 else 60.0
    return np.array(
        [min(ttc, 60.0), g, float(np.float32(lateral)), float(junction), float(np.float32(speed))]
    )


# --- fitting (offline, on intro_train / intro_cal rollouts) -----------------------------------


def _thresholds(y: np.ndarray, p: np.ndarray, fprs) -> dict[float, float]:
    return {float(f): threshold_at_fpr(y, p, float(f)) for f in fprs}


def fit_triggers(
    intro_train: list[dict],
    intro_cal: list[dict],
    head_checkpoint: str | Path,
    novelty: D.NoveltyModel,
    fprs=(0.05, 0.10, 0.20),
) -> dict[str, Any]:
    """Fit/calibrate all triggers exactly as in Phase 6; returns a picklable artifact dict."""
    from driveaware.introspection.runtime import FailureMonitor

    cat = np.concatenate
    y_tr = cat([D.failure_labels(e) for e in intro_train])
    y_cal = cat([D.failure_labels(e) for e in intro_cal])
    out: dict[str, Any] = {"fprs": [float(f) for f in fprs]}

    mon = FailureMonitor.load(head_checkpoint)
    x_cal = cat([D.learned_features(e) for e in intro_cal])
    import torch

    with torch.no_grad():
        logits = mon.head(torch.as_tensor(x_cal)).numpy().astype(np.float64)
    p_head = mon.cal(logits)
    out["head"] = {
        "checkpoint": str(head_checkpoint),
        "thresholds": _thresholds(y_cal, p_head, fprs),
        "phase6_threshold": mon.threshold,
    }

    def hx(eps):
        hf = [D.heuristic_features(e, novelty) for e in eps]
        return cat([np.column_stack([h[k] for k in HEURISTIC_KEYS]) for h in hf])

    lm = LogisticModel.fit(hx(intro_train), y_tr)
    cal = PlattCalibrator.fit(lm.logits(hx(intro_cal)), y_cal)
    out["heuristic"] = {
        "model": lm,
        "calibration": cal,
        "novelty": novelty,
        "thresholds": _thresholds(y_cal, cal(lm.logits(hx(intro_cal))), fprs),
    }

    om = LogisticModel.fit(cat([D.oracle_features(e) for e in intro_train]), y_tr)
    x_ocal = cat([D.oracle_features(e) for e in intro_cal])
    ocal = PlattCalibrator.fit(om.logits(x_ocal), y_cal)
    out["oracle"] = {
        "model": om,
        "calibration": ocal,
        "thresholds": _thresholds(y_cal, ocal(om.logits(x_ocal)), fprs),
    }
    return out


def save_artifacts(art: dict, path: str | Path) -> None:
    Path(path).write_bytes(pickle.dumps(art))


def load_artifacts(path: str | Path) -> dict:
    # Local, self-written artifacts only (experiments/ is git-ignored and never downloaded).
    return pickle.loads(Path(path).read_bytes())  # noqa: S301


# --- online triggers ----------------------------------------------------------------------------


class Trigger:
    """Calibrated failure probability per step; ``needs`` says which inputs it reads."""

    name = ""
    privileged = False

    def reset(self) -> None:  # pragma: no cover - trivial
        pass

    def probability(self, step: dict) -> float:
        raise NotImplementedError


class HeadTrigger(Trigger):
    name = "head"

    def __init__(self, art: dict) -> None:
        from driveaware.introspection.runtime import FailureMonitor

        self.mon = FailureMonitor.load(art["checkpoint"])

    def probability(self, step: dict) -> float:
        x = monitor_features(
            np.asarray(step["hidden"], np.float16),
            float(np.float32(step["speed"])),
            step["command"],
            step["waypoints"],
        )
        return self.mon.probability(x)


class HeuristicTrigger(Trigger):
    name = "heuristic"

    def __init__(self, art: dict) -> None:
        self.model: LogisticModel = art["model"]
        self.cal: PlattCalibrator = art["calibration"]
        self.features = HeuristicFeatures(art["novelty"])

    def reset(self) -> None:
        self.features.reset()

    def probability(self, step: dict) -> float:
        x = self.features(step["speed"], step["command"], step["waypoints"], step["feature"])
        return float(self.cal(self.model.logits(x[None]))[0])


class OracleTrigger(Trigger):
    name = "oracle"
    privileged = True

    def __init__(self, art: dict) -> None:
        self.model: LogisticModel = art["model"]
        self.cal: PlattCalibrator = art["calibration"]

    def probability(self, step: dict) -> float:
        x = oracle_row(*step["oracle"], step["speed"])
        return float(self.cal(self.model.logits(x[None]))[0])


def make_trigger(kind: str, artifacts: dict) -> Trigger:
    cls = {"head": HeadTrigger, "heuristic": HeuristicTrigger, "oracle": OracleTrigger}[kind]
    return cls(artifacts[kind])
