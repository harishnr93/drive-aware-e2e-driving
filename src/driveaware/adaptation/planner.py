"""Risk-adaptive planner (model D): turns an alarm stream into a target-speed restriction.

The same semantics as the C++ safety gate's CAUTION mode (``ros2/driveaware_safety_gate``):
escalation is immediate, release only after the alarm has been off for ``release_s`` without
interruption, and the restriction only caps the speed; the predicted path is never changed.
Phase 8 protocol: ``docs/phase8_protocol.md``.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RiskAdaptivePlanner:
    cap: float  # m/s, target-speed cap while in CAUTION (0 = stop)
    release_s: float = 1.0
    dt: float = 0.1

    def __post_init__(self) -> None:
        if self.cap < 0 or self.release_s < 0 or self.dt <= 0:
            raise ValueError("cap and release_s must be >= 0, dt > 0")
        self.reset()

    def reset(self) -> None:
        self.caution = False
        self._off_s = 0.0

    def step(self, alarm: bool) -> bool:
        """Advance one decision step; returns whether CAUTION is active for this step."""
        if alarm:
            self.caution, self._off_s = True, 0.0
        elif self.caution:
            self._off_s += self.dt
            if self._off_s >= self.release_s - 1e-9:
                self.caution, self._off_s = False, 0.0
        return self.caution

    def target(self, policy_target: float) -> float:
        return min(policy_target, self.cap) if self.caution else policy_target
