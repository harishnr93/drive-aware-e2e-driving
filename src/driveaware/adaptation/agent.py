"""Closed-loop agent for Phase 8: policy + optional trigger + risk-adaptive planner.

The predicted path is always the policy's; only the target speed handed to the controller
changes (a constant scale for the matched-slowdown arm S, a cap in CAUTION for D/H/O).
With no trigger and ``speed_scale == 1`` the agent is exactly the plain policy agent (arm C).
"""

from __future__ import annotations

from dataclasses import dataclass

from driveaware.adaptation.planner import RiskAdaptivePlanner
from driveaware.adaptation.triggers import AlarmRule, Trigger, load_artifacts, make_trigger
from driveaware.core.types import ControlCommand


@dataclass(frozen=True)
class AdaptSpec:
    trigger: str = "none"  # "none" | "head" | "heuristic" | "oracle"
    artifacts: str | None = None  # triggers_seed{s}.pkl from scripts/run_phase8.py
    fpr: float = 0.10  # selects the threshold fixed on intro_cal
    cap: float = 3.0  # m/s target-speed cap in CAUTION
    speed_scale: float = 1.0  # constant slowdown (arm S)
    hold: int = 2
    release_s: float = 1.0


class AdaptiveAgent:
    """Called with the full step result: the oracle trigger reads privileged state."""

    def __init__(self, policy, spec: AdaptSpec, vehicle=None, dt: float = 0.1) -> None:
        self.policy = policy
        self.spec = spec
        self.dt = dt
        self.vehicle = vehicle
        self.trigger: Trigger | None = None
        if spec.trigger != "none":
            art = load_artifacts(spec.artifacts)
            self.trigger = make_trigger(spec.trigger, art)
            self.alarm = AlarmRule(art[spec.trigger]["thresholds"][float(spec.fpr)], spec.hold)
        self.planner = RiskAdaptivePlanner(spec.cap, spec.release_s, dt)
        self.reset()

    # The evaluation loop reads these from the wrapped policy agent.
    @property
    def last_latency_ms(self) -> float:
        return self.policy.last_latency_ms

    @property
    def last_prediction(self):
        return self.policy.last_prediction

    def reset(self) -> None:
        self.policy.reset()
        self.planner.reset()
        if self.trigger is not None:
            self.trigger.reset()
            self.alarm.reset()
        self.n_alarm_steps = 0
        self.n_caution_episodes = 0
        self.n_interventions = 0
        self.caution_time_s = 0.0
        self._was_caution = False
        self._binding_counted = False
        self.last_caution = False

    def __call__(self, res) -> ControlCommand:
        obs = res.observation
        pred = self.policy.predict(obs)
        target = pred.target_speed * self.spec.speed_scale
        if self.trigger is not None:
            step = {
                "speed": obs.speed,
                "command": int(obs.command),
                "waypoints": pred.waypoints,
                "hidden": self.policy.last_hidden,
                "feature": self.policy.last_feature,
            }
            if self.trigger.privileged:
                from driveaware.introspection.rollouts import _privileged_context

                step["oracle"] = _privileged_context(res, self.vehicle)
            alarm = self.alarm(self.trigger.probability(step))
            self.n_alarm_steps += int(alarm)
            caution = self.planner.step(alarm)
            if caution and not self._was_caution:
                self.n_caution_episodes += 1
                self._binding_counted = False
            capped = self.planner.target(target)
            # An intervention = a CAUTION episode in which the cap actually lowered the target.
            if caution and capped < target - 1e-9 and not self._binding_counted:
                self.n_interventions += 1
                self._binding_counted = True
            self.caution_time_s += self.dt * caution
            self._was_caution = caution
            self.last_caution = bool(caution)
            target = capped
        return self.policy.controller(pred.waypoints, target, obs.speed)

    def stats(self) -> dict:
        return {
            "n_interventions": self.n_interventions,
            "n_caution_episodes": self.n_caution_episodes,
            "n_alarm_steps": self.n_alarm_steps,
            "caution_time_s": self.caution_time_s,
        }
