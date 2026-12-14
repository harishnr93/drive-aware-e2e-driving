"""Autoware-style mini stack: trajectory tracker and delayed vehicle model (no ROS imports).

A light alternative to the real Autoware 2.1.1 slice (``scripts/setup_autoware_slice.sh``).
It keeps the same interfaces and the same structure, so the safety gate can be exercised
anywhere ROS 2 and the Autoware message packages are available, without building Autoware:

* :class:`TrajectoryTracker` plays ``autoware_trajectory_follower_node``: pure pursuit for
  the lateral command (as Autoware's ``pure_pursuit`` lateral mode, not its MPC, with the
  project controller's lookahead) and a PID on the
  speed of the nearest trajectory point with the point's acceleration as feedforward (as
  Autoware's ``pid_longitudinal_controller``, without its slope and delay compensation).
* :class:`DelayedVehicle` plays ``simple_planning_simulator`` with
  ``DELAY_STEER_ACC_GEARED``: dead time and a first-order lag on the steering angle and the
  acceleration, steering rate limit, forward gear only, kinematic bicycle.

It is not Autoware code. The ROS 2 wrappers are in ``ros2/driveaware_autoware``
(``mini_controller_node``, ``mini_vehicle_node``); ``run_autoware_demo.sh --mini`` starts them
in place of the Autoware nodes.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class TrackerParams:
    wheelbase: float = 2.7  # m
    max_steer: float = 0.6  # rad, front wheel angle
    # Lookahead = clip(ratio * v + base, min, max), the tuning of the project's own controller
    # (control/controller.py). Autoware's pure_pursuit default (2.2 s * v, min 2.5 m) is meant
    # for long planned paths; on the policy's 2 s trajectories it reaches past their end and
    # cuts corners (off-road in the first comparison run).
    lookahead_ratio: float = 0.6  # s
    lookahead_base: float = 2.0  # m
    min_lookahead: float = 3.0  # m
    max_lookahead: float = 12.0  # m
    kp: float = 1.0  # Autoware pid.param.yaml defaults
    ki: float = 0.1
    kd: float = 0.0
    max_integral: float = 0.5  # m/s^2 contributed by the integral term
    max_acc: float = 3.0  # m/s^2
    min_acc: float = -5.0  # m/s^2
    stop_speed: float = 0.001  # target speed below this counts as a stop request
    stopped_speed: float = 0.1  # m/s, ego speed below this counts as standstill
    hold_acc: float = -1.5  # m/s^2, brake command while stopped (Autoware: stopped_acc)
    # Predict the pose this far ahead before tracking (actuator dead time + lag), as Autoware's
    # MPC does with its input delay; 0 = off.
    delay_compensation: float = 0.2  # s (= dead time 0.1 s + time constant 0.1 s)


@dataclass(frozen=True)
class ControlCommand:
    steering: float  # rad, front wheel angle
    speed: float  # m/s, target longitudinal velocity
    acceleration: float  # m/s^2


@dataclass
class TrajectoryTracker:
    """Pure pursuit + PID tracking of a reference trajectory given in the map frame."""

    params: TrackerParams = field(default_factory=TrackerParams)
    _integral: float = 0.0

    def reset(self) -> None:
        self._integral = 0.0

    def step(
        self,
        x: float,
        y: float,
        yaw: float,
        v: float,
        ref_xy: np.ndarray,
        ref_v: np.ndarray,
        ref_acc: np.ndarray,
        dt: float,
        yaw_rate: float = 0.0,
    ) -> ControlCommand:
        p = self.params
        ref_xy = np.asarray(ref_xy, np.float64).reshape(-1, 2)
        if len(ref_xy) == 0:
            return ControlCommand(0.0, 0.0, p.hold_acc)
        if p.delay_compensation > 0.0:  # constant speed and turn rate over the delay
            tau = p.delay_compensation
            yaw_mid = yaw + 0.5 * yaw_rate * tau
            x += v * tau * math.cos(yaw_mid)
            y += v * tau * math.sin(yaw_mid)
            yaw += yaw_rate * tau
        seg_i, frac, s_near = _nearest_on_polyline(ref_xy, x, y)
        k = seg_i + (1 if frac >= 0.5 and seg_i + 1 < len(ref_xy) else 0)
        v_ref = float(_interp(ref_v, seg_i, frac))
        a_ff = float(ref_acc[k]) if len(ref_acc) else 0.0

        # longitudinal: stop handling, then PID with feedforward
        if v_ref < p.stop_speed and v < p.stopped_speed:
            self._integral = 0.0
            acc = p.hold_acc
        else:
            err = v_ref - v
            self._integral = float(
                np.clip(self._integral + p.ki * err * dt, -p.max_integral, p.max_integral)
            )
            acc = p.kp * err + self._integral + a_ff
        acc = float(np.clip(acc, p.min_acc, p.max_acc))

        # lateral: pure pursuit to the point one lookahead distance further along the path
        ld = min(
            max(p.lookahead_ratio * max(v, 0.0) + p.lookahead_base, p.min_lookahead),
            p.max_lookahead,
        )
        tx, ty = _point_at_arclength(ref_xy, s_near + ld)
        dx, dy = tx - x, ty - y
        lx = math.cos(yaw) * dx + math.sin(yaw) * dy
        ly = -math.sin(yaw) * dx + math.cos(yaw) * dy
        dist2 = max(lx * lx + ly * ly, 1e-6)
        steer = math.atan(2.0 * p.wheelbase * ly / dist2)
        steer = float(np.clip(steer, -p.max_steer, p.max_steer))
        return ControlCommand(steer, v_ref, acc)


@dataclass(frozen=True)
class VehicleModelParams:
    """Defaults match ``ros2/driveaware_autoware/config/simulator.param.yaml``."""

    wheelbase: float = 2.7
    vel_lim: float = 30.0
    steer_lim: float = 0.6
    steer_rate_lim: float = 1.2
    acc_time_delay: float = 0.1
    acc_time_constant: float = 0.1
    steer_time_delay: float = 0.1
    steer_time_constant: float = 0.1


@dataclass
class VehicleState2D:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    v: float = 0.0
    steer: float = 0.0
    acc: float = 0.0


class DelayedVehicle:
    """Kinematic bicycle with delayed first-order steering and acceleration (forward gear)."""

    def __init__(self, params: VehicleModelParams | None = None, dt: float = 0.025) -> None:
        self.params = params or VehicleModelParams()
        self.dt = dt
        self.state = VehicleState2D()
        n_acc = max(int(round(self.params.acc_time_delay / dt)), 0)
        n_steer = max(int(round(self.params.steer_time_delay / dt)), 0)
        self._acc_q: deque[float] = deque([0.0] * n_acc)
        self._steer_q: deque[float] = deque([0.0] * n_steer)

    def reset(self, x: float, y: float, yaw: float, v: float = 0.0) -> None:
        self.state = VehicleState2D(x, y, yaw, max(v, 0.0), 0.0, 0.0)
        self._acc_q = deque([0.0] * len(self._acc_q))
        self._steer_q = deque([0.0] * len(self._steer_q))

    def step(self, steer_cmd: float, acc_cmd: float) -> VehicleState2D:
        p, s, dt = self.params, self.state, self.dt
        self._acc_q.append(float(acc_cmd))
        self._steer_q.append(float(np.clip(steer_cmd, -p.steer_lim, p.steer_lim)))
        acc_in = self._acc_q.popleft()
        steer_in = self._steer_q.popleft()
        # first-order lags; steering rate limited
        s.acc += (acc_in - s.acc) * min(dt / max(p.acc_time_constant, 1e-6), 1.0)
        dsteer = (steer_in - s.steer) * min(dt / max(p.steer_time_constant, 1e-6), 1.0)
        dsteer = float(np.clip(dsteer, -p.steer_rate_lim * dt, p.steer_rate_lim * dt))
        s.steer = float(np.clip(s.steer + dsteer, -p.steer_lim, p.steer_lim))
        # forward gear: braking stops the car, it never reverses
        v_new = float(np.clip(s.v + s.acc * dt, 0.0, p.vel_lim))
        v_mid = 0.5 * (s.v + v_new)
        yaw_rate = v_mid * math.tan(s.steer) / p.wheelbase
        yaw_mid = s.yaw + 0.5 * yaw_rate * dt
        s.x += v_mid * math.cos(yaw_mid) * dt
        s.y += v_mid * math.sin(yaw_mid) * dt
        s.yaw = math.atan2(math.sin(s.yaw + yaw_rate * dt), math.cos(s.yaw + yaw_rate * dt))
        s.v = v_new
        return s

    @property
    def yaw_rate(self) -> float:
        s = self.state
        return s.v * math.tan(s.steer) / self.params.wheelbase


# ----------------------------------------------------------------------------- geometry helpers
def _nearest_on_polyline(xy: np.ndarray, x: float, y: float) -> tuple[int, float, float]:
    """(segment index, fraction along it, arc length) of the closest point to (x, y)."""
    if len(xy) == 1:
        return 0, 0.0, 0.0
    a, b = xy[:-1], xy[1:]
    d = b - a
    L2 = np.maximum((d**2).sum(1), 1e-12)
    t = np.clip(((x - a[:, 0]) * d[:, 0] + (y - a[:, 1]) * d[:, 1]) / L2, 0.0, 1.0)
    px, py = a[:, 0] + t * d[:, 0], a[:, 1] + t * d[:, 1]
    i = int(np.argmin((px - x) ** 2 + (py - y) ** 2))
    seg_len = np.sqrt(L2)
    seg_len[L2 <= 1e-12] = 0.0
    s = float(seg_len[:i].sum() + t[i] * seg_len[i])
    return i, float(t[i]), s


def _interp(values: np.ndarray, i: int, frac: float) -> float:
    values = np.asarray(values, np.float64)
    if len(values) == 0:
        return 0.0
    if i + 1 >= len(values):
        return float(values[-1])
    return float((1.0 - frac) * values[i] + frac * values[i + 1])


def _point_at_arclength(xy: np.ndarray, s: float) -> tuple[float, float]:
    """Point at arc length ``s``; beyond the end, extrapolated along the last segment."""
    if len(xy) == 1:
        return float(xy[0, 0]), float(xy[0, 1])
    d = np.diff(xy, axis=0)
    seg = np.hypot(d[:, 0], d[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if s >= cum[-1]:
        # extend along the last non-degenerate segment
        nz = np.nonzero(seg > 1e-9)[0]
        if len(nz) == 0:
            return float(xy[-1, 0]), float(xy[-1, 1])
        j = int(nz[-1])
        u = d[j] / seg[j]
        extra = s - cum[-1]
        return float(xy[-1, 0] + u[0] * extra), float(xy[-1, 1] + u[1] * extra)
    j = int(np.searchsorted(cum, s, side="right") - 1)
    j = min(max(j, 0), len(seg) - 1)
    f = (s - cum[j]) / seg[j] if seg[j] > 1e-9 else 0.0
    return float(xy[j, 0] + f * d[j, 0]), float(xy[j, 1] + f * d[j, 1])


# ----------------------------------------------------------------------------- offline loop
GATE_DECEL = 2.5  # m/s^2, the C++ safety gate's stop deceleration


def restrict_speeds(v: np.ndarray, t: np.ndarray, v_now: float, cap: float) -> np.ndarray:
    """The safety gate's restriction: speeds limited to the cap, reached at <= GATE_DECEL."""
    return np.minimum(v, np.maximum(cap, v_now - GATE_DECEL * t))


@dataclass(frozen=True)
class MiniLoopConfig:
    delay: bool = True  # False: ideal actuators (no dead time, no lag)
    delay_compensation: float = 0.2  # s, tracker pose prediction
    control_rate: float = 30.0  # Hz, Autoware's controller period
    vehicle_dt: float = 0.025  # s, simulator.param.yaml timer_sampling_time_ms


class MiniStackLoop:
    """Offline (deterministic) stand-in for the ROS loop: tracker + vehicle over one period.

    Per 0.1 s control period of the lightweight simulator: build the trajectory the monitor
    node would publish, optionally restricted as the gate would, then run the tracker at
    ``control_rate`` and the vehicle at ``vehicle_dt`` and return the state at the end.
    """

    def __init__(self, cfg: MiniLoopConfig | None = None) -> None:
        self.cfg = cfg or MiniLoopConfig()
        vp = VehicleModelParams()
        if not self.cfg.delay:
            vp = VehicleModelParams(
                acc_time_delay=0.0,
                acc_time_constant=0.0,
                steer_time_delay=0.0,
                steer_time_constant=0.0,
            )
        self.vehicle = DelayedVehicle(vp, dt=self.cfg.vehicle_dt)
        self.tracker = TrajectoryTracker(
            TrackerParams(delay_compensation=self.cfg.delay_compensation)
        )
        self._t = 0.0
        self._t_ctrl = 0.0
        self._cmd = ControlCommand(0.0, 0.0, 0.0)

    def reset(self, x: float, y: float, yaw: float, v: float) -> None:
        self.vehicle.reset(x, y, yaw, v)
        self.tracker.reset()
        self._t = self._t_ctrl = 0.0
        self._cmd = ControlCommand(0.0, 0.0, 0.0)

    def run(self, ref_xy, ref_v, ref_acc, period: float) -> VehicleState2D:
        n = int(round(period / self.vehicle.dt))
        dt_ctrl = 1.0 / self.cfg.control_rate
        for _ in range(n):
            if self._t >= self._t_ctrl - 1e-9:
                s = self.vehicle.state
                self._cmd = self.tracker.step(
                    s.x,
                    s.y,
                    s.yaw,
                    s.v,
                    ref_xy,
                    ref_v,
                    ref_acc,
                    dt_ctrl,
                    yaw_rate=self.vehicle.yaw_rate,
                )
                self._t_ctrl += dt_ctrl
            self.vehicle.step(self._cmd.steering, self._cmd.acceleration)
            self._t += self.vehicle.dt
        return self.vehicle.state
