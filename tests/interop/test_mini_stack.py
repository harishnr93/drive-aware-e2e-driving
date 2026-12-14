"""Autoware-style mini stack: tracker and delayed vehicle model, closed loop without ROS."""

from __future__ import annotations

import math

import numpy as np

from driveaware.interop.mini_stack import (
    DelayedVehicle,
    TrajectoryTracker,
    _nearest_on_polyline,
    _point_at_arclength,
)


def _drive(ref_xy, ref_v, ref_acc, seconds, x0=0.0, y0=0.0, yaw0=0.0, v0=0.0):
    """Tracker at 30 Hz (Autoware's control period), vehicle at 40 Hz."""
    veh, trk = DelayedVehicle(dt=0.025), TrajectoryTracker()
    veh.reset(x0, y0, yaw0, v0)
    cmd = trk.step(x0, y0, yaw0, v0, ref_xy, ref_v, ref_acc, 1 / 30)
    t_next, log = 1 / 30, []
    for i in range(int(seconds / veh.dt)):
        t = i * veh.dt
        if t >= t_next:
            s = veh.state
            cmd = trk.step(s.x, s.y, s.yaw, s.v, ref_xy, ref_v, ref_acc, 1 / 30)
            t_next += 1 / 30
        s = veh.step(cmd.steering, cmd.acceleration)
        log.append((s.x, s.y, s.yaw, s.v))
    return np.array(log)


def test_geometry_helpers():
    xy = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]])
    i, f, s = _nearest_on_polyline(xy, 4.0, 1.0)
    assert (i, round(f, 6), round(s, 6)) == (0, 0.4, 4.0)
    i, f, s = _nearest_on_polyline(xy, 11.0, 5.0)
    assert i == 1 and abs(s - 15.0) < 1e-9
    assert _point_at_arclength(xy, 15.0) == (10.0, 5.0)
    assert _point_at_arclength(xy, 25.0) == (10.0, 15.0)  # extrapolated


def test_vehicle_delay_and_lag():
    veh = DelayedVehicle(dt=0.025)
    veh.reset(0.0, 0.0, 0.0, 5.0)
    for _ in range(3):  # within the 0.1 s dead time nothing changes
        veh.step(0.0, -2.0)
    assert veh.state.acc == 0.0
    for _ in range(40):
        veh.step(0.0, -2.0)
    assert abs(veh.state.acc + 2.0) < 0.05
    for _ in range(200):
        veh.step(0.0, -2.0)
    assert veh.state.v == 0.0  # forward gear: stops, never reverses


def test_vehicle_steering_rate_limit():
    veh = DelayedVehicle(dt=0.025)
    veh.reset(0.0, 0.0, 0.0, 3.0)
    for _ in range(int(0.3 / 0.025)):
        veh.step(0.6, 0.0)
    # at most 1.2 rad/s after the 0.1 s dead time
    assert veh.state.steer <= 1.2 * 0.2 + 1e-9


def test_tracks_speed_on_a_straight_line():
    ref = np.column_stack([np.linspace(0, 200, 101), np.zeros(101)])
    log = _drive(ref, np.full(101, 6.0), np.zeros(101), 15.0)
    assert abs(log[-1, 3] - 6.0) < 0.2
    assert np.abs(log[:, 1]).max() < 1e-6


def test_follows_a_curve_from_an_offset_start():
    r = 25.0
    a = np.linspace(-math.pi / 2, math.pi / 2, 200)
    ref = np.column_stack([25.0 + r * np.cos(a), r + r * np.sin(a)])  # left turn from (25, 0)
    ref = np.vstack([np.column_stack([np.linspace(-30, 25, 50)[:-1], np.zeros(49)]), ref])
    log = _drive(ref, np.full(len(ref), 5.0), np.zeros(len(ref)), 18.0, x0=-30.0, y0=1.0)
    err = [abs(_nearest_dist(ref, x, y)) for x, y in log[-200:, :2]]
    assert max(err) < 0.5


def test_stop_profile_brakes_and_holds():
    ref = np.column_stack([np.linspace(0, 40, 21), np.zeros(21)])
    log = _drive(ref, np.zeros(21), np.full(21, -2.5), 6.0, v0=5.0)
    assert log[-1, 3] == 0.0
    stop_x = log[-1, 0]
    assert 3.0 < stop_x < 8.0  # about v^2 / (2 * 2.5) plus delays


def _nearest_dist(xy, x, y):
    i, f, _ = _nearest_on_polyline(xy, x, y)
    p = xy[i] + f * (xy[min(i + 1, len(xy) - 1)] - xy[i])
    return float(np.hypot(p[0] - x, p[1] - y))


def test_gate_restriction_matches_the_cpp_gate():
    from driveaware.interop.mini_stack import restrict_speeds

    v = restrict_speeds(np.full(4, 6.0), np.array([0.0, 0.2, 0.4, 2.0]), 5.0, 0.0)
    np.testing.assert_allclose(v, [5.0, 4.5, 4.0, 0.0])  # 2.5 m/s^2 from the current speed
    v = restrict_speeds(np.array([2.0, 6.0]), np.array([0.0, 1.0]), 6.0, 3.0)
    np.testing.assert_allclose(v, [2.0, 3.5])  # never above the plan, never below the cap


def test_offline_loop_drives_and_compensates_delay():
    from driveaware.interop.mini_stack import MiniLoopConfig, MiniStackLoop

    ref = np.column_stack([np.linspace(0, 100, 51), np.zeros(51)])
    for comp in (0.0, 0.2):
        loop = MiniStackLoop(MiniLoopConfig(delay_compensation=comp))
        loop.reset(0.0, 0.5, 0.0, 4.0)  # 0.5 m left of the path
        for _ in range(80):
            s = loop.run(ref, np.full(51, 4.0), np.zeros(51), 0.1)
        assert abs(s.y) < 0.05 and abs(s.v - 4.0) < 0.2 and s.x > 25.0
