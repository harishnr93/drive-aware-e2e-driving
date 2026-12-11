import math

import numpy as np

from driveaware.core.frames import Pose2D
from driveaware.interop.autoware import ego_to_map, trajectory_arrays, yaw_to_quaternion


def test_ego_to_map_rotates_and_translates():
    pose = Pose2D(10.0, -2.0, math.pi / 2)  # facing +y
    out = ego_to_map(np.array([[1.0, 0.0], [0.0, 1.0]]), pose)
    np.testing.assert_allclose(out, [[10.0, -1.0], [9.0, -2.0]], atol=1e-12)


def test_straight_trajectory_fields():
    pose = Pose2D(0.0, 0.0, 0.3)
    wp = np.column_stack([np.arange(1, 11) * 1.0, np.zeros(10)])  # 1 m per 0.2 s = 5 m/s
    tr = trajectory_arrays(wp, pose, current_speed=4.0)
    assert len(tr.t) == 11
    np.testing.assert_allclose(tr.t, np.arange(11) * 0.2)
    np.testing.assert_allclose(tr.yaw, 0.3, atol=1e-12)
    assert tr.v[0] == 4.0
    np.testing.assert_allclose(tr.v[1:], 5.0)
    np.testing.assert_allclose([tr.x[-1], tr.y[-1]], [10 * math.cos(0.3), 10 * math.sin(0.3)])


def test_stopped_trajectory_keeps_ego_yaw():
    pose = Pose2D(5.0, 5.0, -1.0)
    tr = trajectory_arrays(np.zeros((10, 2)), pose, current_speed=0.0)
    np.testing.assert_allclose(tr.yaw, -1.0)
    np.testing.assert_allclose(tr.v, 0.0)


def test_left_turn_yaw_increases():
    a = np.linspace(0.1, 1.0, 10)
    wp = np.column_stack([10 * np.sin(a), 10 * (1 - np.cos(a))])  # arc to the left
    tr = trajectory_arrays(wp, Pose2D(0.0, 0.0, 0.0), 5.0)
    assert np.all(np.diff(tr.yaw) > 0)


def test_quaternion_yaw():
    x, y, z, w = yaw_to_quaternion(math.pi / 2)
    assert (x, y) == (0.0, 0.0)
    assert math.isclose(2 * math.atan2(z, w), math.pi / 2)
