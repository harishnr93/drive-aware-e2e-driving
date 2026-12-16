"""Pure-numpy helpers for Autoware interoperability (no ROS imports; tested on CPU).

Autoware's ``base_link`` is the rear-axle centre with x forward, y left, which is exactly the
``ego`` frame of this project, so predicted waypoints need only a planar transform into ``map``.
An ``autoware_planning_msgs/Trajectory`` is a list of points with pose, longitudinal velocity
and time from start; :func:`trajectory_arrays` produces those fields.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from driveaware.core.frames import Pose2D


@dataclass(frozen=True)
class TrajectoryArrays:
    t: np.ndarray  # s from now, [N + 1]
    x: np.ndarray  # m, map frame
    y: np.ndarray
    yaw: np.ndarray  # rad, map frame, direction of travel
    v: np.ndarray  # m/s, longitudinal velocity


def ego_to_map(points_ego: np.ndarray, pose: Pose2D) -> np.ndarray:
    """[N, 2] points in the ego frame -> [N, 2] in the parent (map) frame."""
    c, s = np.cos(pose.yaw), np.sin(pose.yaw)
    p = np.asarray(points_ego, np.float64)
    return np.column_stack([pose.x + c * p[:, 0] - s * p[:, 1], pose.y + s * p[:, 0] + c * p[:, 1]])


def trajectory_arrays(
    waypoints_ego: np.ndarray,
    pose: Pose2D,
    current_speed: float,
    dt: float = 0.2,
    min_step: float = 1e-3,
) -> TrajectoryArrays:
    """Current pose (t = 0) followed by the N predicted waypoints at t = dt, 2 dt, ...

    Velocity of point k is the distance from point k-1 divided by ``dt``; the first point
    carries the current speed. Yaw follows the direction of travel; where the car barely moves
    (step < ``min_step``) the previous yaw is kept, starting from the ego yaw.
    """
    wp = np.asarray(waypoints_ego, np.float64).reshape(-1, 2)
    pts = np.vstack([[pose.x, pose.y], ego_to_map(wp, pose)])
    d = np.diff(pts, axis=0)
    step = np.hypot(d[:, 0], d[:, 1])
    yaw = np.empty(len(pts))
    yaw[0] = pose.yaw
    for k in range(1, len(pts)):
        yaw[k] = np.arctan2(d[k - 1, 1], d[k - 1, 0]) if step[k - 1] >= min_step else yaw[k - 1]
    v = np.concatenate([[current_speed], step / dt])
    t = np.arange(len(pts)) * dt
    return TrajectoryArrays(t, pts[:, 0], pts[:, 1], yaw, v)


def yaw_to_quaternion(yaw: float) -> tuple[float, float, float, float]:
    """(x, y, z, w) for a rotation about +z."""
    return 0.0, 0.0, float(np.sin(yaw / 2.0)), float(np.cos(yaw / 2.0))
