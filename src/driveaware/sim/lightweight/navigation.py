"""GPS-style navigation target points (Phase 9: competent driver).

The route is published only as sparse points every ``spacing`` metres of arc length, as a
navigation system would provide. The policy receives the next such point that is at least
``min_ahead`` metres ahead of the ego, in the ego frame. It therefore knows where the route
goes, but not the lane centreline in between (that still has to come from the camera).
"""

from __future__ import annotations

import math

import numpy as np

from driveaware.core.frames import Pose2D, world_to_ego
from driveaware.sim.lightweight.route import Route

SPACING = 25.0  # m between published route points
MIN_AHEAD = 5.0  # m: a point closer than this is skipped


def target_arc_length(
    route_length: float, s: float, spacing: float = SPACING, min_ahead: float = MIN_AHEAD
) -> float:
    k = math.ceil((s + min_ahead) / spacing)
    return min(k * spacing, route_length)


def target_point(
    route: Route, s: float, pose: Pose2D, spacing: float = SPACING, min_ahead: float = MIN_AHEAD
) -> np.ndarray:
    """[2] float32 target point in the ego frame for route progress ``s``."""
    s_t = target_arc_length(route.length, s, spacing, min_ahead)
    xy = route.path.interpolate(s_t)[:2]
    return world_to_ego(xy[None], pose)[0].astype(np.float32)
