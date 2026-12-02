"""Line-of-sight visibility (environment side; used by camera/radar simulators and by
evaluation-only visibility logs)."""
from __future__ import annotations

import numpy as np

from tcad.perception.geometry import boxCorners, segmentBlocked
from tcad.sensors.base import SceneGeometry


def entitySamplePoints(state: dict) -> np.ndarray:
    """Corners, edge midpoints and centre of an entity box (9 points)."""
    c = boxCorners(state["x"], state["y"], state["yaw"], state["length"], state["width"])
    mids = (c + np.roll(c, -1, axis=0)) / 2
    return np.vstack([c, mids, [[state["x"], state["y"]]]])


def visibleFraction(origin: np.ndarray, observerId: str, targetState: dict, scene: SceneGeometry,
                     maxRange: float) -> float:
    """Fraction of target sample points with an unobstructed line of sight within range.
    The target's own edges are excluded so that its silhouette counts as visible."""
    points = entitySamplePoints(targetState)
    dist = np.hypot(points[:, 0] - origin[0], points[:, 1] - origin[1])
    inRange = dist <= maxRange
    if not np.any(inRange):
        return 0.0
    keep = np.ones(len(scene.owners), dtype=bool)
    for eid in (observerId, targetState["entityId"]):
        if eid in scene.entityIds:
            keep &= scene.owners != scene.entityIds.index(eid)
    blocked = segmentBlocked(origin, points[inRange], scene.segments[keep])
    return float(np.sum(~blocked) / len(points))
