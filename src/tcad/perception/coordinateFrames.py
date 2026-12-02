"""Coordinate frames.

Conventions (used everywhere in T-CAD):
  * World frame: right-handed, metres, x east, y north, origin at the intersection centre.
  * Vehicle frame: origin at the vehicle reference point (sensor mount = box centre),
    x forward, y left. Yaw is measured counter-clockwise from world +x, in radians.
  * Simulation time is in seconds and advances in fixed steps ``dt`` (default 0.1 s).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def wrapAngle(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


@dataclass(frozen=True)
class Pose2D:
    x: float
    y: float
    yaw: float

    def rotation(self) -> np.ndarray:
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return np.array([[c, -s], [s, c]])

    def toWorld(self, pointsLocal: np.ndarray) -> np.ndarray:
        points = np.atleast_2d(np.asarray(pointsLocal, dtype=float))
        return points @ self.rotation().T + np.array([self.x, self.y])

    def toLocal(self, pointsWorld: np.ndarray) -> np.ndarray:
        points = np.atleast_2d(np.asarray(pointsWorld, dtype=float))
        return (points - np.array([self.x, self.y])) @ self.rotation()

    def compose(self, other: "Pose2D") -> "Pose2D":
        """Pose of ``other`` (expressed in this frame) in world frame."""
        p = self.toWorld(np.array([[other.x, other.y]]))[0]
        return Pose2D(float(p[0]), float(p[1]), float(wrapAngle(self.yaw + other.yaw)))

    def asTuple(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.yaw)
