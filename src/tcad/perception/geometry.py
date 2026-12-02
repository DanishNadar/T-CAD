"""2D geometry primitives (pure functions, no simulation state)."""
from __future__ import annotations

import numpy as np


def boxCorners(x: float, y: float, yaw: float, length: float, width: float) -> np.ndarray:
    """Corners (4, 2) of an oriented rectangle, counter-clockwise starting rear-right."""
    c, s = np.cos(yaw), np.sin(yaw)
    hl, hw = length / 2.0, width / 2.0
    local = np.array([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]])
    rot = np.array([[c, -s], [s, c]])
    return local @ rot.T + np.array([x, y])


def cornersToSegments(corners: np.ndarray) -> np.ndarray:
    """(4, 2) corners -> (4, 2, 2) edges."""
    return np.stack([corners, np.roll(corners, -1, axis=0)], axis=1)


def raySegmentIntersections(origin: np.ndarray, angles: np.ndarray, segments: np.ndarray,
                              maxRange: float) -> tuple[np.ndarray, np.ndarray]:
    """Cast rays from ``origin`` at world ``angles`` against ``segments`` (M, 2, 2).

    Returns (ranges (R,), segment index (R,)); range = inf and index = -1 for no hit
    within ``maxRange``. Fully vectorised: O(R * M).
    """
    angles = np.asarray(angles, dtype=float)
    numberOfRays = angles.shape[0]
    if segments.size == 0:
        return np.full(numberOfRays, np.inf), np.full(numberOfRays, -1, dtype=int)
    d = np.stack([np.cos(angles), np.sin(angles)], axis=1)            # (R, 2)
    p = segments[:, 0, :]                                               # (M, 2)
    e = segments[:, 1, :] - segments[:, 0, :]                           # (M, 2)
    w = p - origin                                                      # (M, 2)
    # Solve origin + t*d = p + u*e  ->  t*d - u*e = w
    denom = d[:, None, 0] * (-e[None, :, 1]) - d[:, None, 1] * (-e[None, :, 0])   # (R, M)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (w[None, :, 0] * (-e[None, :, 1]) - w[None, :, 1] * (-e[None, :, 0])) / denom
        u = (d[:, None, 0] * w[None, :, 1] - d[:, None, 1] * w[None, :, 0]) / denom
    valid = (np.abs(denom) > 1e-12) & (t > 1e-9) & (u >= 0.0) & (u <= 1.0) & (t <= maxRange)
    t = np.where(valid, t, np.inf)
    index = np.argmin(t, axis=1)
    ranges = t[np.arange(numberOfRays), index]
    index = np.where(np.isfinite(ranges), index, -1)
    return ranges, index


def segmentBlocked(origin: np.ndarray, targets: np.ndarray, segments: np.ndarray,
                    tolerance: float = 0.05) -> np.ndarray:
    """For each target point (K, 2), True if the straight path from origin is blocked
    by any segment before reaching the target (minus ``tolerance`` metres)."""
    targets = np.atleast_2d(targets)
    vec = targets - origin
    dist = np.hypot(vec[:, 0], vec[:, 1])
    ang = np.arctan2(vec[:, 1], vec[:, 0])
    ranges, _ = raySegmentIntersections(origin, ang, segments, float(dist.max() + 1.0) if dist.size else 1.0)
    return ranges < dist - tolerance


def pointsInOrientedBox(px: np.ndarray, py: np.ndarray, x: float, y: float, yaw: float,
                           length: float, width: float, margin: float = 0.0) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    dx, dy = px - x, py - y
    lx = dx * c + dy * s
    ly = -dx * s + dy * c
    return (np.abs(lx) <= length / 2 + margin) & (np.abs(ly) <= width / 2 + margin)


def polygonArea(poly: np.ndarray) -> float:
    x, y = poly[:, 0], poly[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def principalAxis(points: np.ndarray) -> tuple[float, float, float]:
    """Return (yaw of principal axis, extent along axis, extent across axis)."""
    if len(points) < 2:
        return 0.0, 0.0, 0.0
    centred = points - points.mean(axis=0)
    cov = centred.T @ centred / max(len(points) - 1, 1)
    evals, evecs = np.linalg.eigh(cov)
    major = evecs[:, np.argmax(evals)]
    yaw = float(np.arctan2(major[1], major[0]))
    c, s = np.cos(yaw), np.sin(yaw)
    lx = centred @ np.array([c, s])
    ly = centred @ np.array([-s, c])
    return yaw, float(np.ptp(lx)), float(np.ptp(ly))
