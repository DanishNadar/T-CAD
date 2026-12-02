"""Object detections and intra-vehicle sensor fusion (perception side, no ground truth).

Three distinct quantities are kept separate throughout T-CAD:
  * ``confidence``  - the *raw simulated detector confidence* reported by a sensor;
  * calibrated likelihoods (models/observationModel.py);
  * posterior occupancy probabilities (models/bayesianFusion.py, models/occupancyHmm.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from tcad.perception.geometry import boxCorners

vehicleLength, vehicleWidth = 4.6, 1.9


@dataclass
class Detection:
    source: str              # reporting agent id
    sensor: str              # lidar | radar | camera | fused | <fault-free label never stored here>
    x: float
    y: float
    yaw: float
    length: float
    width: float
    confidence: float        # raw detector confidence in [0, 1]
    timestamp: float
    vx: float = 0.0
    vy: float = 0.0
    trackId: int = -1
    numberOfPoints: int = 0
    sensors: tuple = field(default_factory=tuple)   # contributing sensors after intra-vehicle fusion

    def corners(self) -> np.ndarray:
        return boxCorners(self.x, self.y, self.yaw, self.length, self.width)

    @property
    def speed(self) -> float:
        return float(np.hypot(self.vx, self.vy))

    def asDict(self) -> dict:
        return {"source": self.source, "sensor": self.sensor, "x": self.x, "y": self.y, "yaw": self.yaw,
                "length": self.length, "width": self.width, "confidence": self.confidence,
                "timestamp": self.timestamp, "vx": self.vx, "vy": self.vy, "trackId": self.trackId,
                "numberOfPoints": self.numberOfPoints, "sensors": "+".join(self.sensors)}


def lidarDetections(clusters: list[np.ndarray], origin: np.ndarray, agentId: str, timestamp: float,
                     configuration: dict, maxRange: float) -> list[Detection]:
    """Turn object-return clusters into box detections.

    Filters mirror the authors' ``filterSegmentation`` heuristics (max extent 8 m,
    max range 50 m) adapted to 2D: at least ``minPoints`` returns.
    Only the visible surface is observed, so the box centre is pushed half a vehicle
    width away from the sensor along the line of sight.
    """
    minPoints = int(configuration.get("minPoints", 3))
    maxExtent = float(configuration.get("maxExtent", 8.0))
    out = []
    for points in clusters:
        if len(points) < minPoints:
            continue
        centroid = points.mean(axis=0)
        d = float(np.hypot(*(centroid - origin)))
        if d > maxRange:
            continue
        yaw, extMajor = lshapeAxis(points)
        if extMajor > maxExtent:
            continue
        box = fitBox(points, origin, yaw, extMajor)
        conf = float(np.clip(len(points) / 12.0, 0.0, 1.0) * (1.0 - 0.3 * d / maxRange))
        out.append(Detection(agentId, "lidar", *box, conf, timestamp, numberOfPoints=len(points), sensors=("lidar",)))
    return out


def lshapeAxis(points: np.ndarray, stepDeg: float = 2.0) -> tuple[float, float]:
    """Orientation of the minimum-area bounding rectangle (search over [0, 90) degrees).
    Unlike PCA, this aligns with the sides of an L-shaped (corner) view. Returns
    (yaw of the longer rectangle side, extent along it)."""
    if len(points) < 2:
        return 0.0, 0.0
    angles = np.deg2rad(np.arange(0.0, 90.0, stepDeg))
    c, s = np.cos(angles), np.sin(angles)
    u = points[:, 0:1] * c + points[:, 1:2] * s          # (P, A)
    v = -points[:, 0:1] * s + points[:, 1:2] * c
    eu, ev = np.ptp(u, axis=0), np.ptp(v, axis=0)
    area = np.maximum(eu, 0.05) * np.maximum(ev, 0.05)
    k = int(np.argmin(area))
    yaw = float(angles[k])
    if ev[k] > eu[k]:
        return yaw + np.pi / 2, float(ev[k])
    return yaw, float(eu[k])


def fitBox(points: np.ndarray, origin: np.ndarray, yaw: float, extMajor: float) -> tuple:
    """Fit an oriented box to the *visible surface* of an object (L-shape style).

    * major extent >= 3 m  -> vehicle side visible: length along the major axis;
    * 1.5 m .. 3 m         -> vehicle front/rear (or partial side): width along the major
                              axis, length extends away from the sensor;
    * < 1.5 m              -> small object: box = observed extent (+0.2 m), not extended.
    Along each axis the box is anchored at the visible face nearest to the sensor and
    extends away from it (we cannot see behind the surface)."""
    c, s = np.cos(yaw), np.sin(yaw)
    u = points @ np.array([c, s])
    v = points @ np.array([-s, c])
    ou, ov = float(origin @ np.array([c, s])), float(origin @ np.array([-s, c]))
    if extMajor >= 3.0:
        dims = (vehicleLength, vehicleWidth)
    elif extMajor >= 1.5:
        dims = (vehicleWidth, vehicleLength)
    else:
        dims = (max(float(np.ptp(u)) + 0.2, 0.5), max(float(np.ptp(v)) + 0.2, 0.5))

    def span(vals, sensor, dim):
        lo, hi = float(vals.min()), float(vals.max())
        if hi - lo >= 0.8 * dim:
            mid = (lo + hi) / 2
            return mid - dim / 2, mid + dim / 2
        return (lo, lo + dim) if sensor <= lo else (hi - dim, hi)

    u0, u1 = span(u, ou, dims[0])
    v0, v1 = span(v, ov, dims[1])
    cu, cv = (u0 + u1) / 2, (v0 + v1) / 2
    cx, cy = cu * c - cv * s, cu * s + cv * c
    length, width = dims
    if width > length:   # keep yaw along the longer side
        yaw, length, width = yaw + np.pi / 2, width, length
    return float(cx), float(cy), float(np.arctan2(np.sin(yaw), np.cos(yaw))), float(length), float(width)


def fuseIntraVehicle(lidar: list[Detection], others: list[Detection], configuration: dict) -> list[Detection]:
    """Associate radar/camera detections with LiDAR detections (greedy nearest neighbour).

    ``confidenceCombination``:
      * ``noisyOr``: 1 - prod(1 - c_i). Assumes conditionally independent sensor errors.
      * ``max`` (default): conservative; does not assume independence (sensors may share
        a common disturbance, e.g. weather), so agreement does not inflate confidence.
    Unassociated non-LiDAR detections are kept only above ``standaloneMinConfidence``.
    """
    gate = float(configuration.get("associationGate", 2.5))
    mode = configuration.get("confidenceCombination", "max")
    standalone = float(configuration.get("standaloneMinConfidence", 0.6))
    fused = [replace(d) for d in lidar]
    used = np.zeros(len(others), dtype=bool)
    for f in fused:
        confs = [f.confidence]
        sensors = list(f.sensors)
        for j, o in enumerate(others):
            if used[j]:
                continue
            if np.hypot(o.x - f.x, o.y - f.y) <= gate:
                used[j] = True
                confs.append(o.confidence)
                sensors.append(o.sensor)
        if len(confs) > 1:
            f.confidence = float(1 - np.prod([1 - c for c in confs])) if mode == "noisyOr" else float(max(confs))
            f.sensor = "fused"
            f.sensors = tuple(sensors)
    for j, o in enumerate(others):
        if not used[j] and o.confidence >= standalone:
            fused.append(replace(o, sensors=(o.sensor,)))
    return fused
