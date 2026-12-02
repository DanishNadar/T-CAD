"""Sensor data containers.

Sensor *simulators* are environment-side components: they read world geometry to
synthesise measurements. Their *outputs* (``LidarScan``, ``RadarDetection``,
``CameraDetection``) contain only what a real sensor would report. Ground-truth
associations needed for evaluation are returned in separate ``*Truth`` records that
are never passed to perception or anomaly-detection models.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class SceneGeometry:
    """Snapshot of world geometry for sensor simulation (environment side)."""
    segments: np.ndarray            # (M, 2, 2)
    owners: np.ndarray              # (M,) int index into entityIds
    entityIds: list[str]
    entityStates: list[dict]       # stateDict() of each entity (same order)

    def excluding(self, entityId: str) -> tuple[np.ndarray, np.ndarray]:
        if entityId not in self.entityIds:
            return self.segments, self.owners
        k = self.entityIds.index(entityId)
        keep = self.owners != k
        return self.segments[keep], self.owners[keep]


@dataclass
class GhostBlob:
    """Spurious-return source (benign sensor artefact, e.g. spray/dust or a glitch).
    Rays crossing the circle return a point on it with probability ``acceptProbability``."""
    x: float
    y: float
    radius: float
    acceptProbability: float = 1.0
    label: str = "ghost"


@dataclass
class LidarScan:
    agentId: str
    timestamp: float
    frame: int
    localAngles: np.ndarray        # (R,) rad, vehicle frame
    ranges: np.ndarray              # (R,) m, nearest non-ground return; inf = none
    groundExtent: np.ndarray       # (R,) m, extent of visible ground returns
    maxRange: float
    droppedSector: tuple | None = None

    @property
    def numberOfReturns(self) -> int:
        return int(np.sum(np.isfinite(self.ranges)))


@dataclass
class LidarTruth:
    trueRanges: np.ndarray         # (R,) noise-free range to first real surface (inf none)
    hitEntity: list                # (R,) entity id or None
    ghostRays: np.ndarray          # (R,) bool: return produced by a ghost blob
    falseRays: np.ndarray          # (R,) bool: return produced by random false-return noise
    missedRays: np.ndarray         # (R,) bool: real surface missed


@dataclass
class RadarDetection:
    agentId: str
    timestamp: float
    range: float                    # m
    bearing: float                  # rad, vehicle frame
    radialVelocity: float          # m/s (positive = receding)
    confidence: float               # raw detector confidence (SNR proxy) in [0, 1]


@dataclass
class CameraDetection:
    agentId: str
    timestamp: float
    bearing: float                  # rad, vehicle frame
    rangeEstimate: float           # m (monocular-depth-like, noisy)
    confidence: float               # raw detector confidence in [0, 1]
    label: str = "vehicle"


@dataclass
class DetectionTruth:
    """Evaluation-only association of a radar/camera detection with a true entity."""
    entityId: str | None           # None = false positive
    sensor: str


@dataclass
class SensorSuiteOutput:
    lidar: LidarScan | None = None
    radar: list[RadarDetection] = field(default_factory=list)
    camera: list[CameraDetection] = field(default_factory=list)


@dataclass
class SensorSuiteTruth:
    lidar: LidarTruth | None = None
    radar: list[DetectionTruth] = field(default_factory=list)
    camera: list[DetectionTruth] = field(default_factory=list)
