"""Persistent world entities. Their true state is ground truth (environment side only)."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from tcad.perception.geometry import boxCorners, cornersToSegments
from tcad.simulation.roads import Path


class EntityKind(str, Enum):
    cav = "cav"                # connected, sensing vehicle (agent)
    traffic = "traffic"        # non-connected moving vehicle
    parked = "parked"          # parked vehicle on a shoulder
    obstacle = "obstacle"      # roadside / on-road static obstacle (barrier, debris)
    building = "building"      # off-road occluder (outside the ROI)


@dataclass
class SpeedEvent:
    """Target-speed schedule entry: from time ``t`` (s) the target speed is ``speed`` (m/s)."""
    t: float
    speed: float


@dataclass
class Entity:
    entityId: str
    kind: EntityKind
    length: float
    width: float
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    speed: float = 0.0
    targetSpeed: float = 0.0
    path: Path | None = None
    s: float = 0.0
    schedule: list[SpeedEvent] = field(default_factory=list)
    active: bool = True
    polygon: np.ndarray | None = None   # explicit polygon (buildings)

    def __post_init__(self):
        if self.path is not None:
            self.syncToPath()

    @property
    def isStatic(self) -> bool:
        return self.path is None

    @property
    def velocity(self) -> np.ndarray:
        if self.path is None or not self.active:
            return np.zeros(2)
        return self.speed * np.array([np.cos(self.yaw), np.sin(self.yaw)])

    def syncToPath(self) -> None:
        p = self.path.pointAt(self.s)
        self.x, self.y = float(p[0]), float(p[1])
        self.yaw = self.path.headingAt(self.s)

    def corners(self) -> np.ndarray:
        if self.polygon is not None:
            return self.polygon
        return boxCorners(self.x, self.y, self.yaw, self.length, self.width)

    def segments(self) -> np.ndarray:
        return cornersToSegments(self.corners())

    def stateDict(self) -> dict:
        v = self.velocity
        return {"entityId": self.entityId, "kind": self.kind.value, "x": float(self.x),
                "y": float(self.y), "yaw": float(self.yaw), "vx": float(v[0]), "vy": float(v[1]),
                "speed": float(self.speed), "length": self.length, "width": self.width,
                "active": bool(self.active)}
