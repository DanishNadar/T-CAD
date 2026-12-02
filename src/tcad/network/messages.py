"""V2V perception messages (contents a participant chooses to share).

Transport-layer integrity (signatures, MACs) can authenticate *who* sent a message,
but cannot show that its *content* matches the physical world. T-CAD therefore treats
message content as a claim to be corroborated, never as ground truth.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from tcad.perception.detections import Detection
from tcad.perception.occupancy import OccupancyObservation


@dataclass
class V2VMessage:
    messageId: str
    sender: str
    frame: int
    timestamp: float                # sensor timestamp as stamped by the sender's clock (s)
    sendTime: float                # true simulation time of transmission (s)
    senderPose: tuple              # (x, y, yaw) estimated by the sender, world frame
    occupancy: OccupancyObservation # polygons + derived ROI grid (world frame)
    detections: list[Detection]
    uncertainty: dict = field(default_factory=dict)      # e.g. sensor noise metadata
    sensorAvailability: dict = field(default_factory=dict)
    coordinateFrame: str = "world"

    def sizeBytes(self) -> int:
        """Approximate wire size if polygons + detections were sent (as in CAD)."""
        numberOfVertices = 0 if self.occupancy.freePolygon is None else len(self.occupancy.freePolygon)
        numberOfVertices += sum(len(p) for p in self.occupancy.occupiedPolygons)
        return 64 + 8 * numberOfVertices + 48 * len(self.detections)

    def summary(self) -> dict:
        c = self.occupancy.counts()
        return {"messageId": self.messageId, "sender": self.sender, "frame": self.frame, "timestamp": self.timestamp,
                "sendTime": self.sendTime, "numberOfDetections": len(self.detections),
                "numberOfFreeCells": c["free"], "numberOfOccupiedCells": c["occupied"], "sizeBytes": self.sizeBytes()}


def detectionsArray(detections: list[Detection]) -> np.ndarray:
    if not detections:
        return np.zeros((0, 7))
    return np.array([[d.x, d.y, d.yaw, d.length, d.width, d.vx, d.vy] for d in detections])
