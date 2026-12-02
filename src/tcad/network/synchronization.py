"""Temporal / spatial synchronisation of received reports (CAD Section 5 analogue).

A report generated at sender time t_s is used by the ego at time t_e > t_s. Moving
objects listed in the report's detection summary (with tracker velocity estimates) are
advanced by v * (t_e - t_s): their old footprint becomes Unknown (conservative - we do
not invent Free space) and their predicted footprint becomes Occupied. This mirrors the
authors' ``predictArea`` step. Reports older than ``maxAge`` are discarded.

The timestamp used is the one stamped by the *sender's* clock, so clock offsets
(synchronisation error) propagate into the alignment exactly as they would in practice.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from tcad.network.messages import V2VMessage
from tcad.perception.detections import Detection
from tcad.perception.occupancy import occupiedCode, unknownCode, GridSpec


@dataclass
class AlignedReport:
    sender: str
    messageId: str
    messageTimestamp: float
    egoTime: float
    codes: np.ndarray                 # (numberOfCells,) int8 after motion compensation
    distance: np.ndarray              # (numberOfCells,) float32, sender sensor -> cell distance (m)
    detections: list[Detection]
    senderPose: tuple
    isNew: bool = True               # False if this message was already consumed earlier
    compensatedCells: int = 0
    meta: dict = field(default_factory=dict)

    @property
    def age(self) -> float:
        return self.egoTime - self.messageTimestamp


def alignReport(message: V2VMessage, egoTime: float, grid: GridSpec, configuration: dict, isNew: bool = True) -> AlignedReport | None:
    maxAge = float(configuration.get("maxAge", 0.5))
    age = egoTime - message.timestamp
    if age > maxAge:
        return None
    codes = message.occupancy.codes.copy()
    dist = message.occupancy.distances(grid)
    detections = list(message.detections)
    numberOfComp = 0
    if configuration.get("motionCompensation", True) and age > 1e-6:
        minSpeed = float(configuration.get("minSpeed", 0.5))
        margin = float(configuration.get("footprintMargin", 0.25))
        moved = []
        newOcc = []
        for d in detections:
            if d.speed < minSpeed:
                moved.append(d)
                continue
            dx, dy = d.vx * age, d.vy * age
            # occupied cells reported around this object (box + margin) are translated
            region = grid.cellsInBox(d.x, d.y, d.yaw, d.length, d.width, margin)
            occCells = region[message.occupancy.codes[region] == occupiedCode]
            # the swept area (old + new footprint) becomes Unknown: we do not invent free space
            swept = np.union1d(region, grid.cellsInBox(d.x + dx, d.y + dy, d.yaw, d.length, d.width, margin))
            codes[swept[codes[swept] != occupiedCode]] = unknownCode
            codes[occCells] = unknownCode
            tgt = grid.worldToIndex(grid.cx[occCells] + dx, grid.cy[occCells] + dy)
            newOcc.append(tgt[tgt >= 0])
            numberOfComp += len(occCells)
            moved.append(replace(d, x=float(d.x + dx), y=float(d.y + dy), timestamp=egoTime))
        for cells in newOcc:   # translated occupied cells override free (authors' predictArea)
            codes[cells] = occupiedCode
        detections = moved
    dist = np.where(codes != unknownCode, dist, np.nan).astype(np.float32)
    return AlignedReport(message.sender, message.messageId, message.timestamp, egoTime, codes, dist, detections,
                         message.senderPose, isNew, numberOfComp)
