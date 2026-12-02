"""Per-frame records produced by the simulation engine.

``FrameRecord`` holds everything the vehicles / models may see (sensor outputs, local
perception, messages). ``FrameTruth`` holds ground truth and labels; it is consumed
only by evaluation, logging and visualisation (never by models). A ``Trace`` is the
complete recorded experiment that every model configuration is replayed on.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from tcad.network.messages import V2VMessage
from tcad.perception.localPipeline import LocalPerceptionResult
from tcad.sensors.base import SensorSuiteOutput, SensorSuiteTruth

traceFormatVersion = 1


@dataclass
class VehicleFrame:
    agentId: str
    timestamp: float
    frame: int
    sensors: SensorSuiteOutput
    perception: LocalPerceptionResult
    sentMessageId: str | None = None


@dataclass
class FrameRecord:
    frame: int
    time: float
    vehicles: dict[str, VehicleFrame]
    inbox: dict[str, list[str]]                       # receiver -> msg ids delivered this frame
    newMessages: dict[str, V2VMessage] = field(default_factory=dict)  # messages sent this frame


@dataclass
class FaultLabel:
    agentId: str
    faultTypes: list[str]
    fabrication: bool                                 # synthetic contradictory report active
    benignFault: bool                                # benign sensor / localisation fault active
    faultIds: list[str] = field(default_factory=list)
    fabricatedCells: np.ndarray | None = None        # ROI cells whose shared claim was altered
    targetEntity: str | None = None


@dataclass
class FrameTruth:
    frame: int
    time: float
    entityStates: list[dict]
    groundTruthOccupied: np.ndarray                           # (numberOfCells,) bool
    truePoses: dict[str, tuple]
    visibility: dict[str, dict[str, float]]           # observer -> entity -> visible fraction
    labels: dict[str, FaultLabel]
    sensorTruth: dict[str, SensorSuiteTruth] = field(default_factory=dict)
    disturbanceBlobs: list = field(default_factory=list)


@dataclass
class Trace:
    runId: str
    scenario: dict
    seed: int
    config: dict
    gridParams: dict
    frames: list[FrameRecord] = field(default_factory=list)
    truths: list[FrameTruth] = field(default_factory=list)
    messages: dict[str, V2VMessage] = field(default_factory=dict)
    networkLog: list[dict] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    version: int = traceFormatVersion

    @property
    def agentIds(self) -> list[str]:
        ids = set()
        for fr in self.frames:
            ids.update(fr.vehicles)
        return sorted(ids)

    @property
    def numberOfFrames(self) -> int:
        return len(self.frames)
