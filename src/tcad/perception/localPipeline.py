"""Vehicle-local perception pipeline (stage 1 of the two-stage fusion design).

Stage 1 - *intra-vehicle* fusion: LiDAR occupancy + LiDAR/radar/camera detections of
one vehicle are combined here. Stage 2 - *inter-vehicle* corroboration - happens only
in ``tcad.models`` on received V2V reports. The two stages are kept in separate code
paths and separately configurable.

Inputs are only sensor outputs, the vehicle's *estimated* pose and the public road map
(ROI grid). No ground truth is accessible from this module.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from tcad.perception.coordinateFrames import Pose2D
from tcad.perception.detections import Detection, vehicleLength, vehicleWidth, fuseIntraVehicle, lidarDetections
from tcad.perception.occupancy import occupiedCode, unknownCode, GridSpec, OccupancyObservation, buildOccupancy
from tcad.perception.tracking import Track, Tracker
from tcad.sensors.base import SensorSuiteOutput


@dataclass
class LocalPerceptionResult:
    agentId: str
    timestamp: float
    frame: int
    estimatedPose: Pose2D
    occupancy: OccupancyObservation
    detections: list[Detection]
    tracks: list[Track] = field(default_factory=list)
    summary: dict = field(default_factory=dict)


class LocalPerception:
    def __init__(self, agentId: str, grid: GridSpec, configuration: dict, enabledSensors: list[str],
                 vehicleDims: tuple[float, float] = (vehicleLength, vehicleWidth)):
        self.agentId = agentId
        self.grid = grid
        self.configuration = configuration
        self.enabled = list(enabledSensors)
        self.dims = vehicleDims
        tcfg = configuration.get("tracking", {})
        self.tracker = Tracker(gate=float(tcfg.get("gate", 3.0)), alpha=float(tcfg.get("alpha", 0.6)),
                               beta=float(tcfg.get("beta", 0.25)), maxMisses=int(tcfg.get("maxMisses", 3)),
                               minHits=int(tcfg.get("minHits", 2)))

    def _radarToDetections(self, radar, pose: Pose2D) -> list[Detection]:
        out = []
        for r in radar:
            ang = pose.yaw + r.bearing
            x, y = pose.x + r.range * np.cos(ang), pose.y + r.range * np.sin(ang)
            out.append(Detection(self.agentId, "radar", float(x), float(y), float(ang), vehicleLength,
                                 vehicleWidth, r.confidence, r.timestamp, sensors=("radar",)))
        return out

    def _cameraToDetections(self, cam, pose: Pose2D) -> list[Detection]:
        out = []
        for c in cam:
            ang = pose.yaw + c.bearing
            x, y = pose.x + c.rangeEstimate * np.cos(ang), pose.y + c.rangeEstimate * np.sin(ang)
            out.append(Detection(self.agentId, "camera", float(x), float(y), float(ang), vehicleLength,
                                 vehicleWidth, c.confidence, c.timestamp, sensors=("camera",)))
        return out

    def process(self, sensors: SensorSuiteOutput, estimatedPose: Pose2D, timestamp: float, frame: int,
                keepPolygons: bool = True) -> LocalPerceptionResult:
        occConfig = self.configuration.get("occupancy", {})
        detectionConfig = self.configuration.get("detection", {})
        fusionConfig = self.configuration.get("intraVehicleFusion", {})
        origin = np.array([estimatedPose.x, estimatedPose.y])
        scan = sensors.lidar
        footprint = (estimatedPose.x, estimatedPose.y, estimatedPose.yaw, self.dims[0], self.dims[1])
        if scan is not None and "lidar" in self.enabled:
            occ, clusters = buildOccupancy(self.agentId, timestamp, frame, self.grid, origin, estimatedPose.yaw,
                                            scan.localAngles, scan.ranges.astype(float),
                                            scan.groundExtent.astype(float), scan.maxRange, occConfig,
                                            ownFootprint=footprint, keepPolygons=keepPolygons)
            lidarDetectionList = lidarDetections(clusters, origin, self.agentId, timestamp, detectionConfig, scan.maxRange)
        else:
            codes = np.zeros(self.grid.numberOfCells, dtype=np.int8)
            codes[self.grid.cellsInBox(*footprint)] = occupiedCode
            occ = OccupancyObservation(self.agentId, timestamp, frame, codes, origin)
            lidarDetectionList = []
        others: list[Detection] = []
        if "radar" in self.enabled:
            others += self._radarToDetections(sensors.radar, estimatedPose)
        if "camera" in self.enabled:
            others += self._cameraToDetections(sensors.camera, estimatedPose)
        detections = fuseIntraVehicle(lidarDetectionList, others, fusionConfig) if others else lidarDetectionList
        if fusionConfig.get("detectionsToOccupancy", True) and others:
            thr = float(fusionConfig.get("occupancyMinConfidence", 0.7))
            for d in detections:
                if "lidar" in d.sensors or d.confidence < thr:
                    continue
                cells = self.grid.cellsInBox(d.x, d.y, d.yaw, d.length * 0.8, d.width * 0.8)
                fill = cells[occ.codes[cells] == unknownCode]
                occ.codes[fill] = occupiedCode
        detections = self.tracker.update(detections, timestamp)
        summary = {"numberOfLidarReturns": scan.numberOfReturns if scan is not None else 0,
                   "numberOfLidarDetections": len(lidarDetectionList), "numberOfRadar": len(sensors.radar),
                   "numberOfCamera": len(sensors.camera), "numberOfDetections": len(detections),
                   "meanDetectionConfidence": float(np.mean([d.confidence for d in detections])) if detections else float("nan"),
                   **occ.counts()}
        return LocalPerceptionResult(self.agentId, timestamp, frame, estimatedPose, occ, detections,
                                     list(self.tracker.confirmed()), summary)
