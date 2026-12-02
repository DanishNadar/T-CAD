"""Connected vehicle agents.

A ``VehicleAgent`` couples a physical ``Entity`` (environment side) with its own sensor
suite and its own ``LocalPerception`` pipeline (perception side). Each agent keeps its
own observation history, detections, received messages and diagnostics; it never reads
the central ground truth - its perception only sees sensor outputs and its *estimated*
pose.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from tcad.network.messages import V2VMessage
from tcad.perception.coordinateFrames import Pose2D, wrapAngle
from tcad.perception.detections import Detection
from tcad.perception.localPipeline import LocalPerception, LocalPerceptionResult
from tcad.perception.occupancy import GridSpec
from tcad.sensors.base import SceneGeometry, SensorSuiteOutput, SensorSuiteTruth
from tcad.sensors.camera import CameraSensor
from tcad.sensors.lidar import LidarSensor
from tcad.sensors.radar import RadarSensor
from tcad.simulation.entities import Entity


class VehicleAgent:
    def __init__(self, entity: Entity, grid: GridSpec, sensorConfig: dict, perceptionConfig: dict,
                 enabledSensors: list[str], rngSensor: np.random.Generator, rngLocalization: np.random.Generator,
                 history: int = 50):
        self.entity = entity
        self.agentId = entity.entityId
        self.enabled = list(enabledSensors)
        self.lidar = LidarSensor(sensorConfig.get("lidar", {})) if "lidar" in self.enabled else None
        self.radar = RadarSensor(sensorConfig.get("radar", {})) if "radar" in self.enabled else None
        self.camera = CameraSensor(sensorConfig.get("camera", {})) if "camera" in self.enabled else None
        self.localizationConfig = sensorConfig.get("localization", {})
        self.perception = LocalPerception(self.agentId, grid, perceptionConfig, self.enabled,
                                          (entity.length, entity.width))
        self.rngSensor = rngSensor
        self.rngLocalization = rngLocalization
        self.history: deque[LocalPerceptionResult] = deque(maxlen=history)
        self.received: deque[V2VMessage] = deque(maxlen=history)
        self._messageCounter = 0

    def sensorConfigSummary(self) -> dict:
        out = {"enabled": "+".join(self.enabled)}
        if self.lidar:
            out.update({"lidarRays": self.lidar.numberOfRays, "lidarRangeM": self.lidar.maxRange})
        if self.radar:
            out["radarRangeM"] = self.radar.maxRange
        if self.camera:
            out["cameraFovDeg"] = float(np.rad2deg(self.camera.fov))
        return out

    # --------------------------------------------------------------- environment side
    def sense(self, t: float, frame: int, scene: SceneGeometry, conditions: dict) -> tuple[SensorSuiteOutput, SensorSuiteTruth]:
        pose = (self.entity.x, self.entity.y, self.entity.yaw)
        out, truth = SensorSuiteOutput(), SensorSuiteTruth()
        if self.lidar is not None:
            out.lidar, truth.lidar = self.lidar.scan(self.agentId, t, frame, pose, scene, self.rngSensor,
                                                     conditions.get("ghosts"), conditions.get("droppedSector"))
        if self.radar is not None:
            out.radar, truth.radar = self.radar.detect(self.agentId, t, pose, self.entity.velocity, scene, self.rngSensor)
        if self.camera is not None:
            out.camera, truth.camera = self.camera.detect(self.agentId, t, pose, scene, self.rngSensor)
        return out, truth

    def computeEstimatedPose(self, offset: tuple = (0.0, 0.0, 0.0)) -> Pose2D:
        """Self-localisation estimate = true pose + bounded synthetic noise + fault offset."""
        sp = float(self.localizationConfig.get("positionSigma", 0.0))
        sy = np.deg2rad(float(self.localizationConfig.get("yawSigmaDeg", 0.0)))
        bound = float(self.localizationConfig.get("maxError", 1.0))
        n = self.rngLocalization.standard_normal(3)
        ex, ey = np.clip(n[0] * sp, -bound, bound), np.clip(n[1] * sp, -bound, bound)
        return Pose2D(self.entity.x + ex + offset[0], self.entity.y + ey + offset[1],
                      float(wrapAngle(self.entity.yaw + n[2] * sy + offset[2])))

    # --------------------------------------------------------------- perception side
    def perceive(self, sensors: SensorSuiteOutput, estimatedPose: Pose2D, t: float, frame: int,
                 keepPolygons: bool = True) -> LocalPerceptionResult:
        res = self.perception.process(sensors, estimatedPose, t, frame, keepPolygons)
        self.history.append(res)
        return res

    def selfDetection(self, res: LocalPerceptionResult) -> Detection:
        """The sender's own body ("ego area" in CAD) with odometry velocity from its own
        successive pose estimates, so receivers can motion-compensate it."""
        p = res.estimatedPose
        vx = vy = 0.0
        if len(self.history) >= 2:
            prev = self.history[-2]
            dt = max(res.timestamp - prev.timestamp, 1e-3)
            vx, vy = (p.x - prev.estimatedPose.x) / dt, (p.y - prev.estimatedPose.y) / dt
        return Detection(self.agentId, "self", p.x, p.y, p.yaw, self.entity.length, self.entity.width, 1.0,
                         res.timestamp, float(vx), float(vy), -1, 0, ("self",))

    def makeMessage(self, res: LocalPerceptionResult, sendTime: float, clockOffset: float) -> V2VMessage:
        self._messageCounter += 1
        lid = self.lidar
        return V2VMessage(
            messageId=f"{self.agentId}-{res.frame:05d}", sender=self.agentId, frame=res.frame,
            timestamp=round(res.timestamp + clockOffset, 6), sendTime=sendTime,
            senderPose=res.estimatedPose.asTuple(), occupancy=res.occupancy,
            detections=list(res.detections) + [self.selfDetection(res)],
            uncertainty={"lidarRangeNoiseBase": lid.configuration.get("rangeNoiseBase") if lid else None,
                         "localizationSigma": self.localizationConfig.get("positionSigma", 0.0)},
            sensorAvailability={s: (s in self.enabled) for s in ("lidar", "radar", "camera")})
