"""Synthetic camera *detection* sensor.

No images are rendered and no learned vision model is used: this is a field-of-view
detection model with distance- and visibility-dependent detection probability,
configurable false-positive / false-negative rates and a raw confidence score.
"""
from __future__ import annotations

import numpy as np

from tcad.perception.coordinateFrames import wrapAngle
from tcad.sensors.base import CameraDetection, DetectionTruth, SceneGeometry
from tcad.sensors.visibility import visibleFraction


class CameraSensor:
    def __init__(self, configuration: dict):
        self.configuration = dict(configuration)
        self.maxRange = float(configuration.get("maxRange", 45.0))
        self.fov = np.deg2rad(float(configuration.get("fovDeg", 90.0)))
        self.fnRate = float(configuration.get("falseNegativeRate", 0.1))
        self.fpRate = float(configuration.get("falsePositiveRate", 0.05))
        self.bearingSigma = np.deg2rad(float(configuration.get("bearingSigmaDeg", 1.0)))
        self.depthRelSigma = float(configuration.get("depthRelativeSigma", 0.06))
        self.minVisible = float(configuration.get("minVisibleFraction", 0.3))

    def detect(self, agentId: str, timestamp: float, truePose: tuple, scene: SceneGeometry,
               rng: np.random.Generator):
        x, y, yaw = truePose
        origin = np.array([x, y])
        detections, truths = [], []
        for st in scene.entityStates:
            if st["entityId"] == agentId or st["kind"] == "building" or not st["active"]:
                continue
            dx, dy = st["x"] - x, st["y"] - y
            d = float(np.hypot(dx, dy))
            bearing = float(wrapAngle(np.arctan2(dy, dx) - yaw))
            u, numberOfB, numberOfD, numberOfC = rng.random(), rng.standard_normal(), rng.standard_normal(), rng.standard_normal()
            if d > self.maxRange or abs(bearing) > self.fov / 2:
                continue
            vis = visibleFraction(origin, agentId, st, scene, self.maxRange)
            if vis < self.minVisible:
                continue
            p = (1.0 - self.fnRate) * (1.0 - 0.5 * (d / self.maxRange) ** 2) * min(1.0, vis / 0.6)
            if u > p:
                continue
            conf = float(np.clip(0.35 + 0.6 * p + 0.08 * numberOfC, 0.05, 0.99))
            detections.append(CameraDetection(agentId, timestamp, float(wrapAngle(bearing + numberOfB * self.bearingSigma)),
                                        max(1.0, d * (1 + self.depthRelSigma * numberOfD)), conf))
            truths.append(DetectionTruth(st["entityId"], "camera"))
        if rng.random() < self.fpRate:
            detections.append(CameraDetection(agentId, timestamp, float(rng.uniform(-self.fov / 2, self.fov / 2)),
                                        float(rng.uniform(5, self.maxRange)), float(rng.uniform(0.2, 0.65))))
            truths.append(DetectionTruth(None, "camera"))
        return detections, truths
