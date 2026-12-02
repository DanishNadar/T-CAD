"""Simplified radar: range, bearing and radial velocity of visible entities.

Lower angular precision than the LiDAR model, independent noise stream, clutter false
positives. Synthetic; no RF propagation is modelled.
"""
from __future__ import annotations

import numpy as np

from tcad.perception.coordinateFrames import wrapAngle
from tcad.sensors.base import DetectionTruth, RadarDetection, SceneGeometry
from tcad.sensors.visibility import visibleFraction


class RadarSensor:
    def __init__(self, configuration: dict):
        self.configuration = dict(configuration)
        self.maxRange = float(configuration.get("maxRange", 60.0))
        self.fov = np.deg2rad(float(configuration.get("fovDeg", 150.0)))
        self.pDetect = float(configuration.get("detectionProbability", 0.9))
        self.rangeSigma = float(configuration.get("rangeSigma", 0.4))
        self.bearingSigma = np.deg2rad(float(configuration.get("bearingSigmaDeg", 2.5)))
        self.velSigma = float(configuration.get("velocitySigma", 0.3))
        self.clutterRate = float(configuration.get("clutterRate", 0.2))
        self.minVisible = float(configuration.get("minVisibleFraction", 0.2))

    def detect(self, agentId: str, timestamp: float, truePose: tuple, egoVelocity: np.ndarray,
               scene: SceneGeometry, rng: np.random.Generator):
        x, y, yaw = truePose
        origin = np.array([x, y])
        detections, truths = [], []
        for st in scene.entityStates:
            if st["entityId"] == agentId or st["kind"] == "building" or not st["active"]:
                continue
            dx, dy = st["x"] - x, st["y"] - y
            rngTrue = float(np.hypot(dx, dy))
            bearing = float(wrapAngle(np.arctan2(dy, dx) - yaw))
            uDetection, numberOfR, numberOfB, numberOfV, numberOfC = rng.random(), rng.standard_normal(), rng.standard_normal(), \
                rng.standard_normal(), rng.standard_normal()
            if rngTrue > self.maxRange or abs(bearing) > self.fov / 2:
                continue
            vis = visibleFraction(origin, agentId, st, scene, self.maxRange)
            if vis < self.minVisible:
                continue
            p = self.pDetect * (1.0 - 0.3 * rngTrue / self.maxRange)
            if uDetection > p:
                continue
            los = np.array([dx, dy]) / max(rngTrue, 1e-6)
            vRel = np.array([st["vx"], st["vy"]]) - egoVelocity
            radial = float(np.dot(vRel, los))
            conf = float(np.clip(0.55 + 0.4 * vis - 0.2 * rngTrue / self.maxRange + 0.05 * numberOfC, 0.05, 0.99))
            detections.append(RadarDetection(agentId, timestamp, rngTrue + numberOfR * self.rangeSigma,
                                       float(wrapAngle(bearing + numberOfB * self.bearingSigma)),
                                       radial + numberOfV * self.velSigma, conf))
            truths.append(DetectionTruth(st["entityId"], "radar"))
        numberOfClutter = rng.poisson(self.clutterRate)
        for _ in range(numberOfClutter):
            r = rng.uniform(3.0, self.maxRange)
            b = rng.uniform(-self.fov / 2, self.fov / 2)
            detections.append(RadarDetection(agentId, timestamp, r, b, rng.normal(0, 1.0), float(rng.uniform(0.1, 0.5))))
            truths.append(DetectionTruth(None, "radar"))
        return detections, truths
