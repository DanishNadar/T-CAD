"""2D ray-casting LiDAR (educational model).

This is NOT a 3D automotive LiDAR simulation: one horizontal scan plane, one return
per ray, no intensity, no beam divergence, no multi-echo. "Ground extent" stands in
for the ground returns a 3D LiDAR uses to delimit free space (CAD Section 5): a ray
sees ground up to the first real surface (or max range).

Noise processes (all from the vehicle's own random stream):
  * range noise, sigma = base + k * d;
  * missed returns, pMiss(d) = base + far * (d / R)^2 (the surface produces no point,
    but ground is still only visible up to it - a miss lowers Occupied evidence and does
    not invent Free space);
  * false returns from ordinary noise: spurious point uniformly before the true hit;
  * ghost blobs (benign artefacts / shared disturbances) supplied by fault injection.
"""
from __future__ import annotations

import numpy as np

from tcad.perception.geometry import raySegmentIntersections
from tcad.sensors.base import GhostBlob, LidarScan, LidarTruth, SceneGeometry
from tcad.sensors.noise import falseReturnProbability, ghostRanges, missProbability, rangeSigma


class LidarSensor:
    def __init__(self, configuration: dict):
        self.configuration = dict(configuration)
        self.numberOfRays = int(configuration.get("numberOfRays", 360))
        self.maxRange = float(configuration.get("maxRange", 50.0))
        self.localAngles = np.linspace(-np.pi, np.pi, self.numberOfRays, endpoint=False)

    def scan(self, agentId: str, timestamp: float, frame: int, truePose: tuple[float, float, float],
             scene: SceneGeometry, rng: np.random.Generator, ghosts: list[GhostBlob] | None = None,
             droppedSector: tuple[float, float] | None = None) -> tuple[LidarScan, LidarTruth]:
        x, y, yaw = truePose
        origin = np.array([x, y])
        worldAngles = yaw + self.localAngles
        segs, owners = scene.excluding(agentId)
        trueR, segIndex = raySegmentIntersections(origin, worldAngles, segs, self.maxRange)
        hit = segIndex >= 0
        hitEntity = [scene.entityIds[owners[i]] if i >= 0 else None for i in segIndex]
        n = self.numberOfRays
        # draw all random numbers in a fixed order (determinism)
        uMiss = rng.random(n)
        noise = rng.standard_normal(n)
        uFalse = rng.random(n)
        uFalsePos = rng.random(n)
        groundNoise = rng.standard_normal(n)
        d = np.where(hit, trueR, self.maxRange)
        missed = hit & (uMiss < missProbability(d, self.maxRange, self.configuration))
        ranges = np.where(hit & ~missed, trueR + noise * rangeSigma(d, self.configuration), np.inf)
        ranges = np.where(np.isfinite(ranges), np.clip(ranges, 0.3, self.maxRange), np.inf)
        gSigma = float(self.configuration.get("groundExtentNoise", 0.2)) * float(self.configuration.get("noiseScale", 1.0))
        ground = np.clip(d + groundNoise * gSigma, 0.0, self.maxRange)
        false = uFalse < falseReturnProbability(self.configuration)
        falseR = 1.0 + uFalsePos * (np.minimum(d, self.maxRange) - 1.0)
        false &= falseR > 1.0
        ranges = np.where(false & (falseR < ranges), falseR, ranges)
        ghostMask = np.zeros(n, dtype=bool)
        if ghosts:
            g = ghostRanges(origin, worldAngles, ghosts, self.maxRange, rng)
            ghostMask = np.isfinite(g) & (g < np.minimum(ranges, d))
            ranges = np.where(ghostMask, g, ranges)
        if droppedSector is not None:   # benign hardware dropout: sector yields nothing at all
            lo, hi = droppedSector
            inSector = (self.localAngles >= lo) & (self.localAngles <= hi)
            ranges = np.where(inSector, np.inf, ranges)
            ground = np.where(inSector, 0.0, ground)
        scan = LidarScan(agentId, timestamp, frame, self.localAngles, ranges.astype(np.float32),
                         ground.astype(np.float32), self.maxRange, droppedSector)
        truth = LidarTruth(trueR.astype(np.float32), hitEntity, ghostMask, false & ~ghostMask, missed)
        return scan, truth
