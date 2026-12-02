"""Sensor noise models (all parameters configurable, all randomness from explicit generators)."""
from __future__ import annotations

import numpy as np

from tcad.perception.geometry import raySegmentIntersections
from tcad.sensors.base import GhostBlob


def rangeSigma(d: np.ndarray, configuration: dict) -> np.ndarray:
    """Range noise standard deviation (m) growing linearly with distance."""
    scale = float(configuration.get("noiseScale", 1.0))
    return scale * (float(configuration.get("rangeNoiseBase", 0.03)) + float(configuration.get("rangeNoisePerM", 0.002)) * d)


def missProbability(d: np.ndarray, maxRange: float, configuration: dict) -> np.ndarray:
    """Probability that a real surface produces no return (grows quadratically with range)."""
    scale = float(configuration.get("noiseScale", 1.0))
    p = float(configuration.get("missProbabilityBase", 0.02)) + float(configuration.get("missProbabilityFar", 0.10)) * (d / maxRange) ** 2
    return np.clip(scale * p, 0.0, 0.95)


def falseReturnProbability(configuration: dict) -> float:
    return float(np.clip(float(configuration.get("noiseScale", 1.0)) * float(configuration.get("falseReturnProbability", 0.002)), 0, 0.5))


def blobSegments(blob: GhostBlob, numberOfSides: int = 8) -> np.ndarray:
    a = np.linspace(0, 2 * np.pi, numberOfSides, endpoint=False)
    points = np.stack([blob.x + blob.radius * np.cos(a), blob.y + blob.radius * np.sin(a)], axis=1)
    return np.stack([points, np.roll(points, -1, axis=0)], axis=1)


def ghostRanges(origin: np.ndarray, worldAngles: np.ndarray, blobs: list[GhostBlob], maxRange: float,
                 rng: np.random.Generator) -> np.ndarray:
    """Range of accepted ghost returns per ray (inf where none)."""
    out = np.full(worldAngles.shape, np.inf)
    for blob in blobs:
        r, index = raySegmentIntersections(origin, worldAngles, blobSegments(blob), maxRange)
        hit = index >= 0
        if blob.acceptProbability < 1.0:
            hit &= rng.random(worldAngles.shape) < blob.acceptProbability
        out = np.where(hit & (r < out), r, out)
    return out
