"""Simple multi-object tracker (greedy nearest-neighbour + alpha-beta filter).

Used for (i) velocity estimates shared in V2V messages, (ii) motion compensation during
temporal synchronisation, and (iii) the motion-compensated CAD-HMM. It only consumes
detections, never ground truth.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tcad.perception.detections import Detection


@dataclass
class Track:
    trackId: int
    x: float
    y: float
    vx: float
    vy: float
    yaw: float
    length: float
    width: float
    lastT: float
    hits: int = 1
    misses: int = 0
    confidence: float = 0.0

    @property
    def speed(self) -> float:
        return float(np.hypot(self.vx, self.vy))

    def predicted(self, t: float) -> tuple[float, float]:
        dt = t - self.lastT
        return self.x + self.vx * dt, self.y + self.vy * dt


class Tracker:
    def __init__(self, gate: float = 3.0, alpha: float = 0.6, beta: float = 0.25, maxMisses: int = 3,
                 minHits: int = 2):
        self.gate, self.alpha, self.beta = gate, alpha, beta
        self.maxMisses, self.minHits = maxMisses, minHits
        self.tracks: list[Track] = []
        self._nextId = 0

    def update(self, detections: list[Detection], t: float) -> list[Detection]:
        """Associate detections, update tracks, and return detections annotated with
        ``trackId`` and velocity (vx, vy)."""
        preds = np.array([tr.predicted(t) for tr in self.tracks]) if self.tracks else np.zeros((0, 2))
        detectionXy = np.array([[d.x, d.y] for d in detections]) if detections else np.zeros((0, 2))
        assignedTr, assignedDetection = set(), {}
        if len(preds) and len(detectionXy):
            dist = np.hypot(preds[:, None, 0] - detectionXy[None, :, 0], preds[:, None, 1] - detectionXy[None, :, 1])
            for flat in np.argsort(dist, axis=None):
                i, j = np.unravel_index(flat, dist.shape)
                if dist[i, j] > self.gate:
                    break
                if i in assignedTr or j in assignedDetection:
                    continue
                assignedTr.add(i)
                assignedDetection[j] = i
        out = []
        for j, d in enumerate(detections):
            if j in assignedDetection:
                tr = self.tracks[assignedDetection[j]]
                dt = max(t - tr.lastT, 1e-3)
                px, py = tr.predicted(t)
                rx, ry = d.x - px, d.y - py
                tr.x, tr.y = px + self.alpha * rx, py + self.alpha * ry
                tr.vx += self.beta * rx / dt
                tr.vy += self.beta * ry / dt
                if tr.speed > 1.0:
                    tr.yaw = float(np.arctan2(tr.vy, tr.vx))
                else:
                    tr.yaw = d.yaw
                tr.lastT, tr.hits, tr.misses = t, tr.hits + 1, 0
                tr.confidence = d.confidence
            else:
                tr = Track(self._nextId, d.x, d.y, 0.0, 0.0, d.yaw, d.length, d.width, t, confidence=d.confidence)
                self._nextId += 1
                self.tracks.append(tr)
            vx, vy = (tr.vx, tr.vy) if tr.hits >= self.minHits else (0.0, 0.0)
            yaw = tr.yaw if tr.hits >= self.minHits and tr.speed > 1.0 else d.yaw
            out.append(Detection(d.source, d.sensor, d.x, d.y, yaw, d.length, d.width, d.confidence,
                                 d.timestamp, vx, vy, tr.trackId, d.numberOfPoints, d.sensors))
        matchedIds = {self.tracks[i].trackId for i in assignedTr}
        newIds = {o.trackId for o in out}
        for tr in self.tracks:
            if tr.trackId not in matchedIds and tr.trackId not in newIds:
                tr.misses += 1
        self.tracks = [tr for tr in self.tracks if tr.misses <= self.maxMisses]
        return out

    def confirmed(self) -> list[Track]:
        return [tr for tr in self.tracks if tr.hits >= self.minHits]
