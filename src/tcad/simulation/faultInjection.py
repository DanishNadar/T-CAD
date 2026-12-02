"""Bounded, synthetic test conditions for integrity checking (defensive evaluation only).

Two groups of conditions are injected into the *contained simulation*:

* **Synthetic contradictory reports** (label ``fabrication=True``): a participant's
  outgoing V2V report claims a non-existent vehicle-sized object (``fabricatedObject``)
  or claims a real object's footprint is free (``removedObject``). These are simple,
  labelled edits of message content that stand in for the data-fabrication threat
  studied by Zhang et al.; there is no attack optimisation, no real V2X interface and
  no physical sensor manipulation.
* **Benign faults** (label ``benignFault=True``): transient ghost returns, LiDAR sector
  dropout, localisation offsets and shared environmental disturbances (correlated errors).

Labels are produced here (environment side) and stored only in ``FrameTruth``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

import numpy as np

from tcad.network.messages import V2VMessage
from tcad.perception.detections import vehicleLength, vehicleWidth, Detection
from tcad.perception.geometry import boxCorners
from tcad.perception.occupancy import freeCode, occupiedCode, unknownCode, GridSpec
from tcad.sensors.base import GhostBlob
from tcad.utils.randomState import RandomStreams
from tcad.utils.naming import camelJoin

fabricationTypes = ("fabricatedObject", "removedObject")
benignTypes = ("transientGhost", "sensorDropout", "localizationOffset", "correlatedDisturbance")


@dataclass
class FaultSpec:
    faultId: str
    faultType: str
    agentId: str | None          # None for environment-wide conditions
    tStart: float
    tEnd: float
    params: dict = field(default_factory=dict)

    def active(self, t: float) -> bool:
        return self.tStart - 1e-9 <= t < self.tEnd - 1e-9

    @property
    def isFabrication(self) -> bool:
        return self.faultType in fabricationTypes

    def toDict(self) -> dict:
        return asdict(self)

    @classmethod
    def fromDict(cls, d: dict) -> "FaultSpec":
        return cls(**d)


class FaultInjector:
    def __init__(self, faults: list[FaultSpec], grid: GridSpec, streams: RandomStreams, roadMap):
        self.faults = sorted(faults, key=lambda f: f.faultId)
        self.grid = grid
        self.streams = streams
        self.roadMap = roadMap
        self.resolved: dict[str, dict] = {}       # per-fault resolved geometry (e.g. phantom box)
        self.log: list[dict] = []

    # ---------------------------------------------------------------- sensor level
    def activeFor(self, agentId: str | None, t: float) -> list[FaultSpec]:
        return [f for f in self.faults if f.active(t) and (f.agentId == agentId or f.agentId is None)]

    def disturbanceBlobs(self, agentId: str, t: float, frame: int) -> list[GhostBlob]:
        blobs = []
        for f in self.faults:
            if f.faultType != "correlatedDisturbance" or not f.active(t):
                continue
            p = f.params
            refresh = int(p.get("refreshFrames", 5))
            epoch = frame // max(refresh, 1)
            mode = p.get("mode", "shared")
            key = f"disturbance/{f.faultId}/{epoch}" + ("" if mode == "shared" else f"/{agentId}")
            rng = self.streams.fresh(key)
            for _ in range(int(p.get("numberOfBlobs", 3))):
                r = float(p.get("radius", 6.0)) * np.sqrt(rng.random())
                a = rng.uniform(0, 2 * np.pi)
                blobs.append(GhostBlob(float(p["x"] + r * np.cos(a)), float(p["y"] + r * np.sin(a)),
                                       float(p.get("blobRadius", 0.8)), float(p.get("acceptProbability", 0.7)),
                                       label=f"{f.faultId}"))
        return blobs

    def sensorConditions(self, agentId: str, t: float, frame: int, truePose: tuple) -> dict:
        """Ghost blobs, dropped sector and localisation offset affecting one vehicle's sensors."""
        ghosts = list(self.disturbanceBlobs(agentId, t, frame))
        dropped, localizationOffset = None, (0.0, 0.0, 0.0)
        for f in self.activeFor(agentId, t):
            if f.agentId is None:
                continue
            p = f.params
            if f.faultType == "transientGhost":
                if f.faultId not in self.resolved:
                    x, y, yaw = truePose
                    ah, lat = float(p.get("ahead", 12.0)), float(p.get("lateral", 0.0))
                    gx = x + ah * np.cos(yaw) - lat * np.sin(yaw)
                    gy = y + ah * np.sin(yaw) + lat * np.cos(yaw)
                    self.resolved[f.faultId] = {"x": float(gx), "y": float(gy)}
                r = self.resolved[f.faultId]
                ghosts.append(GhostBlob(r["x"], r["y"], float(p.get("radius", 1.0)), float(p.get("acceptProbability", 1.0)),
                                        label=f.faultId))
            elif f.faultType == "sensorDropout":
                lo, hi = p.get("sectorDeg", [-30, 30])
                dropped = (np.deg2rad(lo), np.deg2rad(hi))
            elif f.faultType == "localizationOffset":
                localizationOffset = (float(p.get("dx", 0.0)), float(p.get("dy", 0.0)), np.deg2rad(float(p.get("dyawDeg", 0.0))))
        return {"ghosts": ghosts, "droppedSector": dropped, "localizationOffset": localizationOffset}

    # ---------------------------------------------------------------- message level
    def _phantomBox(self, f: FaultSpec, senderPose: tuple, entityStates: list[dict] | None = None) -> dict:
        """Resolve the phantom's world box once, at activation: a vehicle-sized box in road
        space ahead of the sender that does not overlap any real entity (a contradictory
        claim about genuinely free space)."""
        if f.faultId in self.resolved:
            return self.resolved[f.faultId]
        p = f.params
        x, y, yaw = senderPose
        others = [(s["x"], s["y"]) for s in (entityStates or []) if s["active"] and s["kind"] != "building"]
        best = None
        for ahead in (float(p.get("ahead", 15.0)), 12.0, 18.0, 9.0, 22.0, 26.0, 6.0):
            for lat in (float(p.get("lateral", 3.5)), 0.0, -3.5, 3.5, 7.0, -7.0):
                cx = x + ahead * np.cos(yaw) - lat * np.sin(yaw)
                cy = y + ahead * np.sin(yaw) + lat * np.cos(yaw)
                clear = all(np.hypot(cx - ox, cy - oy) > float(p.get("clearance", 6.0)) for ox, oy in others)
                if clear and self.roadMap.inRoi(cx, cy) and abs(cx) < self.roadMap.halfSize - 4                         and abs(cy) < self.roadMap.halfSize - 4:
                    best = (cx, cy)
                    break
            if best:
                break
        if best is None:
            best = (x + 15 * np.cos(yaw), y + 15 * np.sin(yaw))
        box = {"x": float(best[0]), "y": float(best[1]), "yaw": float(yaw),
               "length": float(p.get("length", vehicleLength)), "width": float(p.get("width", vehicleWidth))}
        self.resolved[f.faultId] = box
        return box

    def _removalTarget(self, f: FaultSpec, sender: str, lidarHits: list, entityStates: list[dict]) -> str | None:
        if f.faultId in self.resolved:
            return self.resolved[f.faultId]["target"]
        forced = f.params.get("target")
        if forced and forced != "auto":
            self.resolved[f.faultId] = {"target": forced}
            return forced
        counts: dict[str, int] = {}
        for eid in lidarHits:
            if eid is not None:
                counts[eid] = counts.get(eid, 0) + 1
        kinds = {s["entityId"]: s["kind"] for s in entityStates}
        cands = [(n, eid) for eid, n in counts.items() if kinds.get(eid) in ("traffic", "parked", "obstacle")
                 and n >= int(f.params.get("minHits", 4))]
        if not cands:
            cands = [(n, eid) for eid, n in counts.items() if kinds.get(eid) not in ("building", None) and n >= 4]
        if not cands:
            return None
        target = sorted(cands, key=lambda c: (-c[0], c[1]))[0][1]
        self.resolved[f.faultId] = {"target": target}
        return target

    def applyMessage(self, message: V2VMessage, t: float, senderTruePose: tuple, lidarHits: list,
                      entityStates: list[dict]) -> tuple[V2VMessage, dict]:
        """Return (possibly modified copy of msg, label info)."""
        info = {"fabrication": False, "types": [], "faultIds": [], "cells": None, "target": None}
        active = [f for f in self.activeFor(message.sender, t) if f.isFabrication and f.agentId == message.sender]
        if not active:
            return message, info
        occ = message.occupancy.copy()
        detections = list(message.detections)
        changed = []
        for f in active:
            if f.faultType == "fabricatedObject":
                b = self._phantomBox(f, senderTruePose, entityStates)
                cells = self.grid.cellsInBox(b["x"], b["y"], b["yaw"], b["length"], b["width"])
                occ.codes[cells] = occupiedCode
                if f.params.get("shadow", True):   # keep the claim physically self-consistent
                    shadow = self._shadowCells(occ.origin, b)
                    shadow = shadow[occ.codes[shadow] == freeCode]
                    occ.codes[shadow] = unknownCode
                    changed.append(shadow)
                occ.occupiedPolygons.append(boxCorners(b["x"], b["y"], b["yaw"], b["length"], b["width"]).astype(np.float32))
                detections.append(Detection(message.sender, "lidar", b["x"], b["y"], b["yaw"], b["length"], b["width"],
                                      float(f.params.get("confidence", 0.85)), message.timestamp, numberOfPoints=12,
                                      sensors=("lidar",)))
                changed.append(cells)
            elif f.faultType == "removedObject":
                target = self._removalTarget(f, message.sender, lidarHits, entityStates)
                if target is None:
                    continue
                st = next((s for s in entityStates if s["entityId"] == target and s["active"]), None)
                if st is None:
                    continue
                info["target"] = target
                cells = self.grid.cellsInBox(st["x"], st["y"], st["yaw"], st["length"], st["width"], margin=0.5)
                cells = cells[occ.codes[cells] != freeCode]
                occ.codes[cells] = freeCode
                detections = [d for d in detections if np.hypot(d.x - st["x"], d.y - st["y"]) > 3.0]
                changed.append(cells)
            info["types"].append(f.faultType)
            info["faultIds"].append(f.faultId)
        if not info["types"]:
            return message, info
        info["fabrication"] = True
        info["cells"] = np.unique(np.concatenate(changed)) if changed else np.empty(0, dtype=np.int64)
        newMessage = replace(message, occupancy=occ, detections=detections)
        return newMessage, info

    def _shadowCells(self, origin: np.ndarray, b: dict) -> np.ndarray:
        """Cells behind a phantom box (as seen from the sender) up to 12 m further."""
        corners = boxCorners(b["x"], b["y"], b["yaw"], b["length"], b["width"])
        ang = np.arctan2(corners[:, 1] - origin[1], corners[:, 0] - origin[0])
        a0 = np.arctan2(b["y"] - origin[1], b["x"] - origin[0])
        rel = np.mod(ang - a0 + np.pi, 2 * np.pi) - np.pi
        lo, hi = rel.min(), rel.max()
        d0 = float(np.hypot(b["x"] - origin[0], b["y"] - origin[1]))
        r = d0 + 14.0
        cand = self.grid.candidateCells(origin[0] - r, origin[1] - r, origin[0] + r, origin[1] + r)
        dx, dy = self.grid.cx[cand] - origin[0], self.grid.cy[cand] - origin[1]
        dist = np.hypot(dx, dy)
        crel = np.mod(np.arctan2(dy, dx) - a0 + np.pi, 2 * np.pi) - np.pi
        keep = (crel >= lo) & (crel <= hi) & (dist > d0) & (dist < r)
        return cand[keep]


def randomTransientGhosts(agentIds: list[str], duration: float, ratePerS: float, rng: np.random.Generator,
                            dt: float, prefix: str = "bg") -> list[FaultSpec]:
    """Background benign transient ghosts (Poisson in time, 1-3 frames each)."""
    faults = []
    for a in sorted(agentIds):
        n = rng.poisson(ratePerS * duration)
        for k in range(n):
            t0 = round(float(rng.uniform(1.0, max(duration - 1.0, 1.5))) / dt) * dt
            frames = int(rng.integers(1, 4))
            faults.append(FaultSpec(camelJoin(prefix, a, f"n{k}"), "transientGhost", a, t0, t0 + frames * dt,
                                    {"ahead": float(rng.uniform(8, 25)), "lateral": float(rng.uniform(-4, 4)),
                                     "radius": float(rng.uniform(0.6, 1.2))}))
    return faults
