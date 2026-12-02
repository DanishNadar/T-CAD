"""Fixed-timestep simulation engine (shared by interactive and headless modes).

Per frame k (simulation time t_k = k * dt, independent of wall-clock time):
  1. advance entity motion from t_{k-1} to t_k;
  2. each CAV senses the world (environment side) and runs its *own* local perception;
  3. each CAV builds a V2V report; bounded synthetic faults may alter its content;
  4. the discrete-event network schedules deliveries; all deliveries due by t_k arrive;
  5. ground truth and labels are written to a separate ``FrameTruth`` record.

Determinism: all randomness comes from named streams seeded by the scenario seed; agents
and receivers are processed in sorted order; rendering never touches this loop.
"""
from __future__ import annotations

import numpy as np

from tcad.network.communication import V2VNetwork
from tcad.network.latency import clockOffsets
from tcad.perception.occupancy import GridSpec
from tcad.sensors.visibility import visibleFraction
from tcad.simulation.entities import Entity, EntityKind, SpeedEvent
from tcad.simulation.faultInjection import benignTypes, FaultInjector
from tcad.simulation.motion import advanceEntities
from tcad.simulation.observations import FaultLabel, FrameRecord, FrameTruth, Trace, VehicleFrame
from tcad.simulation.roads import RoadMap
from tcad.simulation.scenarios import ScenarioSpec
from tcad.simulation.vehicle import VehicleAgent
from tcad.simulation.world import GroundTruth, World
from tcad.utils.config import deepMerge
from tcad.utils.randomState import RandomStreams


def makeRoadMap(configuration: dict) -> RoadMap:
    w = configuration.get("simulation", {}).get("world", {})
    return RoadMap(halfSize=float(w.get("halfSize", 70.0)), laneWidth=float(w.get("laneWidth", 3.5)),
                   lanesPerDirection=int(w.get("lanesPerDirection", 2)),
                   shoulderWidth=float(w.get("shoulderWidth", 2.5)),
                   buildingMargin=float(w.get("buildingMargin", 3.0)))


def makeGrid(configuration: dict, roadMap: RoadMap | None = None) -> GridSpec:
    roadMap = roadMap or makeRoadMap(configuration)
    res = float(configuration.get("simulation", {}).get("grid", {}).get("resolution", 0.5))
    return GridSpec.fromRoi(roadMap.bounds, res, roadMap.roiPolygon)


def buildEntities(spec: ScenarioSpec, roadMap: RoadMap, configuration: dict) -> list[Entity]:
    vcfg = configuration.get("simulation", {}).get("vehicle", {})
    length, width = float(vcfg.get("length", 4.6)), float(vcfg.get("width", 1.9))
    out = []
    for v in spec.vehicles:
        path = roadMap.makePath(v.direction, v.lane, v.maneuver, start=v.start)
        kind = EntityKind.cav if v.kind == "cav" else EntityKind.traffic
        sched = [SpeedEvent(float(a), float(b)) for a, b in v.schedule]
        out.append(Entity(v.entityId, kind, length, width, speed=v.speed, targetSpeed=v.speed,
                          path=path, s=0.0, schedule=sched))
    for s in spec.statics:
        out.append(Entity(s.entityId, EntityKind(s.kind), s.length, s.width, s.x, s.y, s.yaw))
    return out


class SimulationEngine:
    def __init__(self, spec: ScenarioSpec, configuration: dict, runId: str | None = None, keepPolygons: bool = True,
                 recordVisibility: bool = True):
        self.spec = spec
        self.configuration = deepMerge(configuration, spec.configOverrides)
        sim = self.configuration["simulation"]
        self.dt = float(sim.get("dt", 0.1))
        self.numberOfFrames = int(round(spec.duration / self.dt))
        self.streams = RandomStreams(spec.seed)
        self.roadMap = makeRoadMap(self.configuration)
        self.grid = makeGrid(self.configuration, self.roadMap)
        self.world = World(self.roadMap, buildEntities(spec, self.roadMap, self.configuration))
        self.groundTruth = GroundTruth(self.grid)
        self.keepPolygons = keepPolygons
        self.recordVisibility = recordVisibility
        scfg = self.configuration.get("sensors", {})
        pcfg = self.configuration.get("perception", {})
        self.agents: dict[str, VehicleAgent] = {}
        for vs in sorted(spec.vehicles, key=lambda v: v.entityId):
            if vs.kind != "cav":
                continue
            enabled = list(vs.sensors) if vs.sensors else list(scfg.get("enabled", ["lidar"]))
            if scfg.get("forceEnabled"):
                enabled = list(scfg["forceEnabled"])
            self.agents[vs.entityId] = VehicleAgent(
                self.world.entities[vs.entityId], self.grid, scfg, pcfg, enabled,
                self.streams.get(f"sensor/{vs.entityId}"), self.streams.get(f"localization/{vs.entityId}"))
        ncfg = self.configuration.get("network", {})
        self.network = V2VNetwork(ncfg, self.streams.get("network"))
        self.updatePeriod = max(int(ncfg.get("updatePeriodFrames", 1)), 1)
        self.clock = clockOffsets(list(self.agents), float(ncfg.get("clockSyncSigma", 0.0)), self.streams.get("clock"))
        self.injector = FaultInjector(spec.faults, self.grid, self.streams, self.roadMap)
        self.frame = 0
        self.time = 0.0
        self.runId = runId or f"{spec.scenarioId}"
        self.trace = Trace(self.runId, spec.toDict(), spec.seed, self.configuration,
                           {"resolution": self.grid.resolution, "bounds": self.roadMap.bounds,
                            "numberOfCells": self.grid.numberOfCells})

    @property
    def finished(self) -> bool:
        return self.frame >= self.numberOfFrames

    def step(self) -> tuple[FrameRecord, FrameTruth]:
        t = round(self.frame * self.dt, 6)
        frame = self.frame
        if frame > 0:
            advanceEntities(self.world.sortedEntities(), t - self.dt, self.dt, self.configuration["simulation"].get("motion", {}))
        scene = self.world.sceneGeometry()
        active = [a for a in sorted(self.agents) if self.agents[a].entity.active]
        positions = {a: np.array([self.agents[a].entity.x, self.agents[a].entity.y]) for a in active}
        vehicles, labels, sensorTruth, newMessages = {}, {}, {}, {}
        distanceBlobs = []
        for aid in active:
            agent = self.agents[aid]
            truePose = (agent.entity.x, agent.entity.y, agent.entity.yaw)
            cond = self.injector.sensorConditions(aid, t, frame, truePose)
            distanceBlobs += [b for b in cond["ghosts"] if b.label.startswith("dist")]
            sens, struth = agent.sense(t, frame, scene, cond)
            est = agent.computeEstimatedPose(cond["localizationOffset"])
            res = agent.perceive(sens, est, t, frame, self.keepPolygons)
            sensorTruth[aid] = struth
            messageId, info = None, {"fabrication": False, "types": [], "faultIds": [], "cells": None, "target": None}
            if frame % self.updatePeriod == 0:
                message = agent.makeMessage(res, t, self.clock[aid])
                hits = struth.lidar.hitEntity if struth.lidar is not None else []
                message, info = self.injector.applyMessage(message, t, truePose, hits, scene.entityStates)
                newMessages[message.messageId] = message
                messageId = message.messageId
            benign = [f for f in self.injector.activeFor(aid, t) if f.faultType in benignTypes and f.agentId == aid]
            types = [f.faultType for f in benign] + info["types"]
            fids = [f.faultId for f in benign] + info["faultIds"]
            if struth.lidar is not None and any(f.faultType == "correlatedDisturbance" for f in self.injector.activeFor(None, t)) \
                    and struth.lidar.ghostRays.any() and not benign:
                types.append("correlatedDisturbance")
                fids += [f.faultId for f in self.injector.activeFor(None, t) if f.faultType == "correlatedDisturbance"]
            labels[aid] = FaultLabel(aid, types, bool(info["fabrication"]),
                                     any(tp in benignTypes for tp in types), fids, info["cells"], info["target"])
            vehicles[aid] = VehicleFrame(aid, t, frame, sens, res, messageId)
        for mid in sorted(newMessages):
            self.network.send(newMessages[mid], positions)
        delivered = self.network.deliverUntil(t)
        for rcv, messages in delivered.items():
            if rcv in self.agents:
                self.agents[rcv].received.extend(messages)
        record = FrameRecord(frame, t, vehicles, {r: [m.messageId for m in ms] for r, ms in sorted(delivered.items())},
                             newMessages)
        states = [e.stateDict() for e in self.world.sortedEntities(activeOnly=False)]
        visibility = {}
        if self.recordVisibility:
            rngMax = float(self.configuration.get("sensors", {}).get("lidar", {}).get("maxRange", 50.0))
            for aid in active:
                o = positions[aid]
                visibility[aid] = {s["entityId"]: visibleFraction(o, aid, s, scene, rngMax)
                                   for s in scene.entityStates if s["kind"] != "building" and s["entityId"] != aid}
        truth = FrameTruth(frame, t, states, self.groundTruth.occupancy(self.world),
                           {a: (self.agents[a].entity.x, self.agents[a].entity.y, self.agents[a].entity.yaw) for a in active},
                           visibility, labels, sensorTruth, [(b.x, b.y, b.radius) for b in distanceBlobs])
        self.frame += 1
        self.time = t
        return record, truth

    def run(self, numberOfFrames: int | None = None, keep: bool = True) -> Trace:
        n = self.numberOfFrames if numberOfFrames is None else numberOfFrames
        for _ in range(n):
            if self.finished:
                break
            rec, tr = self.step()
            if keep:
                self.trace.frames.append(rec)
                self.trace.truths.append(tr)
                self.trace.messages.update(rec.newMessages)
        self.trace.networkLog = [e.asDict() for e in self.network.log]
        self.trace.metadata.update({"numberOfFrames": len(self.trace.frames), "dt": self.dt,
                                    "resolvedFaults": self.injector.resolved,
                                    "clockOffsets": self.clock, "agents": sorted(self.agents),
                                    "sensorConfigs": {a: ag.sensorConfigSummary() for a, ag in self.agents.items()}})
        return self.trace
