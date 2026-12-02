"""Simulation sessions for the interactive interface (live or replayed).

Both modes feed recorded/generated ``FrameRecord`` objects through the same
``TCADPipeline`` used in experiments. Rendering never influences the simulation:
the session advances in whole simulation frames; the UI decides how many frames per
wall-clock second to request. Seeking backwards re-runs the deterministic pipeline
from frame 0 (identical results by construction - see tests/regression).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from tcad.experiments.runner import RunEvaluator, probeCellsFor
from tcad.logging.experimentStore import loadTrace
from tcad.models.observationModel import loadObservationModel
from tcad.models.tcad import DecisionLayer, TCADPipeline
from tcad.simulation.engine import SimulationEngine, makeGrid, makeRoadMap
from tcad.simulation.scenarios import ScenarioSpec, buildScenario, resolveFamily
from tcad.utils.config import projectRoot, loadConfig
from tcad.utils.naming import camelJoin


def loadDecision(configuration: dict) -> DecisionLayer:
    d = projectRoot / "results" / "ablations" / "decision" / "main"
    return DecisionLayer.load(d) if (d / "thresholds.json").exists() else DecisionLayer.default(configuration)


@dataclass
class FrameState:
    rec: object
    truth: object
    out: object                       # FrameOutput with grids (only kept for recent frames)


@dataclass
class EntityHistory:
    rows: list = field(default_factory=list)


class Session:
    """Common logic; subclasses provide ``_produce(k)`` returning (record, truth) for frame k."""

    keepRecent = 40

    def __init__(self, configuration: dict, grid, roadMap, runId: str, scenario: dict):
        self.configuration = configuration
        self.grid = grid
        self.roadMap = roadMap
        self.runId = runId
        self.scenario = scenario
        self.om = loadObservationModel(configuration, projectRoot)
        self.decision = loadDecision(configuration)
        self.frames: list[FrameState] = []
        self.rows: list[dict] = []
        self.entityHist: list[dict] = []
        self.index = -1
        self._resetPipeline()

    # -------------------------------------------------------------- pipeline
    def _probeCells(self):
        return np.empty(0, np.int64)

    def _resetPipeline(self):
        self.pipe = TCADPipeline(self.grid, self.configuration, self.om, self.decision, dt=float(self.configuration["simulation"]["dt"]),
                                 keepGrids=True, probeCells=self._probeCells())
        meta = {"runId": self.runId, "scenarioId": self.scenario.get("scenarioId", ""),
                "family": self.scenario.get("family", ""), "seed": self.scenario.get("seed", 0), "split": "interactive"}
        self.evaluator = RunEvaluator(None, self.grid, meta)
        self.rows = self.evaluator.rows
        self.entityHist = []

    @property
    def numberOfFrames(self) -> int:
        raise NotImplementedError

    def _produce(self, k: int):
        raise NotImplementedError

    def current(self) -> FrameState | None:
        return self.frames[self.index] if 0 <= self.index < len(self.frames) else None

    def step(self) -> bool:
        k = self.index + 1
        if k >= self.numberOfFrames:
            return False
        if k < len(self.frames) and self.frames[k].out is not None:
            self.index = k
            return True
        rec, truth = self._produce(k)
        out = self.pipe.step(rec)
        self.evaluator.update(out, rec, truth)
        self._entityStats(rec, truth, out)
        fs = FrameState(rec, truth, out)
        if k < len(self.frames):
            self.frames[k] = fs
        else:
            self.frames.append(fs)
        old = k - self.keepRecent
        if old >= 0:
            self.frames[old].out = None    # drop heavy grids of old frames (rows/history are kept)
        self.index = k
        return True

    def seek(self, target: int, progress=None) -> None:
        target = int(np.clip(target, 0, self.numberOfFrames - 1))
        if target <= self.index and self.frames[target].out is not None:
            self.index = target
            return
        if target < self.index:
            self.index = -1
            self.frames = self.frames[:0] if not self._canRegenerate() else self.frames
            self._resetPipeline()
            self._beforeRerun()
        while self.index < target:
            if not self._rerunStep():
                break
            if progress and self.index % 10 == 0:
                progress(self.index, target)

    def _canRegenerate(self) -> bool:
        return True

    def _beforeRerun(self):
        pass

    def _rerunStep(self) -> bool:
        k = self.index + 1
        if k >= self.numberOfFrames:
            return False
        rec, truth = self._produce(k)
        out = self.pipe.step(rec)
        self.evaluator.update(out, rec, truth)
        self._entityStats(rec, truth, out)
        fs = FrameState(rec, truth, out)
        if k < len(self.frames):
            self.frames[k] = fs
        else:
            self.frames.append(fs)
        if k - self.keepRecent >= 0:
            self.frames[k - self.keepRecent].out = None
        self.index = k
        return True

    def _entityStats(self, rec, truth, out) -> None:
        """Lightweight per-entity history for the entity inspector (evaluation-side)."""
        g = self.grid
        for s in truth.entityStates:
            if s["kind"] == "building" or not s["active"]:
                continue
            cells = g.cellsInBox(s["x"], s["y"], s["yaw"], s["length"], s["width"], 1.0)
            core = g.cellsInBox(s["x"], s["y"], s["yaw"], s["length"], s["width"])
            row = {"frame": rec.frame, "time": rec.time, "entityId": s["entityId"], "x": s["x"], "y": s["y"],
                   "speed": s["speed"]}
            for a, vf in rec.vehicles.items():
                if a == s["entityId"]:
                    continue
                best, bd = None, 2.5
                for d in vf.perception.detections:
                    dd = np.hypot(d.x - s["x"], d.y - s["y"])
                    if dd < bd:
                        best, bd = d, dd
                row[camelJoin("detection", a)] = best.confidence if best is not None else np.nan
                row[camelJoin("error", a)] = bd if best is not None else np.nan
                row[camelJoin("visibility", a)] = truth.visibility.get(a, {}).get(s["entityId"], np.nan)
            for ego, eo in out.egos.items():
                if eo.grids:
                    row[camelJoin("hmm", ego)] = float(eo.grids["hmmFull"][core].mean()) if core.size else np.nan
                    row[camelJoin("conflict", ego)] = float(eo.grids["merged"]["conflict"][cells].sum() * g.cellArea)
            self.entityHist.append(row)

    def alertFrames(self) -> list[int]:
        return sorted({r["frame"] for r in self.rows if r.get("A5Flag")})


class LiveSession(Session):
    def __init__(self, family: str, seed: int, configuration: dict | None = None, duration: float | None = None):
        configuration = configuration or loadConfig()
        resolvedFamily = resolveFamily(family)
        params = {**configuration.get("scenarioDefaults", {}), "duration": duration or configuration["simulation"].get("duration", 15.0)}
        self.spec: ScenarioSpec = buildScenario(resolvedFamily, seed, params)
        self.engine = SimulationEngine(self.spec, configuration, runId=camelJoin(resolvedFamily, f"seed{seed}"))
        self._cache: list[tuple] = []
        super().__init__(self.engine.configuration, self.engine.grid, self.engine.roadMap, self.engine.runId, self.spec.toDict())

    @property
    def numberOfFrames(self) -> int:
        return self.engine.numberOfFrames

    def _produce(self, k: int):
        while len(self._cache) <= k:
            rec, truth = self.engine.step()
            self._cache.append((rec, truth))
            self.engine.trace.frames.append(rec)
            self.engine.trace.truths.append(truth)
            self.engine.trace.messages.update(rec.newMessages)
        return self._cache[k]

    def trace(self):
        """Recorded trace of everything simulated so far."""
        self.engine.trace.networkLog = [e.asDict() for e in self.engine.network.log]
        self.engine.trace.metadata.update({"numberOfFrames": len(self.engine.trace.frames), "dt": self.engine.dt,
                                           "resolvedFaults": self.engine.injector.resolved,
                                           "agents": sorted(self.engine.agents)})
        return self.engine.trace


class ReplaySession(Session):
    def __init__(self, tracePath: Path):
        self.traceObject = loadTrace(tracePath)
        configuration = self.traceObject.config
        roadMap = makeRoadMap(configuration)
        grid = makeGrid(configuration, roadMap)
        super().__init__(configuration, grid, roadMap, self.traceObject.runId, self.traceObject.scenario)

    def _probeCells(self):
        return probeCellsFor(self.traceObject, self.grid) if hasattr(self, "traceObject") else np.empty(0, np.int64)

    @property
    def numberOfFrames(self) -> int:
        return self.traceObject.numberOfFrames

    def _produce(self, k: int):
        return self.traceObject.frames[k], self.traceObject.truths[k]
