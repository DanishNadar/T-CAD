"""CAD-HMM: temporal occupancy filtering banks used by T-CAD.

Each ego vehicle maintains three kinds of forward filters (``BinaryOccupancyHMM``):

* **source filters** ``H_s``  - one per source s (ego + each sender), fed only by s's own
  observation stream. Used by A3 (CAD + HMM): conflicts are judged between temporally
  filtered single-source beliefs, isolating the temporal component (no cross-source fusion).
* **leave-one-out filters** ``H_{-j}`` - one per reporter j, fed by the (tempered) fused
  evidence of every source except j. Used by A4 (CAD + Bayesian + HMM). Because j's data
  never enters H_{-j}, a persistent false report cannot make the corroborating belief
  adapt to it.
* **full filter** ``H_all`` - all sources; used for visualisation and occupancy evaluation.

Evidence enters a filter only when a source delivers a *new* report (stale reports
reused by instantaneous methods are not re-counted). Motion models:

* ``static`` - fixed transition matrix for every cell;
* ``motionCompensated`` - before the update, the predicted belief is advected with the
  tracked detections of the contributing sources: a moving object's previous footprint
  relaxes to the prior, its predicted footprint is raised to ``arriveProbability``;
* ``adaptive`` - per-cell transition probabilities grow with an online estimate of how
  often the fused observation of that cell changes.
No ground truth is used for motion: only tracker velocity estimates from detections.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from tcad.models.bayesianFusion import temperingFactor
from tcad.models.occupancyHmm import BinaryOccupancyHMM, HMMStep
from tcad.perception.occupancy import GridSpec


@dataclass
class SourceEvidence:
    sourceId: str
    logLFree: np.ndarray
    logLOcc: np.ndarray
    observed: np.ndarray
    isNew: bool
    motionCells: tuple = field(default_factory=lambda: (np.empty(0, np.int64), np.empty(0, np.int64)))  # (vacated, arrived)


def motionCells(grid: GridSpec, detections, dt: float, minSpeed: float) -> tuple[np.ndarray, np.ndarray]:
    """(vacated, arrived) cells for detections moving faster than ``minSpeed``."""
    vac, arr = [], []
    for d in detections:
        if d.speed < minSpeed:
            continue
        new = grid.cellsInBox(d.x, d.y, d.yaw, d.length, d.width)
        old = grid.cellsInBox(d.x - d.vx * dt, d.y - d.vy * dt, d.yaw, d.length, d.width)
        vac.append(np.setdiff1d(old, new))
        arr.append(new)
    cat = lambda xs: np.unique(np.concatenate(xs)) if xs else np.empty(0, np.int64)
    return cat(vac), cat(arr)


class TemporalBank:
    """All CAD-HMM filters of one ego vehicle."""

    def __init__(self, numberOfCells: int, p01: float, p10: float, prior: float, rho: float, configuration: dict,
                 correlationModel: str = "tempered"):
        h = configuration.get("hmm", {})
        self.n = numberOfCells
        self.p01, self.p10 = p01, p10
        self.prior = prior
        self.rho = rho
        self.corrModel = correlationModel
        self.motionModel = h.get("motionModel", "motionCompensated")
        self.arriveProbability = float(h.get("motion", {}).get("arriveProbability", 0.8))
        self.emissionMode = h.get("emissionMode", "perVehicle")
        self.fusedMaxLlr = float(h.get("fusedMaxLlr", 3.0))
        a = h.get("adaptive", {})
        self.adEma, self.adGain, self.adMax = float(a.get("ema", 0.2)), float(a.get("gain", 0.5)), float(a.get("maxSwitch", 0.3))
        self.changeRate = np.zeros(numberOfCells)
        self._lastMap = None
        self.source: dict[str, BinaryOccupancyHMM] = {}
        self.loo: dict[str, BinaryOccupancyHMM] = {}
        self.full = BinaryOccupancyHMM(numberOfCells, p01, p10, initial=prior)
        self.lastSteps: dict[str, HMMStep] = {}

    def _newFilter(self) -> BinaryOccupancyHMM:
        return BinaryOccupancyHMM(self.n, self.p01, self.p10, initial=self.prior)

    def _transitions(self):
        if self.motionModel != "adaptive":
            return self.p01, self.p10
        p01 = np.clip(self.p01 + self.adGain * self.changeRate, 0, self.adMax)
        p10 = np.clip(self.p10 + self.adGain * self.changeRate, 0, self.adMax)
        return p01, p10

    def _predicted(self, filt: BinaryOccupancyHMM, evidence: list[SourceEvidence]) -> np.ndarray | None:
        if self.motionModel != "motionCompensated":
            return None
        pred = filt.predict(*self._transitions())
        for e in evidence:
            vac, arr = e.motionCells
            if vac.size:
                pred[vac] = np.minimum(pred[vac], self.prior)
            if arr.size:
                pred[arr] = np.maximum(pred[arr], self.arriveProbability)
        return pred

    def _combine(self, evidence: list[SourceEvidence]):
        new = [e for e in evidence if e.isNew]
        if not new:
            return None, None, None
        lf = np.stack([np.where(e.observed, e.logLFree, 0.0) for e in new])
        lo = np.stack([np.where(e.observed, e.logLOcc, 0.0) for e in new])
        obs = np.stack([e.observed for e in new])
        numberOfObs = obs.sum(axis=0)
        alpha = temperingFactor(numberOfObs, self.rho, self.corrModel)
        lfS, loS = alpha * lf.sum(axis=0), alpha * lo.sum(axis=0)
        if self.emissionMode == "fused":
            llr = np.clip(loS - lfS, -self.fusedMaxLlr, self.fusedMaxLlr)
            loS, lfS = llr, np.zeros_like(llr)
        return lfS, loS, numberOfObs > 0

    def _run(self, key: str, filt: BinaryOccupancyHMM, evidence: list[SourceEvidence], t: float) -> HMMStep:
        lf, lo, obs = self._combine(evidence)
        p01, p10 = self._transitions()
        pred = self._predicted(filt, evidence)
        step = filt.step(lf, lo, obs, p01=p01, p10=p10, predictedOverride=pred, t=t)
        self.lastSteps[key] = step
        return step

    def update(self, evidence: dict[str, SourceEvidence], reporters: list[str], t: float,
               runSource: bool = True, runLoo: bool = True, runFull: bool = True) -> None:
        if self.motionModel == "adaptive":
            newAll = [e for e in evidence.values() if e.isNew]
            if newAll:
                llr = sum(np.where(e.observed, e.logLOcc - e.logLFree, 0.0) for e in newAll)
                obs = np.any(np.stack([e.observed for e in newAll]), axis=0)
                cur = llr > 0
                if self._lastMap is not None:
                    changed = (cur != self._lastMap) & obs
                    self.changeRate = np.where(obs, (1 - self.adEma) * self.changeRate + self.adEma * changed, self.changeRate)
                self._lastMap = np.where(obs, cur, self._lastMap if self._lastMap is not None else cur)
        if runSource:
            for sid in sorted(set(self.source) | set(evidence)):
                if sid not in self.source:
                    self.source[sid] = self._newFilter()
                ev = [evidence[sid]] if sid in evidence else []
                self._run(f"src:{sid}", self.source[sid], ev, t)
        if runLoo:
            for j in sorted(set(self.loo) | set(reporters)):
                if j not in self.loo:
                    self.loo[j] = self._newFilter()
                ev = [e for k, e in evidence.items() if k != j]
                self._run(f"loo:{j}", self.loo[j], ev, t)
        if runFull:
            self._run("full", self.full, list(evidence.values()), t)

    def memoryBytes(self) -> int:
        numberOfFilters = len(self.source) + len(self.loo) + 1
        return int(numberOfFilters * self.n * 8 * 2 + self.changeRate.nbytes)
