"""Estimate the probabilistic observation model from CALIBRATION-split traces only.

Estimated quantities (all saved to ``data/calibration/observationModel.json``):
  * P(z | X, distance bin) for z in {U, F, O}, X in {free, occ}: counts of each source's
    observation code against ground-truth occupancy, pooled over (a) each vehicle's own
    fresh map and (b) every received report after time alignment (so the likelihoods
    include the residual synchronisation error the models actually face);
  * occupancy base rate (prior) over ROI cells within sensing range;
  * HMM transition probabilities from ground-truth cell flips per frame;
  * inter-source error correlation rho (Pearson correlation of the error indicators of
    two sources observing the same cell in the same frame).
Ground truth is legitimately used here because calibration is a supervised offline step
on a disjoint split; the resulting parameters are then frozen for validation/test.
"""
from __future__ import annotations

import numpy as np

from tcad.models.observationModel import ObservationModel
from tcad.network.synchronization import alignReport
from tcad.perception.occupancy import occupiedCode, unknownCode, GridSpec


class CalibrationAccumulator:
    def __init__(self, grid: GridSpec, bins, maxRange: float = 50.0):
        self.grid = grid
        self.bins = np.asarray(bins, dtype=float)
        self.maxRange = maxRange
        nb = len(self.bins) - 1
        self.counts = np.zeros((nb, 3, 2), dtype=np.int64)
        self.countsOwn = np.zeros((nb, 3, 2), dtype=np.int64)
        self.flip = np.zeros((2, 2), dtype=np.int64)
        self.numberOfInRange = 0
        self.numberOfOccInRange = 0
        self.pairN = 0
        self.pairS = np.zeros(2)
        self.pairSs = np.zeros(2)
        self.pairSp = 0.0
        self.numberOfFrames = 0
        self.runs: list[str] = []

    def _bin(self, d):
        return np.clip(np.searchsorted(self.bins, d, side="right") - 1, 0, len(self.bins) - 2)

    def _add(self, codes, origin, gt, target):
        d = np.hypot(self.grid.cx - origin[0], self.grid.cy - origin[1])
        m = d <= self.maxRange
        b = self._bin(d[m])
        np.add.at(target, (b, codes[m].astype(np.int64), gt[m].astype(np.int64)), 1)

    def addTrace(self, trace, syncConfig: dict) -> None:
        self.runs.append(trace.runId)
        previousGroundTruth = None
        latest: dict[str, dict] = {}
        for rec, truth in zip(trace.frames, trace.truths):
            gt = truth.groundTruthOccupied
            self.numberOfFrames += 1
            if previousGroundTruth is not None:
                np.add.at(self.flip, (previousGroundTruth.astype(np.int64), gt.astype(np.int64)), 1)
            previousGroundTruth = gt
            inRange = np.zeros(self.grid.numberOfCells, bool)
            ownCodes = {}
            for aid, vf in rec.vehicles.items():
                occ = vf.perception.occupancy
                self._add(occ.codes, occ.origin, gt, self.counts)
                self._add(occ.codes, occ.origin, gt, self.countsOwn)
                inRange |= np.hypot(self.grid.cx - occ.origin[0], self.grid.cy - occ.origin[1]) <= self.maxRange
                ownCodes[aid] = occ.codes
            self.numberOfInRange += int(inRange.sum())
            self.numberOfOccInRange += int((gt & inRange).sum())
            # received, time-aligned reports
            for rcv, mids in rec.inbox.items():
                for mid in mids:
                    message = trace.messages.get(mid)
                    if message is None:
                        continue
                    cur = latest.setdefault(rcv, {}).get(message.sender)
                    if cur is None or message.timestamp > cur.timestamp:
                        latest[rcv][message.sender] = message
            for rcv, bySender in latest.items():
                for snd, message in bySender.items():
                    ar = alignReport(message, rec.time, self.grid, syncConfig)
                    if ar is not None and ar.age > 1e-6:
                        self._add(ar.codes, np.array(message.senderPose[:2]), gt, self.counts)
            # inter-source error correlation on own maps (same frame)
            ids = sorted(ownCodes)
            for a in range(len(ids)):
                for c in range(a + 1, len(ids)):
                    za, zb = ownCodes[ids[a]], ownCodes[ids[c]]
                    both = (za != unknownCode) & (zb != unknownCode)
                    if not both.any():
                        continue
                    ea = ((za[both] == occupiedCode) != gt[both]).astype(float)
                    eb = ((zb[both] == occupiedCode) != gt[both]).astype(float)
                    self.pairN += ea.size
                    self.pairS += [ea.sum(), eb.sum()]
                    self.pairSs += [(ea ** 2).sum(), (eb ** 2).sum()]
                    self.pairSp += float((ea * eb).sum())

    def rho(self) -> float:
        n = self.pairN
        if n < 2:
            return 0.0
        ma, mb = self.pairS / n
        va = self.pairSs[0] / n - ma ** 2
        vb = self.pairSs[1] / n - mb ** 2
        cov = self.pairSp / n - ma * mb
        if va <= 0 or vb <= 0:
            return 0.0
        return float(np.clip(cov / np.sqrt(va * vb), 0.0, 0.95))

    def transitions(self) -> tuple[float, float]:
        f = self.flip.astype(float)
        p01 = f[0, 1] / max(f[0].sum(), 1.0)
        p10 = f[1, 0] / max(f[1].sum(), 1.0)
        return float(max(p01, 1e-4)), float(max(p10, 1e-4))

    def build(self, alpha: float = 1.0, unknownPolicy: str = "uninformative", maxAbsLlr: float = 8.0) -> ObservationModel:
        p01, p10 = self.transitions()
        prior = self.numberOfOccInRange / max(self.numberOfInRange, 1)
        meta = {"runs": self.runs, "numberOfFrames": self.numberOfFrames, "counts": self.counts.tolist(),
                "countsOwnOnly": self.countsOwn.tolist(), "flipCounts": self.flip.tolist(),
                "pairObservations": self.pairN, "estimatedRho": self.rho(),
                "split": "calibration"}
        return ObservationModel.fromCounts(self.bins, self.counts, alpha, priorOccupied=float(prior), rho=self.rho(),
                                            pFreeToOcc=p01, pOccToFree=p10, unknownPolicy=unknownPolicy,
                                            maxAbsLlr=maxAbsLlr, meta=meta)
