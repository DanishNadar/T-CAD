"""Probability calibration quality: Brier score, NLL, ECE and reliability diagrams.

Binning (documented): ``defaultNumberOfBins`` = 10 equal-width bins on [0, 1]; a probability p falls in
bin min(floor(p * 10), 9). ECE = sum_b (numberOfB / N) * |mean(p)_b - mean(y)_b|.
Accumulators allow streaming evaluation over millions of cells without storing them.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

defaultNumberOfBins = 10
epsilon = 1e-6


@dataclass
class CalibrationAccumulator:
    numberOfBins: int = defaultNumberOfBins
    count: np.ndarray = field(default=None)
    sumP: np.ndarray = field(default=None)
    sumY: np.ndarray = field(default=None)
    brier: float = 0.0
    nll: float = 0.0
    correct: int = 0
    n: int = 0

    def __post_init__(self):
        if self.count is None:
            self.count = np.zeros(self.numberOfBins)
            self.sumP = np.zeros(self.numberOfBins)
            self.sumY = np.zeros(self.numberOfBins)

    def update(self, p: np.ndarray, y: np.ndarray) -> None:
        p = np.clip(np.asarray(p, float), epsilon, 1 - epsilon)
        y = np.asarray(y, float)
        if p.size == 0:
            return
        b = np.minimum((p * self.numberOfBins).astype(np.int64), self.numberOfBins - 1)
        self.count += np.bincount(b, minlength=self.numberOfBins)
        self.sumP += np.bincount(b, weights=p, minlength=self.numberOfBins)
        self.sumY += np.bincount(b, weights=y, minlength=self.numberOfBins)
        self.brier += float(np.sum((p - y) ** 2))
        self.nll += float(-np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))
        self.correct += int(np.sum((p >= 0.5) == (y > 0.5)))
        self.n += int(p.size)

    def merge(self, other: "CalibrationAccumulator") -> "CalibrationAccumulator":
        out = CalibrationAccumulator(self.numberOfBins)
        for k in ("count", "sumP", "sumY"):
            setattr(out, k, getattr(self, k) + getattr(other, k))
        out.brier, out.nll = self.brier + other.brier, self.nll + other.nll
        out.correct, out.n = self.correct + other.correct, self.n + other.n
        return out

    def metrics(self) -> dict:
        if self.n == 0:
            return {"n": 0, "brier": np.nan, "nll": np.nan, "ece": np.nan, "accuracy": np.nan}
        nz = self.count > 0
        gap = np.abs(self.sumP[nz] / self.count[nz] - self.sumY[nz] / self.count[nz])
        ece = float(np.sum(self.count[nz] / self.n * gap))
        return {"n": self.n, "brier": self.brier / self.n, "nll": self.nll / self.n, "ece": ece,
                "accuracy": self.correct / self.n}

    def reliability(self) -> dict:
        nz = np.maximum(self.count, 1)
        return {"binLower": (np.arange(self.numberOfBins) / self.numberOfBins).tolist(),
                "meanPredicted": (self.sumP / nz).tolist(), "observedFrequency": (self.sumY / nz).tolist(),
                "count": self.count.tolist()}

    def toDict(self) -> dict:
        return {"numberOfBins": self.numberOfBins, "count": self.count.tolist(), "sumP": self.sumP.tolist(),
                "sumY": self.sumY.tolist(), "brier": self.brier, "nll": self.nll, "correct": self.correct, "n": self.n}

    @classmethod
    def fromDict(cls, d: dict) -> "CalibrationAccumulator":
        a = cls(d["numberOfBins"])
        a.count, a.sumP, a.sumY = np.array(d["count"]), np.array(d["sumP"]), np.array(d["sumY"])
        a.brier, a.nll, a.correct, a.n = d["brier"], d["nll"], d["correct"], d["n"]
        return a


def brierScore(p, y) -> float:
    p, y = np.asarray(p, float), np.asarray(y, float)
    return float(np.mean((p - y) ** 2))


def negativeLogLikelihood(p, y) -> float:
    p = np.clip(np.asarray(p, float), epsilon, 1 - epsilon)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def expectedCalibrationError(p, y, numberOfBins: int = defaultNumberOfBins) -> float:
    acc = CalibrationAccumulator(numberOfBins)
    acc.update(p, y)
    return acc.metrics()["ece"]
