"""Calibrated probabilistic observation model P(z | X, d).

Four quantities are deliberately distinct in T-CAD:
  1. raw detector confidence      (sensor output, ``Detection.confidence``)
  2. calibrated likelihood        P(z | X, distance bin)            <- this module
  3. posterior occupancy          P(X | evidence)                   (bayesianFusion / occupancyHmm)
  4. anomaly score                (cadBaseline / anomalyScoring / tcad)

z in {Unknown, Free, Occupied} is the per-cell classification of one source's map;
X in {free, occupied} is the latent physical state. Missing observations (no report,
cell outside the report) contribute no factor at all. Unknown observations are, by
default, *uninformative* (likelihood ratio 1); the ``calibrated`` policy instead uses
the estimated P(Unknown | X, d), which is reported but not used by default.

Parameters are estimated ONLY from calibration-split scenarios
(``tcad.sensors.calibration``), never from validation or test scenarios.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from tcad.perception.occupancy import freeCode, occupiedCode, unknownCode
from tcad.utils.validation import clipProbability, logit

stateFree, stateOcc = 0, 1


@dataclass
class ObservationModel:
    bins: np.ndarray                      # (B+1,) distance bin edges (m)
    table: np.ndarray                     # (B, 3, 2): P(z | X, bin); z index = code, X index = state
    priorOccupied: float = 0.1
    rho: float = 0.0                      # inter-source error correlation estimate
    pFreeToOcc: float = 0.01           # HMM transition estimates (per frame)
    pOccToFree: float = 0.03
    unknownPolicy: str = "uninformative"
    maxAbsLlr: float = 8.0
    source: str = "nominal"               # nominal | calibrated
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.bins = np.asarray(self.bins, dtype=float)
        self.table = np.asarray(self.table, dtype=float)
        sums = self.table.sum(axis=1)
        if not np.allclose(sums, 1.0, atol=1e-6):
            raise ValueError("each P(. | X, bin) must sum to 1 over observation codes")
        self._log = np.log(clipProbability(self.table, 1e-9))
        llr = self._log[:, :, stateOcc] - self._log[:, :, stateFree]   # (B, 3)
        llr = np.clip(llr, -self.maxAbsLlr, self.maxAbsLlr)
        if self.unknownPolicy == "uninformative":
            llr[:, unknownCode] = 0.0
        self._llr = llr

    # ------------------------------------------------------------------ construction
    @classmethod
    def nominal(cls, configuration: dict) -> "ObservationModel":
        om = configuration.get("observationModel", {})
        n = om.get("nominal", {})
        bins = np.asarray(om.get("distanceBins", [0, 10, 20, 30, 40, 50.5]), dtype=float)
        poO, pfO = float(n.get("pObsOccGivenOcc", 0.9)), float(n.get("pObsFreeGivenOcc", 0.05))
        pfF, poF = float(n.get("pObsFreeGivenFree", 0.95)), float(n.get("pObsOccGivenFree", 0.02))
        columnOcc = np.array([1 - poO - pfO, pfO, poO])
        columnFree = np.array([1 - pfF - poF, pfF, poF])
        table = np.repeat(np.stack([columnFree, columnOcc], axis=1)[None], len(bins) - 1, axis=0)
        hm = configuration.get("hmm", {}).get("transition", {})
        bf = configuration.get("bayesianFusion", {})
        return cls(bins, table, priorOccupied=float(bf.get("priorOccupied") or 0.1), rho=float(bf.get("rho") or 0.0),
                   pFreeToOcc=float(hm.get("pFreeToOcc", 0.01)), pOccToFree=float(hm.get("pOccToFree", 0.03)),
                   unknownPolicy=om.get("unknownPolicy", "uninformative"),
                   maxAbsLlr=float(bf.get("maxAbsLlr", 8.0)), source="nominal")

    @classmethod
    def fromCounts(cls, bins, counts: np.ndarray, alpha: float = 1.0, **kw) -> "ObservationModel":
        """counts (B, 3, 2): number of (observation code, true state) pairs per distance bin.
        Laplace (add-alpha) smoothing guarantees strictly positive probabilities."""
        c = np.asarray(counts, dtype=float) + alpha
        table = c / c.sum(axis=1, keepdims=True)
        return cls(np.asarray(bins, float), table, source="calibrated", **kw)

    # ------------------------------------------------------------------ queries
    def binIndex(self, dist: np.ndarray) -> np.ndarray:
        d = np.nan_to_num(np.asarray(dist, dtype=float), nan=0.0)
        return np.clip(np.searchsorted(self.bins, d, side="right") - 1, 0, len(self.bins) - 2)

    def llr(self, codes: np.ndarray, dist: np.ndarray) -> np.ndarray:
        """log P(z|occ) - log P(z|free) per cell (nats); 0 for uninformative Unknown."""
        return self._llr[self.binIndex(dist), codes.astype(np.int64)]

    def logLikelihoods(self, codes: np.ndarray, dist: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(log P(z|free), log P(z|occ)); Unknown -> (0, 0) under the uninformative policy."""
        b = self.binIndex(dist)
        c = codes.astype(np.int64)
        lf = self._log[b, c, stateFree].copy()
        lo = self._log[b, c, stateOcc].copy()
        if self.unknownPolicy == "uninformative":
            u = c == unknownCode
            lf[u] = 0.0
            lo[u] = 0.0
        return lf, lo

    def singlePosterior(self, codes: np.ndarray, dist: np.ndarray, prior: float | None = None) -> np.ndarray:
        """P(occupied | one observation) with the base-rate prior."""
        p = self.priorOccupied if prior is None else prior
        return 1.0 / (1.0 + np.exp(-(logit(p) + self.llr(codes, dist))))

    def claimConfidence(self, codes: np.ndarray, dist: np.ndarray) -> np.ndarray:
        """P(X = state claimed by z | z) for Free/Occupied claims, 0 for Unknown."""
        pOcc = self.singlePosterior(codes, dist)
        out = np.where(codes == occupiedCode, pOcc, np.where(codes == freeCode, 1.0 - pOcc, 0.0))
        return out

    @property
    def stationaryOccupied(self) -> float:
        return self.pFreeToOcc / (self.pFreeToOcc + self.pOccToFree)

    # ------------------------------------------------------------------ persistence
    def toDict(self) -> dict:
        return {"bins": self.bins.tolist(), "table": self.table.tolist(), "priorOccupied": self.priorOccupied,
                "rho": self.rho, "pFreeToOcc": self.pFreeToOcc, "pOccToFree": self.pOccToFree,
                "unknownPolicy": self.unknownPolicy, "maxAbsLlr": self.maxAbsLlr, "source": self.source,
                "meta": self.meta}

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.toDict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "ObservationModel":
        d = json.loads(Path(path).read_text())
        return cls(np.array(d["bins"]), np.array(d["table"]), d["priorOccupied"], d["rho"], d["pFreeToOcc"],
                   d["pOccToFree"], d["unknownPolicy"], d["maxAbsLlr"], d["source"], d.get("meta", {}))


def loadObservationModel(configuration: dict, projectRoot: Path | None = None, required: bool = False) -> ObservationModel:
    """Calibrated model if configured and available, otherwise the nominal model."""
    om = configuration.get("observationModel", {})
    if om.get("useCalibrated", True):
        p = Path(om.get("calibrationFile", "data/calibration/observationModel.json"))
        if not p.is_absolute() and projectRoot is not None:
            p = projectRoot / p
        if p.exists():
            model = ObservationModel.load(p)
            model.unknownPolicy = om.get("unknownPolicy", model.unknownPolicy)
            bf = configuration.get("bayesianFusion", {})
            if bf.get("priorOccupied") is not None:
                model.priorOccupied = float(bf["priorOccupied"])
            if bf.get("rho") is not None:
                model.rho = float(bf["rho"])
            hm = configuration.get("hmm", {}).get("transition", {})
            if hm.get("mode", "learned") == "fixed":
                model.pFreeToOcc = float(hm.get("pFreeToOcc", model.pFreeToOcc))
                model.pOccToFree = float(hm.get("pOccToFree", model.pOccToFree))
            model.__post_init__()
            return model
        if required:
            raise FileNotFoundError(f"Calibrated observation model not found at {p}. "
                                    "Run: python scripts/calibrateSensors.py --config configs/sensors.yaml")
    return ObservationModel.nominal(configuration)
