"""T-CAD: Temporal Collaborative Anomaly Detection (full system and ablations).

Configurations (all computed from the *same* aligned observations each frame):

  A0     CAD-inspired baseline: binary conflict area (occupancy + spoof + remove checks)
  A1     CAD + calibrated observations: conflicts weighted by calibrated likelihoods
  A2     CAD + Bayesian corroboration: leave-one-out fused posterior as evidence
  A3     CAD + HMM (CAD-HMM): per-source temporal filters, pairwise evidence (no fusion)
  A4     CAD + Bayesian + HMM: leave-one-out *temporal* fused evidence
  A5     T-CAD, interpretable rule: CAD strong alert OR A4 alert; abstain without corroboration
  A5-LR  T-CAD, regularised logistic-regression decision layer on calibrated evidence features

The CAD alert (A0) is always computed and logged independently; neither the HMM nor the
decision layer can suppress a strong CAD conflict. A low observation probability is
treated as evidence of *inconsistency*, not proof of malicious intent.

This module never receives ground truth: ``step`` consumes only ``FrameRecord`` objects
(sensor-derived perception results and V2V messages).
"""
from __future__ import annotations

import json
import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from tcad.models.anomalyScoring import claimWeight, corroborationFraction, evidenceScore, excessSurprise
from tcad.models.bayesianFusion import BayesianCorroboration, fuseLlr, posteriorFromLlr
from tcad.models.cadBaseline import CADBaseline, SourceView, boxCellsFor
from tcad.models.cadHmm import SourceEvidence, TemporalBank, motionCells
from tcad.models.observationModel import ObservationModel
from tcad.network.messages import V2VMessage
from tcad.network.synchronization import alignReport
from tcad.perception.occupancy import freeCode, occupiedCode, unknownCode, GridSpec
from tcad.utils.validation import binaryEntropy

configurationIds = ["A0", "A1", "A2", "A3", "A4", "A5", "A5-LR"]
configLabels = {
    "A0": "A0 CAD (baseline)",
    "A1": "A1 CAD + calibrated obs.",
    "A2": "A2 CAD + Bayesian corrob.",
    "A3": "A3 CAD-HMM",
    "A4": "A4 CAD + Bayes + HMM",
    "A5": "A5 T-CAD (rule)",
    "A5-LR": "A5-LR T-CAD (logistic)",
}
components = {
    "A0": ("sync", "cad"),
    "A1": ("sync", "cad", "obs", "scoreA1"),
    "A2": ("sync", "cad", "obs", "bayes", "scoreA2"),
    "A3": ("sync", "cad", "obs", "sourceHmm", "scoreA3"),
    "A4": ("sync", "cad", "obs", "sourceHmm", "looHmm", "scoreA4"),
    "A5": ("sync", "cad", "obs", "bayes", "sourceHmm", "looHmm", "scoreA4", "features", "decision"),
    "A5-LR": ("sync", "cad", "obs", "bayes", "sourceHmm", "looHmm", "scoreA1", "scoreA2", "scoreA3",
              "scoreA4", "features", "decision"),
}
lrFeatures = ["logA0", "logA1", "logA2", "logA3", "logA4", "logA0Spoof", "logA0Remove",
               "logTemporalSurprise", "looEntropyMean", "corroborationFraction", "numberOfObsMean",
               "logOverlap", "messageAge", "isNew"]


def lrFeatureVector(row: dict) -> np.ndarray:
    l = lambda k: np.log1p(max(float(row.get(k, 0.0) or 0.0), 0.0))
    cf = row.get("corroborationFraction")
    cf = 0.5 if cf is None or not np.isfinite(cf) else cf
    return np.array([l("A0Score"), l("A1Score"), l("A2Score"), l("A3Score"), l("A4Score"),
                     l("A0Spoof"), l("A0Remove"), l("temporalSurprise"), float(row.get("looEntropyMean", 1.0)),
                     cf, float(row.get("numberOfObsMean", 0.0)), l("overlapCells"), float(row.get("messageAge", 0.0)),
                     float(row.get("isNew", 1))])


# =============================================================================== decision layer
@dataclass
class DecisionLayer:
    thresholds: dict                     # A0..A4 -> score threshold (m^2)
    strongCad: float                    # A0 threshold for an always-preserved strong CAD alert
    ruleTau4: float                     # A4 threshold inside the A5 rule
    lrModel: object | None = None       # sklearn Pipeline(StandardScaler, LogisticRegression)
    lrTau: float = 0.5
    minOverlapCells: int = 20
    source: str = "default"
    meta: dict = field(default_factory=dict)

    @classmethod
    def default(cls, configuration: dict) -> "DecisionLayer":
        th = dict(configuration.get("cad", {}).get("defaultThresholds", {}))
        return cls(th, strongCad=3.0 * float(th.get("A0", 3.0)), ruleTau4=float(th.get("A4", 2.0)),
                   minOverlapCells=int(configuration.get("cad", {}).get("minOverlapCells", 20)), source="default")

    def apply(self, row: dict) -> dict:
        abstain = row["overlapCells"] < self.minOverlapCells
        row["abstain"] = bool(abstain)
        for c in ("A0", "A1", "A2", "A3", "A4"):
            row[f"{c}Flag"] = bool(row[f"{c}Score"] >= self.thresholds.get(c, np.inf))
        strong = row["A0Score"] >= self.strongCad
        row["cadStrongAlert"] = bool(strong)
        s5 = max(row["A0Score"] / max(self.strongCad, 1e-9), row["A4Score"] / max(self.ruleTau4, 1e-9))
        row["A5Score"] = float(s5)
        row["A5Flag"] = bool(strong or (s5 >= 1.0 and not abstain))
        if self.lrModel is not None:
            p = float(self.lrModel.predict_proba(lrFeatureVector(row)[None])[0, 1])
            row["A5-LRScore"] = p
            row["A5-LRFlag"] = bool(strong or (p >= self.lrTau and not abstain))
        else:
            row["A5-LRScore"] = float("nan")
            row["A5-LRFlag"] = False
        row["A5Outcome"] = "alert" if row["A5Flag"] else ("insufficientEvidence" if abstain else "consistent")
        return row

    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        (d / "thresholds.json").write_text(json.dumps({
            "thresholds": self.thresholds, "strongCad": self.strongCad, "ruleTau4": self.ruleTau4,
            "lrTau": self.lrTau, "minOverlapCells": self.minOverlapCells, "source": self.source,
            "lrFeatures": lrFeatures, "meta": self.meta}, indent=2))
        if self.lrModel is not None:
            with open(d / "decisionLr.pkl", "wb") as fh:
                pickle.dump(self.lrModel, fh)

    @classmethod
    def load(cls, directory: str | Path) -> "DecisionLayer":
        d = Path(directory)
        js = json.loads((d / "thresholds.json").read_text())
        lr = None
        if (d / "decisionLr.pkl").exists():
            with open(d / "decisionLr.pkl", "rb") as fh:   # self-generated artefact
                lr = pickle.load(fh)
        return cls(js["thresholds"], js["strongCad"], js["ruleTau4"], lr, js.get("lrTau", 0.5),
                   js.get("minOverlapCells", 20), js.get("source", "validation"), js.get("meta", {}))


# =============================================================================== outputs
@dataclass
class EgoOutput:
    ego: str
    frame: int
    time: float
    rows: list[dict]                                   # one feature row per reporter
    timings: dict                                      # component -> seconds
    sources: list[str]
    cellScores: dict = field(default_factory=dict)    # reporter -> {config: (n,) array}
    claims: dict = field(default_factory=dict)         # reporter -> aligned codes (n,)
    grids: dict = field(default_factory=dict)          # visualisation layers (optional)
    probes: list = field(default_factory=list)         # HMM diagnostics at probe cells
    fused: dict = field(default_factory=dict)          # full posteriors for occupancy evaluation
    memoryBytes: int = 0


@dataclass
class FrameOutput:
    frame: int
    time: float
    egos: dict[str, EgoOutput]

    def rows(self) -> list[dict]:
        out = []
        for e in self.egos.values():
            out.extend(e.rows)
        return out


@dataclass
class _EgoState:
    latest: dict = field(default_factory=dict)        # sender -> V2VMessage
    consumed: dict = field(default_factory=dict)      # sender -> last msg id fed to filters
    bank: TemporalBank | None = None
    outOfOrder: int = 0


# =============================================================================== pipeline
class TCADPipeline:
    def __init__(self, grid: GridSpec, configuration: dict, obsModel: ObservationModel, decision: DecisionLayer | None = None,
                 dt: float = 0.1, keepGrids: bool = False, collectCellScores: bool = False,
                 collectFused: bool = False, probeCells: np.ndarray | None = None,
                 nominalModel: ObservationModel | None = None):
        self.grid = grid
        self.nominalModel = nominalModel
        self.configuration = configuration
        self.om = obsModel
        self.decision = decision or DecisionLayer.default(configuration)
        self.dt = dt
        self.keepGrids = keepGrids
        self.collectCellScores = collectCellScores
        self.collectFused = collectFused
        self.probeCells = np.asarray(probeCells if probeCells is not None else [], dtype=np.int64)
        self.cad = CADBaseline(grid, configuration)
        bf = configuration.get("bayesianFusion", {})
        self.corrModel = bf.get("correlationModel", "tempered")
        self.prior = float(obsModel.priorOccupied)
        self.bayes = BayesianCorroboration(self.prior, obsModel.rho, self.corrModel)
        self.syncConfig = configuration.get("cad", {}).get("synchronization", {})
        self.removeMin = int(configuration.get("cad", {}).get("removeMinCells", 4))
        self.spoofShrink = float(configuration.get("cad", {}).get("spoofBoxShrink", 0.5))
        hm = configuration.get("hmm", {})
        self.motionMinSpeed = float(hm.get("motion", {}).get("minSpeed", 0.5))
        self.motionModel = hm.get("motionModel", "motionCompensated")
        self.gateCurrent = bool(hm.get("evidenceRequiresCurrentObservation", True))
        vc = configuration.get("simulation", {}).get("vehicle", {})
        self.vehicleDims = (float(vc.get("length", 4.6)), float(vc.get("width", 1.9)))
        self.egos: dict[str, _EgoState] = {}
        self.messageStore: dict[str, V2VMessage] = {}

    # ------------------------------------------------------------------ helpers
    def _bank(self) -> TemporalBank:
        return TemporalBank(self.grid.numberOfCells, self.om.pFreeToOcc, self.om.pOccToFree, self.prior,
                            self.om.rho, self.configuration, self.corrModel)

    def _observed(self, codes: np.ndarray) -> np.ndarray:
        if self.om.unknownPolicy == "uninformative":
            return codes != unknownCode
        return np.ones_like(codes, dtype=bool)

    def ingest(self, record) -> None:
        """Store new messages and update each receiver's latest report per sender."""
        self.messageStore.update(record.newMessages)
        for rcv, mids in record.inbox.items():
            st = self.egos.setdefault(rcv, _EgoState())
            for mid in mids:
                message = self.messageStore.get(mid)
                if message is None:
                    continue
                prev = st.latest.get(message.sender)
                if prev is None or message.timestamp > prev.timestamp:
                    st.latest[message.sender] = message
                else:
                    st.outOfOrder += 1
        horizon = record.time - 3.0
        self.messageStore = {k: m for k, m in self.messageStore.items() if m.timestamp >= horizon}

    # ------------------------------------------------------------------ main step
    def step(self, record) -> FrameOutput:
        self.ingest(record)
        egos = {}
        for ego in sorted(record.vehicles):
            egos[ego] = self._processEgo(ego, record)
        return FrameOutput(record.frame, record.time, egos)

    def _processEgo(self, ego: str, record) -> EgoOutput:
        g, om, t = self.grid, self.om, record.time
        st = self.egos.setdefault(ego, _EgoState())
        if st.bank is None:
            st.bank = self._bank()
        timings: dict[str, float] = {}
        tic = time.perf_counter()
        own = record.vehicles[ego].perception
        egoCodes = own.occupancy.codes
        egoDistance = np.where(egoCodes != unknownCode, own.occupancy.distances(g), np.nan).astype(np.float32)
        p = own.estimatedPose
        ownBody = g.cellsInBox(p.x, p.y, p.yaw, self.vehicleDims[0], self.vehicleDims[1])
        views = {ego: SourceView(ego, egoCodes, egoDistance, np.union1d(boxCellsFor(g, own.detections), ownBody),
                                 own.detections, isEgo=True, isNew=True, age=0.0,
                                 coreCells=boxCellsFor(g, own.detections, self.spoofShrink))}
        for sender in sorted(st.latest):
            if sender == ego:
                continue
            message = st.latest[sender]
            isNew = st.consumed.get(sender) != message.messageId
            ar = alignReport(message, t, g, self.syncConfig, isNew)
            if ar is None:
                continue
            views[sender] = SourceView(sender, ar.codes, ar.distance, boxCellsFor(g, ar.detections), ar.detections,
                                       isNew=isNew, age=ar.age,
                                       coreCells=boxCellsFor(g, ar.detections, self.spoofShrink))
            st.consumed[sender] = message.messageId
        reporters = [k for k in sorted(views) if k != ego]
        timings["sync"] = time.perf_counter() - tic

        tic = time.perf_counter()
        cadRes = {j: self.cad.assess(j, views) for j in reporters}
        timings["cad"] = time.perf_counter() - tic

        tic = time.perf_counter()
        ids = sorted(views)
        lf, lo, llr, obs, pSingle = {}, {}, {}, {}, {}
        for s in ids:
            v = views[s]
            lf[s], lo[s] = om.logLikelihoods(v.codes, v.distance)
            llr[s] = lo[s] - lf[s]
            obs[s] = self._observed(v.codes)
            pSingle[s] = np.where(obs[s], posteriorFromLlr(self.prior, llr[s]), self.prior)
        timings["obs"] = time.perf_counter() - tic

        tic = time.perf_counter()
        fullPost, fullN = self.bayes.full(llr, obs)
        loo = {j: self.bayes.leaveOneOut(j, llr, obs, fullPost) for j in reporters}
        timings["bayes"] = time.perf_counter() - tic

        tic = time.perf_counter()
        evidence = {}
        for s in ids:
            v = views[s]
            mc = motionCells(g, v.detections, self.dt, self.motionMinSpeed) if self.motionModel == "motionCompensated" \
                else (np.empty(0, np.int64), np.empty(0, np.int64))
            evidence[s] = SourceEvidence(s, lf[s], lo[s], obs[s], v.isNew, mc)
        st.bank.update(evidence, reporters, t, runSource=True, runLoo=False, runFull=False)
        timings["sourceHmm"] = time.perf_counter() - tic
        tic = time.perf_counter()
        st.bank.update(evidence, reporters, t, runSource=False, runLoo=True, runFull=False)
        timings["looHmm"] = time.perf_counter() - tic
        tic = time.perf_counter()
        st.bank.update(evidence, reporters, t, runSource=False, runLoo=False, runFull=True)
        timings["fullHmm"] = time.perf_counter() - tic

        rows, cellScores, claims = [], {}, {}
        for k in ("scoreA1", "scoreA2", "scoreA3", "scoreA4", "features", "decision"):
            timings[k] = 0.0
        sourceBeliefs = {s: f.belief for s, f in st.bank.source.items()}
        for j in reporters:
            v = views[j]
            others = [s for s in ids if s != j]
            row = {"frame": record.frame, "time": t, "ego": ego, "reporter": j,
                   "messageId": st.latest[j].messageId, "messageFrame": st.latest[j].frame, "messageAge": round(v.age, 4),
                   "isNew": int(v.isNew), "numberOfSources": len(ids)}
            c = cadRes[j]
            row.update({"A0Score": c.score, "A0Occ": c.occConflictArea, "A0Spoof": c.spoofArea,
                        "A0Remove": c.removeArea, "overlapCells": c.overlapCells,
                        "numberOfConflictingSources": len(c.conflictingSources),
                        "conflictingSources": "+".join(c.conflictingSources)})
            # A1: calibrated single observations, pairwise (max) evidence
            tic = time.perf_counter()
            P = np.stack([pSingle[s] for s in others]) if others else np.full((1, g.numberOfCells), self.prior)
            w1 = claimWeight(v.codes, pSingle[j])
            s1 = evidenceScore(g, v.codes, v.boxCells, w1, P.max(axis=0), (1 - P).max(axis=0), self.prior, self.removeMin, spoofCells=v.coreCells)
            timings["scoreA1"] += time.perf_counter() - tic
            # A2: leave-one-out Bayesian corroboration
            tic = time.perf_counter()
            pl = loo[j].looPosterior
            s2 = evidenceScore(g, v.codes, v.boxCells, w1, pl, 1 - pl, self.prior, self.removeMin, spoofCells=v.coreCells)
            timings["scoreA2"] += time.perf_counter() - tic
            # A3: per-source temporal beliefs, pairwise evidence
            tic = time.perf_counter()
            # temporal evidence of source s counts only where s observes the cell *now*
            # (hmm.evidenceRequiresCurrentObservation); otherwise pure memory of unobserved
            # cells (e.g. trails of vehicles that already left) would create contradictions
            rowsB = []
            for s in sorted(sourceBeliefs):
                if s == j:
                    continue
                if not self.gateCurrent:
                    rowsB.append(sourceBeliefs[s])
                elif s in obs:
                    rowsB.append(np.where(obs[s], sourceBeliefs[s], self.prior))
            B = np.stack(rowsB) if rowsB else np.full((1, g.numberOfCells), self.prior)
            w3 = claimWeight(v.codes, sourceBeliefs[j])
            s3 = evidenceScore(g, v.codes, v.boxCells, w3, B.max(axis=0), (1 - B).max(axis=0), self.prior, self.removeMin, spoofCells=v.coreCells)
            timings["scoreA3"] += time.perf_counter() - tic
            # A4: leave-one-out temporal fused evidence
            tic = time.perf_counter()
            bl = st.bank.loo[j].belief
            if self.gateCurrent:
                bl = np.where(loo[j].looNObs > 0, bl, self.prior)
            s4 = evidenceScore(g, v.codes, v.boxCells, w3, bl, 1 - bl, self.prior, self.removeMin, spoofCells=v.coreCells)
            timings["scoreA4"] += time.perf_counter() - tic
            for name, s in (("A1", s1), ("A2", s2), ("A3", s3), ("A4", s4)):
                row[f"{name}Score"] = s["score"]
                row[f"{name}Occ"] = s["occ"]
                row[f"{name}Spoof"] = s["spoof"]
                row[f"{name}Remove"] = s["remove"]
            # evidence features
            tic = time.perf_counter()
            claimed = v.codes != unknownCode
            coObs = claimed & (loo[j].looNObs > 0)
            step = st.bank.lastSteps.get(f"loo:{j}")
            pred = step.predicted if step is not None else np.full(g.numberOfCells, self.prior)
            surpr = excessSurprise(v.codes, pred, lf[j], lo[j], self.prior)
            row["temporalSurprise"] = float(surpr.sum() * g.cellArea)
            row["temporalSurpriseMean"] = float(surpr[coObs].mean()) if coObs.any() else 0.0
            ent = binaryEntropy(bl)
            row["looEntropyMean"] = float(ent[claimed].mean()) if claimed.any() else 1.0
            row["numberOfObsMean"] = float(loo[j].looNObs[claimed].mean()) if claimed.any() else 0.0
            sup, con, frac = corroborationFraction(v.codes, pl, self.prior)
            row["corroborationSupport"], row["corroborationContradiction"] = sup, con
            row["corroborationFraction"] = frac
            row["claimedOccupiedCells"] = int(np.sum(v.codes == occupiedCode))
            row["claimedFreeCells"] = int(np.sum(v.codes == freeCode))
            timings["features"] += time.perf_counter() - tic
            tic = time.perf_counter()
            self.decision.apply(row)
            timings["decision"] += time.perf_counter() - tic
            rows.append(row)
            if self.collectCellScores or self.keepGrids:
                a0 = np.zeros(g.numberOfCells)
                a0[c.conflictCells] = 1.0
                cellScores[j] = {"A0": a0, "A1": s1["cellScores"], "A2": s2["cellScores"],
                                  "A3": s3["cellScores"], "A4": s4["cellScores"]}
                claims[j] = v.codes
        out = EgoOutput(ego, record.frame, t, rows, timings, ids, cellScores, claims,
                        memoryBytes=st.bank.memoryBytes())
        if self.collectFused or self.keepGrids:
            out.fused = {"bayesFull": fullPost, "numberOfObs": fullN, "hmmFull": st.bank.full.belief.copy(),
                         "egoSingle": pSingle[ego], "egoObserved": obs[ego]}
            if self.nominalModel is not None:   # uncalibrated comparison (evaluation only)
                nm = self.nominalModel
                nllr = {s: nm.llr(views[s].codes, views[s].distance) for s in ids}
                fusedNom, _ = fuseLlr(np.stack([nllr[s] for s in ids]), np.stack([obs[s] for s in ids]),
                                        self.om.rho, self.corrModel)
                out.fused["bayesNominal"] = posteriorFromLlr(nm.priorOccupied, fusedNom)
                fusedNaive, _ = fuseLlr(np.stack([llr[s] for s in ids]), np.stack([obs[s] for s in ids]), 0.0, "none")
                out.fused["bayesNaive"] = posteriorFromLlr(self.prior, fusedNaive)
        if self.keepGrids:
            out.grids = {
                "codes": {s: views[s].codes for s in ids},
                "merged": self.cad.mergedMap(views),
                "bayesFull": fullPost, "hmmFull": st.bank.full.belief.copy(),
                "hmmEntropy": binaryEntropy(st.bank.full.belief),
                "hmmSurprise": st.bank.lastSteps["full"].surprise.copy() if "full" in st.bank.lastSteps else None,
                "looHmm": {j: st.bank.loo[j].belief.copy() for j in reporters},
                "looBayes": {j: loo[j].looPosterior for j in reporters},
                "cad": {j: cadRes[j] for j in reporters},
                "detections": {s: views[s].detections for s in ids},
            }
        if self.probeCells.size:
            fs = st.bank.lastSteps.get("full")
            for ci in self.probeCells:
                r = {"frame": record.frame, "time": t, "ego": ego, "regionId": int(ci),
                     "x": float(g.cx[ci]), "y": float(g.cy[ci]),
                     "p01": float(np.mean(self.om.pFreeToOcc)), "p10": float(np.mean(self.om.pOccToFree)),
                     "motionModel": self.motionModel}
                if fs is not None:
                    r.update({"previous": float(fs.previous[ci]), "predicted": float(fs.predicted[ci]),
                              "logLFree": float(fs.logLFree[ci]), "logLOcc": float(fs.logLOcc[ci]),
                              "posterior": float(fs.posterior[ci]), "entropy": float(fs.entropy[ci]),
                              "surprise": float(fs.surprise[ci]), "observed": bool(fs.observed[ci])})
                r["observations"] = ";".join(f"{s}:{int(views[s].codes[ci])}" for s in ids)
                r["bayesFull"] = float(fullPost[ci])
                out.probes.append(r)
        return out

    def run(self, records) -> list[FrameOutput]:
        return [self.step(r) for r in records]


def configLatency(timings: dict, config: str) -> float:
    return float(sum(timings.get(c, 0.0) for c in components[config]))
