"""Ablation study A0-A5 with leakage-free calibration, training, validation and test.

Stages (each split is a disjoint set of seeded scenarios):
  1. calibration split  -> observation model, prior, transitions, rho (sensors/calibration.py)
  2. train split        -> logistic-regression decision layer (A5-LR)
  3. validation split   -> every threshold (A0..A4 at target FPR, strong-CAD, A5 rule, A5-LR)
  4. test split         -> all reported metrics; thresholds/models are frozen before this
Scores never depend on thresholds (thresholds only gate flags), so each split is
simulated and scored once; flags are (re)applied offline with the frozen DecisionLayer.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from tcad.evaluation.classification import confusion, rates, thresholdAtFpr
from tcad.experiments.registry import splitSeeds
from tcad.experiments.runner import simulate
from tcad.logging.experimentStore import loadRows, writeJson
from tcad.models.tcad import lrFeatures, DecisionLayer, lrFeatureVector
from tcad.sensors.calibration import CalibrationAccumulator
from tcad.simulation.scenarios import buildScenario
from tcad.utils.config import loadConfig
from tcad.utils.naming import makeRunId


# ------------------------------------------------------------------------------- calibration
def _calibrationWorker(arguments):
    family, seed, overrides = arguments
    configuration = loadConfig(overrides=overrides)
    params = {**configuration.get("scenarioDefaults", {}), "duration": configuration["experiments"].get("duration", 15.0)}
    spec = buildScenario(family, seed, params)
    trace, eng = simulate(spec, configuration, runId=makeRunId("calibration", family, seed), keepPolygons=False)
    om = configuration.get("observationModel", {})
    acc = CalibrationAccumulator(eng.grid, om.get("distanceBins", [0, 10, 20, 30, 40, 50.5]),
                                 float(configuration["sensors"]["lidar"].get("maxRange", 50.0)))
    acc.addTrace(trace, configuration.get("cad", {}).get("synchronization", {}))
    return acc


def runCalibration(configuration: dict, outFile: Path, workers: int = 1, overrides: dict | None = None):
    jobs = [(family, seed, overrides or {}) for family, seed in splitSeeds(configuration, "calibration")]
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(min(workers, len(jobs))) as pool:
            accs = pool.map(_calibrationWorker, jobs)
    else:
        accs = [_calibrationWorker(j) for j in jobs]
    total = accs[0]
    for a in accs[1:]:
        total.counts += a.counts
        total.countsOwn += a.countsOwn
        total.flip += a.flip
        total.numberOfInRange += a.numberOfInRange
        total.numberOfOccInRange += a.numberOfOccInRange
        total.pairN += a.pairN
        total.pairS += a.pairS
        total.pairSs += a.pairSs
        total.pairSp += a.pairSp
        total.numberOfFrames += a.numberOfFrames
        total.runs += a.runs
    omConfig = configuration.get("observationModel", {})
    model = total.build(float(omConfig.get("laplaceAlpha", 1.0)), omConfig.get("unknownPolicy", "uninformative"),
                        float(configuration.get("bayesianFusion", {}).get("maxAbsLlr", 8.0)))
    model.save(outFile)
    return model


# ------------------------------------------------------------------------------- decision layer
def _usable(rows: pd.DataFrame) -> pd.DataFrame:
    return rows[rows["warmup"] == 0] if "warmup" in rows else rows


def fitDecisionLayer(trainRows: pd.DataFrame, validationRows: pd.DataFrame, configuration: dict) -> DecisionLayer:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    ex = configuration["experiments"]
    target = float(ex.get("targetFpr", 0.05))
    strongFpr = float(ex.get("strongCadFpr", 0.01))
    tr, va = _usable(trainRows), _usable(validationRows)
    yv = va["label"].to_numpy().astype(bool)
    thresholds = {c: thresholdAtFpr(yv, va[f"{c}Score"].to_numpy(), target) for c in ("A0", "A1", "A2", "A3", "A4")}
    strong = thresholdAtFpr(yv, va["A0Score"].to_numpy(), strongFpr)
    minOverlap = int(configuration.get("cad", {}).get("minOverlapCells", 20))
    abstain = va["overlapCells"].to_numpy() < minOverlap
    strongFlag = va["A0Score"].to_numpy() >= strong

    def pick(score: np.ndarray) -> float:
        """Smallest threshold such that (strong CAD OR (score >= thr AND not abstain)) has FPR <= target."""
        neg = ~yv
        cands = np.unique(np.quantile(score[neg], np.linspace(0.5, 1.0, 401)))
        for thr in cands:
            flag = strongFlag | ((score >= thr) & ~abstain)
            if np.mean(flag[neg]) <= target:
                return float(thr)
        return float(np.nextafter(score.max(), np.inf))

    tau4 = pick(va["A4Score"].to_numpy() / 1.0)
    # A5 rule score = max(A0/strong, A4/tau4) -> flag when >= 1
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=float(configuration.get("tcad", {}).get("logistic", {}).get("C", 1.0)),
                                                             class_weight=configuration.get("tcad", {}).get("logistic", {}).get("classWeight", "balanced"),
                                                             max_iter=2000))
    trainingFeatures = np.stack([lrFeatureVector(r) for r in tr.to_dict("records")])
    clf.fit(trainingFeatures, tr["label"].to_numpy().astype(int))
    validationFeatures = np.stack([lrFeatureVector(r) for r in va.to_dict("records")])
    pVa = clf.predict_proba(validationFeatures)[:, 1]
    lrTau = pick(pVa)
    coefs = dict(zip(lrFeatures, clf[-1].coef_[0].tolist()))
    meta = {"targetFpr": target, "strongCadFpr": strongFpr, "numberOfTrainRows": len(tr), "numberOfValidationRows": len(va),
            "trainRuns": sorted(tr["runId"].unique().tolist()), "validationRuns": sorted(va["runId"].unique().tolist()),
            "trainPos": int(tr["label"].sum()), "validationPos": int(va["label"].sum()), "lrCoefficients": coefs,
            "lrIntercept": float(clf[-1].intercept_[0]),
            "selection": "thresholds chosen on validation rows only (FPR <= target); LR fit on train rows only"}
    return DecisionLayer(thresholds, strong, tau4, clf, lrTau, minOverlap, "validation", meta)


def applyDecision(rows: pd.DataFrame, decision: DecisionLayer) -> pd.DataFrame:
    records = [decision.apply(dict(r)) for r in rows.to_dict("records")]
    return pd.DataFrame(records)


def loadSplitRows(experimentDirectory: Path, split: str, variant: str = "main") -> pd.DataFrame:
    paths = sorted(experimentDirectory.glob(f"{split}*/model/{variant}/reportRows.csv"))
    return loadRows(paths)


def runStatus(experimentDirectory: Path, split: str) -> pd.DataFrame:
    out = []
    for d in sorted(experimentDirectory.glob(f"{split}*")):
        st = "ok" if (d / "DONE").exists() else ("failed" if (d / "FAILED.json").exists() else "incomplete")
        out.append({"runId": d.name, "split": split, "status": st,
                    "error": (d / "FAILED.json").read_text()[:400] if st == "failed" else ""})
    return pd.DataFrame(out)


def summarizeThresholdTable(decision: DecisionLayer) -> pd.DataFrame:
    rows = [{"config": c, "threshold": t, "unit": "m^2"} for c, t in decision.thresholds.items()]
    rows += [{"config": "A5 strong-CAD", "threshold": decision.strongCad, "unit": "m^2"},
             {"config": "A5 rule tau4", "threshold": decision.ruleTau4, "unit": "m^2"},
             {"config": "A5-LR", "threshold": decision.lrTau, "unit": "probability"}]
    return pd.DataFrame(rows)


def quickRates(rows: pd.DataFrame, config: str) -> dict:
    r = _usable(rows)
    return rates(confusion(r["label"].astype(bool), r[f"{config}Flag"].astype(bool)))


def saveDecisionSummary(decision: DecisionLayer, path: Path) -> None:
    writeJson({"thresholds": decision.thresholds, "strongCad": decision.strongCad, "ruleTau4": decision.ruleTau4,
                "lrTau": decision.lrTau, "meta": decision.meta}, path)
