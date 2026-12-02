"""Robustness experiments R1-R9 (R10 runtime scaling lives in benchmark.py).

All robustness runs use NEW seeds (disjoint from calibration/train/validation/test) and the
FROZEN calibration and decision layer selected on the main validation split; thresholds
are never re-tuned per condition. Each condition is simulated once; model variants of an
experiment (e.g. static vs motion-compensated HMM) are replays of the same traces.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from tcad.evaluation.calibration import CalibrationAccumulator
from tcad.evaluation.comparisons import evaluationRows, metricFn
from tcad.evaluation.statistics import clusterBootstrap
from tcad.experiments.ablations import applyDecision
from tcad.experiments.analysis import eventsTable
from tcad.experiments.sensitivity import transitionVariants, variantDict
from tcad.logging.experimentStore import loadRows
from tcad.models.tcad import DecisionLayer
from tcad.utils.config import setByPath
from tcad.utils.naming import makeRunId

robustnessConfigs = ["A0", "A2", "A3", "A4", "A5", "A5-LR"]


def experimentJobs(name: str, spec: dict, rob: dict, outDirectory: Path, decisionDirectory: Path, calibrationFile: Path,
                    warmup: int) -> list[dict]:
    families = spec.get("families", rob["families"])
    seeds = rob["seeds"]
    kind = spec["kind"]
    jobs = []
    if kind == "model":
        variants = transitionVariants(spec["values"])
        for family in families:
            for seed in seeds:
                jobs.append(_job(makeRunId(name, family, seed), family, seed, {}, {}, variants, outDirectory, decisionDirectory, calibrationFile,
                                 warmup, {"experiment": name, "value": "model-variants"}))
        return jobs
    variants = variantDict(spec.get("variants"))
    for val in spec["values"]:
        configOver, scenario = {}, {}
        if kind == "config":
            setByPath(configOver, spec["param"], val)
        else:
            scenario[spec["param"]] = val
        for family in families:
            for seed in seeds:
                vtag = str(val).replace(".", "p")
                jobs.append(_job(makeRunId(name, family, seed, vtag), family, seed, configOver, scenario, variants, outDirectory,
                                 decisionDirectory, calibrationFile, warmup, {"experiment": name, "value": str(val)}))
    return jobs


def _job(runId, family, seed, configOver, scenario, variants, outDirectory, decisionDirectory, calibrationFile, warmup, meta):
    return {"family": family, "seed": seed, "split": "robustness", "runId": runId, "outDirectory": str(outDirectory),
            "configOverrides": configOver, "scenarioParams": scenario, "variants": variants,
            "decisionDirectory": str(decisionDirectory), "calibrationFile": str(calibrationFile), "saveTrace": False,
            "warmup": warmup, "meta": meta}


def _ratesWithCi(rows: pd.DataFrame, config: str, numberOfBoot: int) -> dict:
    out = {}
    for m in ("auroc", "tpr", "fpr"):
        r = clusterBootstrap(rows, metricFn(config, m), "runId", numberOfBoot, 0.95, 7)
        out[m], out[f"{m}Lo"], out[f"{m}Hi"] = r["estimate"], r["ciLow"], r["ciHigh"]
    return out


def analyseExperiment(name: str, spec: dict, runDirectory: Path, decision: DecisionLayer, numberOfBoot: int = 300) -> pd.DataFrame:
    dirs = sorted(d for d in runDirectory.glob(f"{name}*") if (d / "DONE").exists())
    if not dirs:
        return pd.DataFrame()
    variants = [v for v, _ in (transitionVariants(spec["values"]) if spec["kind"] == "model" else variantDict(spec.get("variants")))]
    out = []
    for vname in variants:
        rows = loadRows([d / "model" / vname / "reportRows.csv" for d in dirs])
        if rows.empty:
            continue
        rows = evaluationRows(applyDecision(rows, decision))
        groups = rows.groupby("value") if spec["kind"] != "model" else [("model-variants", rows)]
        for val, g in groups:
            ev = eventsTable(g, ["A0", "A4", "A5"])
            for c in robustnessConfigs:
                rec = {"experiment": name, "param": spec.get("param", "hmm.transition"), "value": val, "variant": vname,
                       "config": c, "numberOfRuns": g["runId"].nunique(), "numberOfPositives": int(g["label"].sum()),
                       "numberOfNegatives": int((1 - g["label"]).sum()), **_ratesWithCi(g, c, numberOfBoot)}
                neg = g[g["label"] == 0]
                rec["fprBenignReporter"] = float(neg[neg["benignReporter"] == 1][f"{c}Flag"].mean()) \
                    if (neg["benignReporter"] == 1).any() else np.nan
                pos = g[g["label"] == 1]
                rec["tprObservable"] = float(pos[pos["observable"] == 1][f"{c}Flag"].mean()) if (pos["observable"] == 1).any() else np.nan
                rec["tprUnobservable"] = float(pos[pos["observable"] == 0][f"{c}Flag"].mean()) if (pos["observable"] == 0).any() else np.nan
                rec["abstainRate"] = float(g["abstain"].mean()) if "abstain" in g else np.nan
                if not ev.empty and c in ev["config"].values:
                    e = ev[ev["config"] == c]
                    rec["eventDetectionRate"] = float(e["detected"].mean())
                    rec["meanDelayS"] = float(e["delay"].mean())
                out.append(rec)
    return pd.DataFrame(out)


pairs = [("A0", "A2"), ("A0", "A3"), ("A2", "A4"), ("A0", "A5")]


def pairedExperiment(name: str, spec: dict, runDirectory: Path, decision: DecisionLayer, numberOfBoot: int = 300) -> pd.DataFrame:
    """Paired scenario-bootstrap differences (b - a) per condition value, same runs for both."""
    from tcad.evaluation.statistics import pairedBootstrapDifference
    dirs = sorted(d for d in runDirectory.glob(f"{name}*") if (d / "DONE").exists())
    variants = [v for v, _ in (transitionVariants(spec["values"]) if spec["kind"] == "model" else variantDict(spec.get("variants")))]
    out = []
    for vname in variants:
        rows = loadRows([d / "model" / vname / "reportRows.csv" for d in dirs])
        if rows.empty:
            continue
        rows = evaluationRows(applyDecision(rows, decision))
        groups = rows.groupby("value") if spec["kind"] != "model" else [("model-variants", rows)]
        for val, g in groups:
            for a, b in pairs:
                for m in ("auroc", "fpr", "tpr"):
                    if m == "auroc" and (g["label"].sum() == 0 or g["label"].sum() == len(g)):
                        continue
                    r = pairedBootstrapDifference(g, metricFn(a, m), metricFn(b, m), "runId", numberOfBoot)
                    better = r["diff"] < 0 if m == "fpr" else r["diff"] > 0
                    out.append({"experiment": name, "value": val, "variant": vname, "comparison": f"{b}-{a}", "metric": m,
                                "diff": r["diff"], "ciLow": r["ciLow"], "ciHigh": r["ciHigh"], "numberOfRuns": r["numberOfUnits"],
                                "direction": ("improves" if better else "worsens") if r["consistent"] else "inconclusive"})
    return pd.DataFrame(out)


def extraDiagnostics(name: str, runDirectory: Path, variants: list[str]) -> pd.DataFrame:
    """Per value: mean HMM entropy near egos, occupancy change latency, fused-posterior calibration."""
    out = []
    for d in sorted(x for x in runDirectory.glob(f"{name}*") if (x / "DONE").exists()):
        meta = json.loads((d / "runMetadata.json").read_text())
        for v in variants:
            vd = d / "model" / v
            if not vd.exists():
                continue
            rowsMeta = pd.read_csv(vd / "reportRows.csv", nrows=1) if (vd / "reportRows.csv").exists() else pd.DataFrame()
            val = rowsMeta["value"].iloc[0] if "value" in rowsMeta and len(rowsMeta) else "model-variants"
            ent = pd.read_csv(vd / "entropyTimeline.csv") if (vd / "entropyTimeline.csv").exists() else pd.DataFrame()
            em = json.loads((vd / "evaluationMeta.json").read_text())
            cal = json.loads((vd / "occupancyCalibration.json").read_text())
            rec = {"experiment": name, "value": str(val), "variant": v, "runId": d.name, "family": meta.get("family"),
                   "hmmEntropyMean": float(ent["hmmEntropyMean"].mean()) if len(ent) else np.nan,
                   "bayesEntropyMean": float(ent["bayesEntropyMean"].mean()) if len(ent) else np.nan,
                   "observedFraction": float(ent["observedFraction"].mean()) if len(ent) else np.nan,
                   "numberOfSourcesMean": float(ent["numberOfSources"].mean()) if len(ent) else np.nan,
                   "hmmChangeLagS": em["changeLatency"]["hmm"]["meanLagS"],
                   "bayesChangeLagS": em["changeLatency"]["bayes"]["meanLagS"]}
            for k in ("bayesCalibrated", "bayesNaive", "hmmCalibrated"):
                if k in cal:
                    m = CalibrationAccumulator.fromDict(cal[k]).metrics()
                    rec[f"{k}Nll"], rec[f"{k}Ece"], rec[f"{k}Brier"] = m["nll"], m["ece"], m["brier"]
            out.append(rec)
    return pd.DataFrame(out)
