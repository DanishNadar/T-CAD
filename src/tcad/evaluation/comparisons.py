"""Metric tables with scenario-level bootstrap CIs and paired comparisons against CAD (A0)."""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from tcad.evaluation.classification import auprc, auroc, confusion, rates
from tcad.evaluation.statistics import clusterBootstrap, pairedBootstrapDifference, perSeedConsistency

thresholdMetrics = ["tpr", "fpr", "precision", "f1", "balancedAccuracy"]
rankMetrics = ["auroc", "auprc"]
allMetrics = thresholdMetrics + rankMetrics


def evaluationRows(rows: pd.DataFrame) -> pd.DataFrame:
    """Rows used for metrics: drop filter warm-up frames."""
    return rows[rows.get("warmup", 0) == 0] if "warmup" in rows else rows


def frameLevel(rows: pd.DataFrame, configs: list[str]) -> pd.DataFrame:
    """Aggregate report rows to (run, frame, ego): positive if any used report is fabricated."""
    agg = {"label": "max", "seed": "first", "family": "first"}
    for c in configs:
        agg[f"{c}Score"] = "max"
        agg[f"{c}Flag"] = "max"
    keep = [k for k in agg if k in rows.columns]
    return rows.groupby(["runId", "frame", "ego"], as_index=False).agg({k: agg[k] for k in keep})


def metricFn(config: str, metric: str) -> Callable[[pd.DataFrame], float]:
    score, flag = f"{config}Score", f"{config}Flag"

    def f(dataFrame: pd.DataFrame) -> float:
        y = np.asarray(dataFrame["label"]).astype(bool)
        if metric == "auroc":
            return auroc(y, np.asarray(dataFrame[score]))
        if metric == "auprc":
            return auprc(y, np.asarray(dataFrame[score]))
        if metric == "tprAt5fpr":       # ROC operating point (ranking summary, not a deployed threshold)
            sc = np.asarray(dataFrame[score])
            neg = np.sort(sc[~y])
            if neg.size == 0 or y.sum() == 0:
                return float("nan")
            thr = neg[min(int(np.ceil(0.95 * neg.size)), neg.size - 1)]
            return float(np.mean(sc[y] > thr))
        return rates(confusion(y, np.asarray(dataFrame[flag]).astype(bool)))[metric]
    return f


def configTable(rows: pd.DataFrame, configs: list[str], level: str, metrics=allMetrics, numberOfBoot: int = 1000,
                 seed: int = 7) -> pd.DataFrame:
    out = []
    for c in configs:
        if f"{c}Score" not in rows or rows[f"{c}Score"].isna().all():
            continue
        for m in metrics:
            r = clusterBootstrap(rows, metricFn(c, m), "runId", numberOfBoot, 0.95, seed)
            out.append({"level": level, "config": c, "metric": m, **r, "numberOfRows": len(rows),
                        "numberOfPositives": int(rows["label"].sum()), "numberOfNegatives": int((1 - rows["label"]).sum())})
    return pd.DataFrame(out)


def pairedTable(rows: pd.DataFrame, base: str, others: list[str], level: str, metrics=allMetrics,
                 numberOfBoot: int = 1000, seed: int = 7) -> pd.DataFrame:
    out = []
    for c in others:
        if f"{c}Score" not in rows or rows[f"{c}Score"].isna().all():
            continue
        for m in metrics:
            r = pairedBootstrapDifference(rows, metricFn(base, m), metricFn(c, m), "runId", numberOfBoot, 0.95, seed)
            cons = perSeedConsistency(rows, metricFn(base, m), metricFn(c, m), "seed")
            # for FPR lower is better: report direction explicitly
            better = (r["diff"] < 0) if m == "fpr" else (r["diff"] > 0)
            out.append({"level": level, "base": base, "config": c, "metric": m, **r,
                        "direction": "improves" if (r["consistent"] and better) else
                                     ("worsens" if r["consistent"] else "inconclusive"),
                        "seedsBBetter": cons["bBetter"], "seedsTotal": cons["n"]})
    return pd.DataFrame(out)


def byGroupTable(rows: pd.DataFrame, configs: list[str], group: str, metrics=("tpr", "fpr", "auroc")) -> pd.DataFrame:
    out = []
    for gval, g in rows.groupby(group):
        for c in configs:
            if f"{c}Score" not in g:
                continue
            for m in metrics:
                out.append({group: gval, "config": c, "metric": m, "value": metricFn(c, m)(g),
                            "numberOfPositives": int(g["label"].sum()), "numberOfNegatives": int((1 - g["label"]).sum()),
                            "numberOfRuns": g["runId"].nunique()})
    return pd.DataFrame(out)


def falseAlarmBreakdown(rows: pd.DataFrame, configs: list[str]) -> pd.DataFrame:
    """FPR on negatives split by benign condition (clean / benign reporter fault / benign ego fault)."""
    neg = rows[rows["label"] == 0]
    cond = np.where(neg["benignReporter"] == 1, "benignFaultReporter",
                    np.where(neg["benignEgo"] == 1, "benignFaultEgo", "clean"))
    out = []
    for cname in ("clean", "benignFaultReporter", "benignFaultEgo"):
        g = neg[cond == cname]
        for c in configs:
            if len(g) and f"{c}Flag" in g:
                out.append({"condition": cname, "config": c, "fpr": float(g[f"{c}Flag"].mean()), "numberOfNegatives": len(g),
                            "numberOfRuns": g["runId"].nunique()})
    return pd.DataFrame(out)
