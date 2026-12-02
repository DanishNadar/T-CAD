"""Turn saved per-run outputs into result tables (all values computed from recorded data)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from tcad.evaluation.calibration import CalibrationAccumulator
from tcad.evaluation.classification import histAuprc, histAuroc
from tcad.evaluation.comparisons import (byGroupTable, configTable, evaluationRows, falseAlarmBreakdown, frameLevel,
                                         pairedTable)
from tcad.evaluation.temporal import eventMetrics
from tcad.models.tcad import configurationIds

scoreConfigs = ["A0", "A1", "A2", "A3", "A4"]


def runDirectories(experimentDirectory: Path, split: str) -> list[Path]:
    return sorted(d for d in experimentDirectory.glob(f"{split}*") if (d / "DONE").exists())


def regionLevel(dirs: list[Path], variant: str = "main") -> pd.DataFrame:
    tot = None
    for d in dirs:
        p = d / "model" / variant / "regionHist.json"
        if not p.exists():
            continue
        h = json.loads(p.read_text())
        if tot is None:
            tot = {c: {k: np.array(v) for k, v in h[c].items()} for c in h}
        else:
            for c in h:
                for k, v in h[c].items():
                    tot[c][k] += np.array(v)
    out = []
    if tot is None:
        return pd.DataFrame()
    for c in scoreConfigs:
        hc = tot[c]
        out.append({"config": c, "task": "erroneousClaim", "auroc": histAuroc(hc["errorPos"], hc["errorNeg"]),
                    "auprc": histAuprc(hc["errorPos"], hc["errorNeg"]), "numberOfPositivesCells": int(hc["errorPos"].sum()),
                    "numberOfNegativesCells": int(hc["errorNeg"].sum())})
        out.append({"config": c, "task": "fabricatedClaim", "auroc": histAuroc(hc["fabricationPos"], hc["fabricationNeg"]),
                    "auprc": histAuprc(hc["fabricationPos"], hc["fabricationNeg"]), "numberOfPositivesCells": int(hc["fabricationPos"].sum()),
                    "numberOfNegativesCells": int(hc["fabricationNeg"].sum())})
    return pd.DataFrame(out)


def occupancyCalibration(dirs: list[Path], variant: str = "main") -> tuple[pd.DataFrame, dict]:
    accs: dict[str, CalibrationAccumulator] = {}
    for d in dirs:
        p = d / "model" / variant / "occupancyCalibration.json"
        if not p.exists():
            continue
        for k, v in json.loads(p.read_text()).items():
            a = CalibrationAccumulator.fromDict(v)
            accs[k] = accs[k].merge(a) if k in accs else a
    rows = [{"model": k, **a.metrics()} for k, a in accs.items()]
    return pd.DataFrame(rows), {k: a.reliability() for k, a in accs.items()}


def latencyTable(dirs: list[Path], variant: str = "main") -> pd.DataFrame:
    frames = [pd.read_csv(d / "model" / variant / "timings.csv") for d in dirs
              if (d / "model" / variant / "timings.csv").exists()]
    if not frames:
        return pd.DataFrame()
    t = pd.concat(frames, ignore_index=True)
    out = []
    for c in configurationIds:
        col = f"latency{c}Ms"
        if col in t:
            v = t[col].to_numpy()
            out.append({"config": c, "meanMs": float(v.mean()), "p50Ms": float(np.percentile(v, 50)),
                        "p95Ms": float(np.percentile(v, 95)), "maxMs": float(v.max()), "numberOfEgoFrames": len(v),
                        "fractionUnder100ms": float(np.mean(v < 100.0)),
                        "stateBytesMax": int(t["stateBytes"].max()) if c not in ("A0", "A1", "A2") else 0})
    return pd.DataFrame(out)


def changeLatency(dirs: list[Path], variant: str = "main") -> pd.DataFrame:
    out = []
    for d in dirs:
        p = d / "model" / variant / "evaluationMeta.json"
        if p.exists():
            m = json.loads(p.read_text())
            for est, v in m["changeLatency"].items():
                out.append({"runId": d.name, "estimator": est, **v})
    return pd.DataFrame(out)


def eventsTable(rows: pd.DataFrame, configs=configurationIds) -> pd.DataFrame:
    frames = [eventMetrics(rows, c, "fabricationFaultIds") for c in configs if f"{c}Flag" in rows]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def benignEventsTable(rows: pd.DataFrame, configs=configurationIds) -> pd.DataFrame:
    neg = rows[(rows["label"] == 0)]
    frames = []
    for c in configs:
        e = eventMetrics(neg, c, "benignFaultIds")
        if not e.empty:
            e = e.rename(columns={"detected": "falseAlarm"})
            frames.append(e)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def summarizeEvents(ev: pd.DataFrame) -> pd.DataFrame:
    if ev.empty:
        return ev
    g = ev.groupby("config")
    return pd.DataFrame({"numberOfEpisodes": g.size(), "detectionRate": g["detected"].mean(),
                         "detectionRateObservable": ev[ev["observable"]].groupby("config")["detected"].mean(),
                         "meanDelayS": g["delay"].mean(), "medianDelayS": g["delay"].median()}).reset_index()


def fullAnalysis(rows: pd.DataFrame, numberOfBoot: int = 1000, seed: int = 7, configs=configurationIds) -> dict:
    r = evaluationRows(rows)
    fr = frameLevel(r, configs)
    return {
        "report": configTable(r, configs, "report", numberOfBoot=numberOfBoot, seed=seed),
        "frame": configTable(fr, configs, "frame", numberOfBoot=numberOfBoot, seed=seed),
        "pairedReport": pairedTable(r, "A0", [c for c in configs if c != "A0"], "report", numberOfBoot=numberOfBoot, seed=seed),
        "pairedFrame": pairedTable(fr, "A0", [c for c in configs if c != "A0"], "frame", numberOfBoot=numberOfBoot, seed=seed),
        "byFamily": byGroupTable(r, configs, "family"),
        "falseAlarms": falseAlarmBreakdown(r, configs),
    }
