"""Record-once / replay-many experiment runner.

1. ``simulate`` runs the seeded scenario ONCE and returns a ``Trace`` (all sensor
   observations, local perception results, V2V messages, ground truth, labels).
2. ``evaluateTrace`` replays that same trace into a ``TCADPipeline`` (one per model
   variant). Every ablation configuration A0-A5 is scored from the identical aligned
   observations inside one pipeline pass, so no configuration ever sees different
   random sensor data. Model variants (e.g. static vs motion-compensated HMM) are extra
   replays of the same trace.
3. ``RunEvaluator`` is the only place where model outputs meet ground truth: it attaches
   labels to report rows and accumulates region-level, calibration and temporal metrics.
"""
from __future__ import annotations

import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

from tcad.evaluation.calibration import CalibrationAccumulator
from tcad.evaluation.classification import numberOfHistBins, scoreToBin
from tcad.evaluation.temporal import ChangeLatencyTracker
from tcad.logging.experimentStore import (environmentInformation, saveFrame, saveRunConfig, saveTrace, writeJson)
from tcad.models.observationModel import ObservationModel, loadObservationModel
from tcad.models.tcad import configurationIds, DecisionLayer, TCADPipeline, configLatency
from tcad.perception.occupancy import freeCode, occupiedCode, unknownCode
from tcad.simulation.engine import SimulationEngine
from tcad.simulation.faultInjection import fabricationTypes
from tcad.simulation.scenarios import ScenarioSpec, buildScenario
from tcad.utils.config import projectRoot, deepMerge, loadConfig
from tcad.utils.validation import binaryEntropy
from tcad.utils.naming import camelJoin

scoreConfigs = ["A0", "A1", "A2", "A3", "A4"]


@dataclass
class ModelVariant:
    name: str = "main"
    overrides: dict = field(default_factory=dict)     # model-side config overrides only


def simulate(spec: ScenarioSpec, configuration: dict, runId: str | None = None, keepPolygons: bool = True):
    eng = SimulationEngine(spec, configuration, runId=runId, keepPolygons=keepPolygons)
    t0 = time.perf_counter()
    trace = eng.run()
    trace.metadata["simulationWallS"] = time.perf_counter() - t0
    return trace, eng


def probeCellsFor(trace, grid, maxProbes: int = 12) -> np.ndarray:
    """Diagnostic regions: fault locations + a few fixed lane cells (no model influence)."""
    points = []
    for fid, r in sorted(trace.metadata.get("resolvedFaults", {}).items()):
        if "x" in r:
            points.append((r["x"], r["y"]))
    for xy in [(0.0, 0.0), (-1.75, -15.0), (15.0, -1.75), (1.75, 15.0), (-15.0, 1.75), (-30.0, -5.25), (30.0, 5.25)]:
        points.append(xy)
    index = grid.worldToIndex(np.array([p[0] for p in points]), np.array([p[1] for p in points]))
    return np.unique(index[index >= 0])[:maxProbes]


class RunEvaluator:
    def __init__(self, trace, grid, meta: dict, warmupFrames: int = 0):
        self.trace = trace
        self.grid = grid
        self.meta = meta
        self.warmup = warmupFrames
        self.labelsByFrame: dict[int, dict] = {}
        self.rows: list[dict] = []
        z = lambda: np.zeros(numberOfHistBins, dtype=np.int64)
        self.regionHist = {c: {"errorPos": z(), "errorNeg": z(), "fabricationPos": z(), "fabricationNeg": z()} for c in scoreConfigs}
        self.calib = {k: CalibrationAccumulator() for k in ("bayesCalibrated", "bayesNominal", "bayesNaive",
                                                             "hmmCalibrated", "singleEgo")}
        self.latency = {}
        self.timingRows: list[dict] = []
        self.entropyRows: list[dict] = []
        self.probes: list[dict] = []
        self.memoryBytes = 0

    def update(self, out, rec, truth) -> None:
        g = self.grid
        self.labelsByFrame[rec.frame] = truth.labels
        gt = truth.groundTruthOccupied
        observedBy = {a: vf.perception.occupancy.codes != unknownCode for a, vf in rec.vehicles.items()}
        for ego, eo in out.egos.items():
            for row in eo.rows:
                lab = self.labelsByFrame.get(row["messageFrame"], {}).get(row["reporter"])
                fab = bool(lab.fabrication) if lab else False
                fabricationIds = [f for f, tp in zip(lab.faultIds, lab.faultTypes) if tp in fabricationTypes] if lab else []
                benIds = [f for f, tp in zip(lab.faultIds, lab.faultTypes) if tp not in fabricationTypes] if lab else []
                egoLab = truth.labels.get(ego)
                obs = False
                if fab and lab.fabricatedCells is not None and lab.fabricatedCells.size:
                    cells = lab.fabricatedCells
                    seen = np.zeros(cells.size, bool)
                    for a, m in observedBy.items():
                        if a != row["reporter"]:
                            seen |= m[cells]
                    obs = int(seen.sum()) >= 4
                row.update(self.meta)
                row.update({"label": int(fab), "fabricationFaultIds": ";".join(fabricationIds), "benignFaultIds": ";".join(benIds),
                            "benignReporter": int(bool(lab.benignFault) if lab else False),
                            "benignEgo": int(bool(egoLab.benignFault) if egoLab else False),
                            "reporterFaultTypes": ";".join(lab.faultTypes) if lab else "",
                            "observable": int(obs), "warmup": int(rec.frame < self.warmup)})
                self.rows.append(row)
            # region level
            for j, scores in eo.cellScores.items():
                codes = eo.claims[j]
                claimed = codes != unknownCode
                wrong = ((codes == occupiedCode) & ~gt) | ((codes == freeCode) & gt)
                lab = self.labelsByFrame.get(next(r["messageFrame"] for r in eo.rows if r["reporter"] == j), {}).get(j)
                fabm = np.zeros(g.numberOfCells, bool)
                if lab is not None and lab.fabricatedCells is not None and lab.fabrication:
                    fabm[lab.fabricatedCells] = True
                for c in scoreConfigs:
                    b = scoreToBin(scores[c][claimed])
                    w, f = wrong[claimed], fabm[claimed]
                    h = self.regionHist[c]
                    h["errorPos"] += np.bincount(b[w], minlength=numberOfHistBins)
                    h["errorNeg"] += np.bincount(b[~w], minlength=numberOfHistBins)
                    h["fabricationPos"] += np.bincount(b[f], minlength=numberOfHistBins)
                    h["fabricationNeg"] += np.bincount(b[~f], minlength=numberOfHistBins)
            # occupancy posterior quality on cells observed by >= 1 source
            fz = eo.fused
            if fz:
                m = fz["numberOfObs"] > 0
                y = gt[m].astype(float)
                self.calib["bayesCalibrated"].update(fz["bayesFull"][m], y)
                self.calib["hmmCalibrated"].update(fz["hmmFull"][m], y)
                if "bayesNominal" in fz:
                    self.calib["bayesNominal"].update(fz["bayesNominal"][m], y)
                    self.calib["bayesNaive"].update(fz["bayesNaive"][m], y)
                me = fz["egoObserved"]
                self.calib["singleEgo"].update(fz["egoSingle"][me], gt[me].astype(float))
                for est in ("bayes", "hmm"):
                    key = (ego, est)
                    if key not in self.latency:
                        self.latency[key] = ChangeLatencyTracker(g.numberOfCells)
                    p = fz["bayesFull"] if est == "bayes" else fz["hmmFull"]
                    self.latency[key].update(rec.time, gt, p >= 0.5, m)
                pose = rec.vehicles[ego].perception.estimatedPose
                near = np.hypot(g.cx - pose.x, g.cy - pose.y) <= 50.0
                self.entropyRows.append({"frame": rec.frame, "time": rec.time, "ego": ego, "numberOfSources": len(eo.sources),
                                          "hmmEntropyMean": float(binaryEntropy(fz["hmmFull"][near]).mean()),
                                          "bayesEntropyMean": float(binaryEntropy(fz["bayesFull"][near]).mean()),
                                          "observedFraction": float(m[near].mean()), **self.meta})
            tRow = {"frame": rec.frame, "ego": ego, **{f"latency{c}Ms": configLatency(eo.timings, c) * 1e3 for c in configurationIds},
                     **{camelJoin("time", k, "ms"): v * 1e3 for k, v in eo.timings.items()}, "numberOfSources": len(eo.sources),
                     "stateBytes": eo.memoryBytes}
            self.timingRows.append(tRow)
            self.memoryBytes = max(self.memoryBytes, eo.memoryBytes)
            for p in eo.probes:
                self.probes.append({**p, "groundTruthOccupied": bool(gt[p["regionId"]]), **self.meta})

    def finalize(self) -> dict:
        lat = {}
        for est in ("bayes", "hmm"):
            trackers = [t for (e, k), t in self.latency.items() if k == est]
            lags = np.concatenate([np.asarray(t.lags) for t in trackers]) if trackers else np.zeros(0)
            cens = sum(t.censored for t in trackers)
            lat[est] = {"numberOfCaught": int(lags.size), "numberOfCensored": int(cens),
                        "meanLagS": float(lags.mean()) if lags.size else np.nan,
                        "medianLagS": float(np.median(lags)) if lags.size else np.nan,
                        "p95LagS": float(np.percentile(lags, 95)) if lags.size else np.nan}
        return {"rows": pd.DataFrame(self.rows), "regionHist": self.regionHist,
                "calibration": {k: v.toDict() for k, v in self.calib.items()}, "changeLatency": lat,
                "timings": pd.DataFrame(self.timingRows), "entropy": pd.DataFrame(self.entropyRows),
                "probes": pd.DataFrame(self.probes), "stateBytes": self.memoryBytes}


def evaluateTrace(trace, grid, configuration: dict, obsModel: ObservationModel, decision: DecisionLayer | None,
                   meta: dict, nominalModel: ObservationModel | None = None, warmupFrames: int = 0,
                   keepOutputs: bool = False):
    pipe = TCADPipeline(grid, configuration, obsModel, decision, dt=float(configuration["simulation"].get("dt", 0.1)),
                        collectCellScores=True, collectFused=True, probeCells=probeCellsFor(trace, grid),
                        nominalModel=nominalModel, keepGrids=keepOutputs)
    ev = RunEvaluator(trace, grid, meta, warmupFrames)
    outputs = []
    t0 = time.perf_counter()
    for rec, truth in zip(trace.frames, trace.truths):
        out = pipe.step(rec)
        ev.update(out, rec, truth)
        if keepOutputs:
            outputs.append(out)
    res = ev.finalize()
    res["modelWallS"] = time.perf_counter() - t0
    res["rssMb"] = psutil.Process().memory_info().rss / 2 ** 20
    if keepOutputs:
        res["outputs"] = outputs
    return res


def saveEvaluation(res: dict, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    saveFrame(res["rows"], directory / "reportRows.csv")
    saveFrame(res["timings"], directory / "timings.csv")
    saveFrame(res["entropy"], directory / "entropyTimeline.csv")
    saveFrame(res["probes"], directory / "hmmProbes.csv")
    writeJson({c: {k: v.tolist() for k, v in h.items()} for c, h in res["regionHist"].items()}, directory / "regionHist.json")
    writeJson(res["calibration"], directory / "occupancyCalibration.json")
    writeJson({"changeLatency": res["changeLatency"], "modelWallS": res["modelWallS"], "rssMb": res["rssMb"],
                "stateBytes": res["stateBytes"]}, directory / "evaluationMeta.json")


# ----------------------------------------------------------------------------- jobs
def runJob(job: dict) -> dict:
    """Simulate one seeded scenario once and evaluate every requested model variant on it.

    job keys: family, seed, split, scenarioParams, configOverrides, variants (list of
    (name, overrides)), outDirectory, saveTrace, decisionDirectory, calibrationFile, runId, warmup.
    Results are written incrementally; an existing complete result directory is skipped
    (resumable batches)."""
    outDirectory = Path(job["outDirectory"])
    runId = job["runId"]
    rdir = outDirectory / runId
    doneFlag = rdir / "DONE"
    if doneFlag.exists() and not job.get("force", False):
        return {"runId": runId, "status": "skippedExisting"}
    status = {"runId": runId, "family": job["family"], "seed": job["seed"], "split": job["split"]}
    try:
        configuration = loadConfig(overrides=job.get("configOverrides", {}))
        params = {**configuration.get("scenarioDefaults", {}), "duration": configuration.get("experiments", {}).get("duration", 15.0),
                  **job.get("scenarioParams", {})}
        spec = buildScenario(job["family"], job["seed"], params)
        trace, eng = simulate(spec, configuration, runId=runId, keepPolygons=bool(job.get("saveTrace", False)))
        rdir.mkdir(parents=True, exist_ok=True)
        saveRunConfig(eng.configuration, rdir)
        if job.get("saveTrace"):
            saveTrace(trace, rdir / "trace.pkl.gz")
        meta = {"runId": runId, "scenarioId": spec.scenarioId, "family": spec.family, "seed": spec.seed,
                "split": job["split"], **job.get("meta", {})}
        nominal = ObservationModel.nominal(configuration)
        summaries = {}
        for vname, vover in job.get("variants", [("main", {})]):
            vcfg = deepMerge(eng.configuration, vover)
            if job.get("calibrationFile"):
                vcfg = deepMerge(vcfg, {"observationModel": {"calibrationFile": job["calibrationFile"]}})
            om = loadObservationModel(vcfg, projectRoot)
            decision = DecisionLayer.load(job["decisionDirectory"]) if job.get("decisionDirectory") and \
                (Path(job["decisionDirectory"]) / "thresholds.json").exists() else DecisionLayer.default(vcfg)
            res = evaluateTrace(trace, eng.grid, vcfg, om, decision, {**meta, "variant": vname}, nominal,
                                 int(job.get("warmup", 5)))
            saveEvaluation(res, rdir / "model" / vname)
            summaries[vname] = {"numberOfRows": len(res["rows"]), "modelWallS": res["modelWallS"],
                                "obsModel": om.source, "decision": decision.source}
        writeJson({**status, "status": "ok", "scenario": spec.toDict(), "variants": summaries,
                    "simulationWallS": trace.metadata.get("simulationWallS"), "numberOfFrames": trace.numberOfFrames,
                    "environment": environmentInformation()}, rdir / "runMetadata.json")
        doneFlag.write_text("ok")
        status["status"] = "ok"
    except Exception as exc:  # record failures, never silently drop them
        status["status"] = "failed"
        status["error"] = f"{type(exc).__name__}: {exc}"
        status["traceback"] = traceback.format_exc()
        rdir.mkdir(parents=True, exist_ok=True)
        writeJson(status, rdir / "FAILED.json")
    return status


def runJobs(jobs: list[dict], workers: int = 1, progress: bool = True) -> list[dict]:
    if workers <= 1 or len(jobs) <= 1:
        out = []
        for i, j in enumerate(jobs):
            out.append(runJob(j))
            if progress:
                print(f"  [{i + 1}/{len(jobs)}] {out[-1]['runId']}: {out[-1]['status']}", flush=True)
        return out
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    out = []
    with ctx.Pool(processes=workers) as pool:
        for i, r in enumerate(pool.imap_unordered(runJob, jobs)):
            out.append(r)
            if progress:
                print(f"  [{i + 1}/{len(jobs)}] {r['runId']}: {r['status']}", flush=True)
    return out
