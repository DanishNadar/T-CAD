"""Run the full A0-A5 ablation study (calibration -> train -> validation -> test).

Usage:
    python scripts/runAblations.py --config configs/experiments.yaml [--workers 10] [--quick] [--force]
                                    [--skipSimulation] [--noVariants] [--bootstrap 1000]

--quick       1 seed per family per split (smoke run, results NOT for reporting)
--skipSimulation    reuse existing run directories and only redo fitting + analysis
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

projectRoot = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(projectRoot / "src"))

import pandas as pd  # noqa: E402

from tcad.experiments.ablations import (applyDecision, fitDecisionLayer, loadSplitRows, runCalibration,  # noqa: E402
                                        runStatus, summarizeThresholdTable)
from tcad.experiments.analysis import (benignEventsTable, changeLatency, eventsTable, fullAnalysis,  # noqa: E402
                                       latencyTable, occupancyCalibration, regionLevel, runDirectories, summarizeEvents)
from tcad.experiments.registry import ablations, defaultPaths, splitJobs  # noqa: E402
from tcad.experiments.runner import runJobs  # noqa: E402
from tcad.logging.experimentStore import writeJson  # noqa: E402
from tcad.utils.config import loadConfig  # noqa: E402


def main(argv=None):
    argumentParser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    argumentParser.add_argument("--config", action="append", default=[])
    argumentParser.add_argument("--workers", type=int, default=None)
    argumentParser.add_argument("--quick", action="store_true")
    argumentParser.add_argument("--force", action="store_true", help="re-simulate even if run directories exist")
    argumentParser.add_argument("--skipSimulation", action="store_true")
    argumentParser.add_argument("--noVariants", action="store_true")
    argumentParser.add_argument("--recalibrate", action="store_true")
    argumentParser.add_argument("--bootstrap", type=int, default=None)
    arguments = argumentParser.parse_args(argv)

    configuration = loadConfig(arguments.config)
    ex = configuration["experiments"]
    if arguments.quick:
        configuration = copy.deepcopy(configuration)
        for sp in ex["splits"].values():
            sp["seedsPerFamily"] = 1
    paths = defaultPaths()
    experimentDirectory, ablationDirectory = paths["experiments"], paths["ablations"]
    ablationDirectory.mkdir(parents=True, exist_ok=True)
    workers = arguments.workers or int(ex.get("workers", 1))
    numberOfBoot = arguments.bootstrap or int(ex.get("bootstrap", {}).get("numberOfResamples", 1000))
    calibrationFile = projectRoot / configuration["observationModel"]["calibrationFile"]
    tStart = time.time()

    # 1. calibration (calibration split only)
    if arguments.recalibrate or not calibrationFile.exists():
        print("[1/5] Calibrating observation model on the calibration split ...")
        runCalibration(configuration, calibrationFile, workers)
    else:
        print(f"[1/5] Using existing calibration {calibrationFile}")

    variants = [("main", {})]
    if not arguments.noVariants:
        variants += list(ex.get("testVariants", {}).items())
    saveSplits = ex.get("saveTraces", ["test"])

    # 2. simulate + score every split once (scores do not depend on thresholds)
    if not arguments.skipSimulation:
        for split in ("train", "validation", "test"):
            # model variants are replayed on the TEST traces only; they are compared with
            # threshold-free metrics (AUROC, AUPRC, ROC point TPR@FPR=5%)
            splitVariants = variants if split == "test" else [("main", {})]
            jobs = splitJobs(configuration, split, experimentDirectory, splitVariants, None, calibrationFile, split in saveSplits, arguments.force)
            print(f"[2/5] {split}: {len(jobs)} scenarios x {len(splitVariants)} model variants")
            res = runJobs(jobs, workers)
            failed = [r for r in res if r["status"] == "failed"]
            if failed:
                print(f"   !! {len(failed)} failed runs (recorded in FAILED.json)")

    status = pd.concat([runStatus(experimentDirectory, s) for s in ("train", "validation", "test")], ignore_index=True)
    status.to_csv(ablationDirectory / "runStatus.csv", index=False)
    status[status["status"] != "ok"].to_csv(projectRoot / "results" / "failures.csv", index=False)

    # 3-5. per variant: fit decision layer (train/val), freeze, apply to test, analyse
    allTables = {}
    for vname, _ in variants:
        te = loadSplitRows(experimentDirectory, "test", vname)
        if vname != "main":
            if te.empty:
                print(f"   variant {vname}: missing rows, skipped")
                continue
            from tcad.evaluation.comparisons import configTable, evaluationRows
            t = configTable(evaluationRows(te), ["A0", "A1", "A2", "A3", "A4"], "report",
                             metrics=["auroc", "auprc", "tprAt5fpr"], numberOfBoot=max(numberOfBoot // 2, 200))
            t.insert(0, "variant", vname)
            allTables[vname] = t
            te.to_csv(ablationDirectory / f"testRows{vname}.csv.gz", index=False, compression="gzip")
            continue
        tr = loadSplitRows(experimentDirectory, "train", vname)
        va = loadSplitRows(experimentDirectory, "validation", vname)
        if tr.empty or va.empty or te.empty:
            print(f"   variant {vname}: missing rows, skipped")
            continue
        print(f"[3/5] Fitting decision layer for variant '{vname}' (train {len(tr)} rows, validation {len(va)} rows)")
        dec = fitDecisionLayer(tr, va, configuration)
        vdir = ablationDirectory / "decision" / vname
        dec.save(vdir)
        summarizeThresholdTable(dec).to_csv(vdir / "thresholds.csv", index=False)
        te = applyDecision(te, dec)
        te.to_csv(ablationDirectory / f"testRows{vname}.csv.gz", index=False, compression="gzip")
        print(f"[4/5] Analysing test split ({te['runId'].nunique()} scenarios, {len(te)} report rows)")
        an = fullAnalysis(te, numberOfBoot=numberOfBoot)
        dirs = runDirectories(experimentDirectory, "test")
        an["region"] = regionLevel(dirs)
        an["occupancyCalibration"], reliability = occupancyCalibration(dirs)
        an["latency"] = latencyTable(dirs)
        an["changeLatency"] = changeLatency(dirs)
        ev = eventsTable(evaluationRowsSafe(te))
        an["events"] = ev
        an["eventsSummary"] = summarizeEvents(ev)
        bev = benignEventsTable(evaluationRowsSafe(te))
        an["benignEvents"] = bev
        if not bev.empty:
            an["benignEventsSummary"] = bev.groupby("config").agg(n_episodes=("falseAlarm", "size"),
                                                                    false_alarm_rate=("falseAlarm", "mean")).reset_index()
        for k, dataFrame in an.items():
            if isinstance(dataFrame, pd.DataFrame):
                dataFrame.to_csv(ablationDirectory / f"{k}.csv", index=False)
        writeJson(reliability, ablationDirectory / "reliability.json")
        from tcad.evaluation.comparisons import configTable as _ct
        t = _ct(evaluationRowsSafe(te), ["A0", "A1", "A2", "A3", "A4"], "report", metrics=["auroc", "auprc", "tprAt5fpr"],
                numberOfBoot=max(numberOfBoot // 2, 200))
        t.insert(0, "variant", "main")
        allTables["main"] = t
        # top-level result files
        an["report"].to_csv(projectRoot / "results" / "ablations.csv", index=False)
        pd.concat([an["pairedReport"], an["pairedFrame"]]).to_csv(projectRoot / "results" / "modelComparisons.csv", index=False)
        pd.concat([an["report"], an["frame"]]).to_csv(projectRoot / "results" / "confidenceIntervals.csv", index=False)
        an["occupancyCalibration"].to_csv(projectRoot / "results" / "calibrationMetrics.csv", index=False)
        an["latency"].to_csv(projectRoot / "results" / "latencyMetrics.csv", index=False)
        summary = an["report"].pivot_table(index="config", columns="metric", values="estimate").reset_index()
        summary.insert(1, "description", summary["config"].map(ablations))
        summary.to_csv(projectRoot / "results" / "summary.csv", index=False)
        writeJson({"numberOfTestScenarios": int(te["runId"].nunique()), "numberOfReportRows": int(len(te)),
                    "numberOfPositiveRows": int(te["label"].sum()), "positiveFraction": float(te["label"].mean()),
                    "thresholds": dec.thresholds, "strongCad": dec.strongCad, "ruleTau4": dec.ruleTau4,
                    "lrTau": dec.lrTau, "variants": [v for v, _ in variants],
                    "scenariosAttempted": int(len(status)), "scenariosOk": int((status["status"] == "ok").sum()),
                    "wallTimeS": time.time() - tStart}, ablationDirectory / "ablationSummary.json")
    if allTables:
        pd.concat(allTables.values(), ignore_index=True).to_csv(ablationDirectory / "variants.csv", index=False)
    print(f"[5/5] Done in {(time.time() - tStart) / 60:.1f} min. Tables in {ablationDirectory}")


def evaluationRowsSafe(dataFrame):
    return dataFrame[dataFrame["warmup"] == 0] if "warmup" in dataFrame else dataFrame


if __name__ == "__main__":
    main()
