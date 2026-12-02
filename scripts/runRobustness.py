"""Run robustness experiments R1-R9 and the R10 runtime benchmark.

Requires the main ablation (scripts/runAblations.py) to have produced the frozen
calibration and validation-selected decision layer.

Usage:
    python scripts/runRobustness.py --config configs/experiments.yaml [--only R1SensorNoise,R7Correlation]
                                     [--workers 10] [--seeds 5000,5001,5002] [--skipSimulation] [--noRuntime]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

projectRoot = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(projectRoot / "src"))
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pandas as pd  # noqa: E402

from tcad.experiments.benchmark import runBenchmark  # noqa: E402
from tcad.experiments.robustness import (analyseExperiment, experimentJobs, extraDiagnostics,  # noqa: E402
                                        pairedExperiment)
from tcad.experiments.runner import runJobs  # noqa: E402
from tcad.experiments.sensitivity import transitionVariants, variantDict  # noqa: E402
from tcad.models.tcad import DecisionLayer  # noqa: E402
from tcad.utils.config import loadConfig  # noqa: E402


def main(argv=None):
    argumentParser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    argumentParser.add_argument("--config", action="append", default=[])
    argumentParser.add_argument("--only", default=None)
    argumentParser.add_argument("--workers", type=int, default=None)
    argumentParser.add_argument("--seeds", default=None)
    argumentParser.add_argument("--skipSimulation", action="store_true")
    argumentParser.add_argument("--noRuntime", action="store_true")
    argumentParser.add_argument("--bootstrap", type=int, default=300)
    arguments = argumentParser.parse_args(argv)
    configuration = loadConfig(arguments.config)
    rob = configuration["experiments"]["robustness"]
    if arguments.seeds:
        rob["seeds"] = [int(s) for s in arguments.seeds.split(",")]
    decDirectory = projectRoot / "results" / "ablations" / "decision" / "main"
    calib = projectRoot / configuration["observationModel"]["calibrationFile"]
    if not (decDirectory / "thresholds.json").exists() or not calib.exists():
        sys.exit("Frozen decision layer / calibration missing. Run first:\n  python scripts/runAblations.py")
    decision = DecisionLayer.load(decDirectory)
    outRoot = projectRoot / "results" / "robustness"
    runDirectory = outRoot / "runs"
    workers = arguments.workers or int(configuration["experiments"].get("workers", 1))
    exps = rob["experiments"]
    names = [n for n in (arguments.only.split(",") if arguments.only else list(exps)) if n in exps]
    t0 = time.time()
    allTables, allExtra = [], []
    for name in names:
        spec = exps[name]
        if not arguments.skipSimulation:
            jobs = experimentJobs(name, spec, rob, runDirectory, decDirectory, calib, configuration["experiments"].get("warmupFrames", 5))
            print(f"[{name}] {len(jobs)} simulations")
            res = runJobs(jobs, workers, progress=False)
            bad = [r for r in res if r["status"] == "failed"]
            print(f"   ok={sum(r['status'] in ('ok', 'skippedExisting') for r in res)} failed={len(bad)}")
        t = analyseExperiment(name, spec, runDirectory, decision, arguments.bootstrap)
        variants = [v for v, _ in (transitionVariants(spec["values"]) if spec["kind"] == "model" else variantDict(spec.get("variants")))]
        x = extraDiagnostics(name, runDirectory, variants)
        t.to_csv(outRoot / f"{name}.csv", index=False)
        pairedExperiment(name, spec, runDirectory, decision, arguments.bootstrap).to_csv(outRoot / f"{name}Paired.csv", index=False)
        x.to_csv(outRoot / f"{name}Diagnostics.csv", index=False)
        allTables.append(t)
        allExtra.append(x)
        print(f"   analysed -> results/robustness/{name}.csv ({time.time() - t0:.0f}s elapsed)")
    if allTables and not arguments.only:
        pd.concat(allTables, ignore_index=True).to_csv(projectRoot / "results" / "robustness.csv", index=False)
        pd.concat(allExtra, ignore_index=True).to_csv(outRoot / "diagnosticsAll.csv", index=False)
    if not arguments.noRuntime and (not arguments.only or "R10Runtime" in (arguments.only or "")):
        print("[R10Runtime] sequential runtime benchmark")
        rt = runBenchmark(configuration)
        rt.to_csv(outRoot / "R10Runtime.csv", index=False)
    print(f"Done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
