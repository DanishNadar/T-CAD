"""Record a scenario headlessly, run CAD / CAD-HMM / T-CAD on the recorded trace and export
per-vehicle, per-entity and global diagnostics.

Usage:
    python scripts/runHeadless.py --scenario transientNoise --seed 42 [--duration 15] [--noFigures]
                                   [--runId NAME] [--set sensors.lidar.noiseScale=2.0]
Output: results/experiments/<runId>/ (trace.pkl.gz, experimentConfig.yaml, runMetadata.json,
        summary.json, vehicles/, entities/, global/)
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

import yaml  # noqa: E402

from tcad.evaluation.classification import auroc, confusion, rates  # noqa: E402
from tcad.experiments.runner import simulate  # noqa: E402
from tcad.logging.experimentStore import environmentInformation, saveRunConfig, saveTrace, writeJson  # noqa: E402
from tcad.utils.naming import camelJoin  # noqa: E402
from tcad.logging.modelLogger import logModelArtifacts  # noqa: E402
from tcad.logging.vehicleLogger import exportRun  # noqa: E402
from tcad.models.observationModel import loadObservationModel  # noqa: E402
from tcad.models.tcad import configurationIds, DecisionLayer  # noqa: E402
from tcad.simulation.scenarios import buildScenario, resolveFamily  # noqa: E402
from tcad.utils.config import configHash, loadConfig, setByPath  # noqa: E402


def parseSets(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        setByPath(out, k, yaml.safe_load(v))
    return out


def loadDecision(configuration):
    d = projectRoot / "results" / "ablations" / "decision" / "main"
    if (d / "thresholds.json").exists():
        return DecisionLayer.load(d)
    print("  note: no validation-selected thresholds found (run scripts/runAblations.py); using config defaults")
    return DecisionLayer.default(configuration)


def recordAndExport(scenario: str, seed: int, duration: float | None = None, runId: str | None = None,
                      overrides: dict | None = None, figures: bool = True, outBase: Path | None = None) -> Path:
    configuration = loadConfig(overrides=overrides or {})
    family = resolveFamily(scenario)
    params = {**configuration.get("scenarioDefaults", {}), "duration": duration or configuration["simulation"].get("duration", 15.0)}
    spec = buildScenario(family, seed, params)
    runId = runId or camelJoin(family, f"seed{seed}")
    rdir = (outBase or projectRoot / "results" / "experiments") / runId
    t0 = time.time()
    trace, eng = simulate(spec, configuration, runId=runId)
    rdir.mkdir(parents=True, exist_ok=True)
    saveTrace(trace, rdir / "trace.pkl.gz")
    saveRunConfig(eng.configuration, rdir)
    om = loadObservationModel(eng.configuration, projectRoot)
    dec = loadDecision(eng.configuration)
    logModelArtifacts(rdir, om, dec)
    print(f"  simulated {trace.numberOfFrames} frames in {time.time() - t0:.1f}s; exporting diagnostics ...")
    res = exportRun(trace, eng.grid, eng.roadMap, eng.configuration, om, dec, rdir, figures=figures)
    rows = res["rows"]
    r = rows[rows["warmup"] == 0] if "warmup" in rows else rows
    summary = {"runId": runId, "scenario": spec.scenarioId, "description": spec.description, "seed": seed,
            "configId": configHash(eng.configuration), "numberOfFrames": trace.numberOfFrames, "agents": trace.agentIds,
            "numberOfReportRows": len(rows), "numberOfPositiveRows": int(r["label"].sum()),
            "observationModel": om.source, "decisionThresholds": dec.source, "snapshots": len(res["snapshots"]),
            "perConfig": {}}
    for c in configurationIds:
        rr = rates(confusion(r["label"].astype(bool), r[f"{c}Flag"].astype(bool)))
        summary["perConfig"][c] = {"tpr": rr["tpr"], "fpr": rr["fpr"], "auroc": auroc(r["label"].astype(bool), r[f"{c}Score"]),
                                 "numberOfAlerts": int(r[f"{c}Flag"].sum())}
    writeJson(summary, rdir / "summary.json")
    writeJson({"runId": runId, "scenario": spec.toDict(), "seed": seed, "status": "ok",
                "environment": environmentInformation(), "wallTimeS": time.time() - t0}, rdir / "runMetadata.json")
    print(f"  done in {time.time() - t0:.1f}s -> {rdir}")
    return rdir


def main(argv=None):
    argumentParser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    argumentParser.add_argument("--scenario", default="contradictory", help="family name or demo letter A-H")
    argumentParser.add_argument("--seed", type=int, default=42)
    argumentParser.add_argument("--duration", type=float, default=None)
    argumentParser.add_argument("--runId", default=None)
    argumentParser.add_argument("--noFigures", action="store_true")
    argumentParser.add_argument("--set", action="append", default=[], help="config override, e.g. network.packetLoss=0.3")
    arguments = argumentParser.parse_args(argv)
    recordAndExport(arguments.scenario, arguments.seed, arguments.duration, arguments.runId, parseSets(arguments.set), not arguments.noFigures)


if __name__ == "__main__":
    main()
