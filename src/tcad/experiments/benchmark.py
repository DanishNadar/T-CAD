"""R10 runtime scaling benchmark.

Measures *model inference* latency per ego vehicle per frame for each configuration
(sum of the pipeline components that configuration needs) and the size of the temporal
filter state. This excludes sensing, perception and transmission; it is NOT an
end-to-end perception latency and says nothing about deployment on vehicle hardware.
The 100 ms LiDAR cycle (10 Hz) used in the original paper is shown only as a reference
line. Runs are executed sequentially (no parallel load) for cleaner timings.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import psutil

from tcad.experiments.runner import simulate
from tcad.models.observationModel import loadObservationModel
from tcad.models.tcad import configurationIds, DecisionLayer, TCADPipeline, configLatency
from tcad.simulation.scenarios import buildScenario
from tcad.utils.config import projectRoot, loadConfig


def benchOne(sweep: str, value, base: dict) -> dict:
    over, scenario = {}, {}
    if sweep == "numberOfCavs":
        scenario["numberOfCavs"] = int(value)
    elif sweep == "numberOfTraffic":
        scenario["numberOfTraffic"] = int(value)
    elif sweep == "gridResolution":
        over = {"simulation": {"grid": {"resolution": float(value)}}}
    elif sweep == "lidarRays":
        over = {"sensors": {"lidar": {"numberOfRays": int(value)}}}
    elif sweep == "updatePeriodFrames":
        over = {"network": {"updatePeriodFrames": int(value)}}
    configuration = loadConfig(overrides=over)
    params = {**configuration.get("scenarioDefaults", {}), "duration": float(base.get("duration", 5.0)), **scenario}
    spec = buildScenario(base.get("family", "normal"), int(base.get("seed", 6000)), params)
    t0 = time.perf_counter()
    trace, eng = simulate(spec, configuration, keepPolygons=False)
    simulationS = time.perf_counter() - t0
    om = loadObservationModel(configuration, projectRoot)
    pipe = TCADPipeline(eng.grid, configuration, om, DecisionLayer.default(configuration))
    lat = {c: [] for c in configurationIds}
    state = 0
    rss0 = psutil.Process().memory_info().rss
    for rec in trace.frames:
        out = pipe.step(rec)
        for eo in out.egos.values():
            for c in configurationIds:
                lat[c].append(configLatency(eo.timings, c) * 1e3)
            state = max(state, eo.memoryBytes)
    rss1 = psutil.Process().memory_info().rss
    numberOfDetection = np.mean([len(vf.perception.detections) for fr in trace.frames for vf in fr.vehicles.values()])
    rows = []
    for c in configurationIds:
        v = np.asarray(lat[c])
        rows.append({"sweep": sweep, "value": value, "config": c, "numberOfCells": eng.grid.numberOfCells,
                     "numberOfVehicles": len(eng.agents), "meanDetections": float(numberOfDetection), "meanMs": float(v.mean()),
                     "p50Ms": float(np.percentile(v, 50)), "p95Ms": float(np.percentile(v, 95)),
                     "stateMb": state / 2 ** 20 if c in ("A3", "A4", "A5", "A5-LR") else 0.0,
                     "rssDeltaMb": (rss1 - rss0) / 2 ** 20, "simulationS": simulationS, "numberOfEgoFrames": len(v)})
    return rows


def runBenchmark(configuration: dict, progress=print) -> pd.DataFrame:
    b = configuration["experiments"]["robustness"]["R10Runtime"]
    out = []
    for sweep, values in b["sweeps"].items():
        for v in values:
            progress(f"  R10 {sweep} = {v}")
            out += benchOne(sweep, v, b)
    return pd.DataFrame(out)
