"""End-to-end workflow: scenario -> multi-vehicle simulation -> recorded observations -> occupancy maps
-> CAD -> CAD-HMM -> T-CAD -> real metrics -> per-entity logs -> figures -> deterministic replay."""
import numpy as np
import pandas as pd
import pytest

from tcad.evaluation.classification import auroc, confusion, rates
from tcad.logging.experimentStore import loadTrace, saveTrace
from tcad.logging.vehicleLogger import exportRun
from tcad.models.observationModel import ObservationModel
from tcad.models.tcad import DecisionLayer, TCADPipeline
from tcad.simulation.engine import SimulationEngine
from tcad.simulation.faultInjection import FaultSpec
from tcad.simulation.scenarios import buildScenario


@pytest.mark.slow
def testEndToEnd(tmp_path, configuration):
    # 1-2. scenario with several vehicles and a bounded synthetic contradictory report
    spec = buildScenario("contradictory", 21, {"duration": 5.0})
    spec.faults = [f for f in spec.faults if f.faultType != "fabricatedObject"]
    spec.faults.append(FaultSpec("fabricationE2e", "fabricatedObject", spec.cavIds[1], 1.5, 4.5, {"ahead": 12.0, "lateral": 0.0}))
    eng = SimulationEngine(spec, configuration, runId="e2e")
    trace = eng.run()
    assert trace.numberOfFrames == 50 and len(trace.agentIds) >= 3
    # 3. recorded sensor observations
    vf = trace.frames[20].vehicles[spec.cavIds[0]]
    assert vf.sensors.lidar.numberOfReturns > 0
    # 4. occupancy maps
    assert (vf.perception.occupancy.codes > 0).sum() > 1000
    # record + reload (replay input)
    saveTrace(trace, tmp_path / "trace.pkl.gz")
    reloaded = loadTrace(tmp_path / "trace.pkl.gz")
    # 5-7. CAD, CAD-HMM, T-CAD via export (which also writes all logs) on the reloaded trace
    om = ObservationModel.nominal(configuration)
    dec = DecisionLayer.default(configuration)
    res = exportRun(reloaded, eng.grid, eng.roadMap, configuration, om, dec, tmp_path / "run", maxSnapshots=2)
    rows = res["rows"]
    # 8. real evaluation metrics
    r = rows[rows["warmup"] == 0]
    y = r["label"].astype(bool)
    assert y.any() and (~y).any()
    m = rates(confusion(y, r["A5Flag"].astype(bool)))
    assert 0 <= m["fpr"] <= 1 and 0 <= m["tpr"] <= 1
    assert np.isfinite(auroc(y, r["A0Score"])) and np.isfinite(auroc(y, r["A4Score"]))
    # 9. entity logs
    for a in trace.agentIds:
        d = tmp_path / "run" / "vehicles" / a
        for fn in ("sensorObservations.csv", "occupancy.csv", "messages.csv", "cadScores.csv", "bayesianBeliefs.csv",
                   "hmmStates.csv", "tcadScores.csv", "trajectory.csv", "events.jsonl"):
            assert (d / fn).exists(), fn
        dataFrame = pd.read_csv(d / "cadScores.csv")
        assert {"runId", "scenarioId", "time", "frame", "ego", "reporter", "configId"} <= set(dataFrame.columns)
    entities = list((tmp_path / "run" / "entities").glob("*"))
    assert entities and (entities[0] / "observations.csv").exists()
    assert (tmp_path / "run" / "global" / "networkLog.csv").exists()
    # 10. figures
    figs = list((tmp_path / "run" / "vehicles" / trace.agentIds[0] / "figures").glob("*.png"))
    assert len(figs) >= 6
    # 11. deterministic replay of the same experiment
    pipe = TCADPipeline(eng.grid, configuration, om, dec)
    replay = pd.DataFrame([row for o in pipe.run(loadTrace(tmp_path / "trace.pkl.gz").frames) for row in o.rows()])
    for c in ("A0Score", "A2Score", "A3Score", "A4Score", "A5Score"):
        assert np.allclose(replay[c].to_numpy(), rows[c].to_numpy())
    # re-simulating with the same seed reproduces the state evolution
    trace2 = SimulationEngine(spec, configuration, runId="e2e").run()
    assert all(np.array_equal(a.vehicles[k].perception.occupancy.codes, b.vehicles[k].perception.occupancy.codes)
               for a, b in zip(trace.frames, trace2.frames) for k in a.vehicles)
