import json

import numpy as np
import pandas as pd

from tcad.experiments.runner import evaluateTrace, runJob
from tcad.models.observationModel import ObservationModel
from tcad.models.tcad import configurationIds, DecisionLayer


def testMultiVehicleSensingAndV2v(smallTrace):
    trace, eng = smallTrace
    assert len(trace.agentIds) >= 3
    delivered = sum(len(m) for fr in trace.frames for m in fr.inbox.values())
    assert delivered > 0
    events = {e["event"] for e in trace.networkLog}
    assert "sent" in events and ({"delivered", "late"} & events)
    # each vehicle keeps its own, different local map
    fr = trace.frames[10]
    maps = [v.perception.occupancy.codes for v in fr.vehicles.values()]
    assert not all(np.array_equal(maps[0], m) for m in maps[1:])


def testCadHmmTcadProcessingAndLabels(smallTrace, configuration):
    trace, eng = smallTrace
    om = ObservationModel.nominal(configuration)
    res = evaluateTrace(trace, eng.grid, configuration, om, DecisionLayer.default(configuration), {"runId": "t", "family": "contradictory",
                                                                               "seed": 11, "split": "test"},
                         ObservationModel.nominal(configuration), warmupFrames=5)
    rows = res["rows"]
    for c in configurationIds:
        assert f"{c}Score" in rows and f"{c}Flag" in rows
    assert rows["label"].sum() > 0 and (rows["label"] == 0).sum() > 0
    pos, neg = rows[rows["label"] == 1], rows[rows["label"] == 0]
    assert pos["A0Score"].mean() > neg["A0Score"].mean()
    assert np.isfinite(rows["temporalSurprise"]).all()
    cal = res["calibration"]["bayesCalibrated"]
    assert cal["n"] > 0
    assert set(res["regionHist"]) == {"A0", "A1", "A2", "A3", "A4"}


def testAblationJobRunsVariants(tmp_path):
    job = {"family": "transientNoise", "seed": 9, "split": "test", "runId": "itJob", "outDirectory": str(tmp_path),
           "scenarioParams": {"duration": 2.0}, "variants": [("main", {}), ("hmmStatic", {"hmm": {"motionModel": "static"}})],
           "saveTrace": True, "warmup": 2}
    st = runJob(job)
    assert st["status"] == "ok", st
    d = tmp_path / "itJob"
    assert (d / "DONE").exists() and (d / "trace.pkl.gz").exists()
    for v in ("main", "hmmStatic"):
        r = pd.read_csv(d / "model" / v / "reportRows.csv")
        assert len(r) > 0 and (r["variant"] == v).all()
    meta = json.loads((d / "runMetadata.json").read_text())
    assert meta["status"] == "ok"
    # identical traces -> configurations not using the HMM must agree across variants
    a = pd.read_csv(d / "model" / "main" / "reportRows.csv")
    b = pd.read_csv(d / "model" / "hmmStatic" / "reportRows.csv")
    assert np.allclose(a["A0Score"], b["A0Score"]) and np.allclose(a["A2Score"], b["A2Score"])


def testFailedJobIsRecorded(tmp_path):
    st = runJob({"family": "noSuchFamily", "seed": 1, "split": "test", "runId": "bad", "outDirectory": str(tmp_path)})
    assert st["status"] == "failed" and (tmp_path / "bad" / "FAILED.json").exists()


def testFigureGenerationDiagrams(tmp_path):
    from tcad.visualization.plotGenerator import FigureContext, fig01Architecture, fig06HmmDiagram
    ctx = FigureContext(tmp_path, ("png", "svg"))
    fig01Architecture(ctx)
    fig06HmmDiagram(ctx)
    assert (tmp_path / "fig01SystemArchitecture.png").exists() and (tmp_path / "fig01SystemArchitecture.svg").exists()
    assert {m["kind"] for m in ctx.manifest} <= {"architectural", "illustrative"}


def testPygameHeadlessRender(tmp_path, smallTrace):
    from tcad.logging.experimentStore import saveTrace
    from tcad.visualization.pygameRenderer import renderFramesHeadless
    from tcad.visualization.replay import ReplaySession
    trace, _ = smallTrace
    p = tmp_path / "trace.pkl.gz"
    saveTrace(trace, p)
    s = ReplaySession(p)
    n = renderFramesHeadless(s, range(0, 3), tmp_path / "frames", "cad")
    assert n == 3 and len(list((tmp_path / "frames").glob("frame*.png"))) == 3
