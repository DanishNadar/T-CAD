"""Ground truth must never reach perception or anomaly-detection inference."""
import ast
import copy
from dataclasses import fields
from pathlib import Path

import numpy as np

sourceDirectory = Path(__file__).resolve().parents[2] / "src" / "tcad"
inferencePackages = ["perception", "models", "network"]
forbidden = ("tcad.simulation", "tcad.evaluation", "tcad.experiments", "tcad.sensors.visibility")


def _imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    mods = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.append(node.module)
    return mods


def testInferenceModulesDoNotImportGroundTruthSources():
    offenders = []
    for pkg in inferencePackages:
        for f in (sourceDirectory / pkg).glob("*.py"):
            for m in _imports(f):
                if m.startswith(forbidden):
                    offenders.append((f.name, m))
    assert not offenders, offenders


def testInferenceCodeNeverMentionsTruthObjects():
    for pkg in inferencePackages:
        for f in (sourceDirectory / pkg).glob("*.py"):
            src = f.read_text(encoding="utf-8")
            for token in ("FrameTruth", "GroundTruth", "groundTruthOccupied", "entityStates", "truePose"):
                assert token not in src, f"{f.name} references {token}"


def testFrameRecordHasNoGroundTruthFields():
    from tcad.simulation.observations import FrameRecord, VehicleFrame
    names = {f.name for f in fields(FrameRecord)} | {f.name for f in fields(VehicleFrame)}
    assert not names & {"groundTruthOccupied", "entityStates", "truePoses", "labels", "visibility", "sensorTruth"}


def testModelOutputsIndependentOfGroundTruth(smallTrace, configuration):
    """Replaying with *corrupted* ground truth must give identical model outputs."""
    from tcad.models.observationModel import ObservationModel
    from tcad.models.tcad import TCADPipeline
    trace, eng = smallTrace
    om = ObservationModel.nominal(configuration)
    rowsA = [r for o in TCADPipeline(eng.grid, configuration, om).run(trace.frames[:25]) for r in o.rows()]
    poisoned = copy.deepcopy(trace)
    rng = np.random.default_rng(0)
    for t in poisoned.truths:
        t.groundTruthOccupied = rng.random(t.groundTruthOccupied.size) < 0.5
        t.entityStates = []
    rowsB = [r for o in TCADPipeline(eng.grid, configuration, om).run(poisoned.frames[:25]) for r in o.rows()]
    assert len(rowsA) == len(rowsB) > 0
    for a, b in zip(rowsA, rowsB):
        assert a["A0Score"] == b["A0Score"] and a["A4Score"] == b["A4Score"]
