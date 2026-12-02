import json

import numpy as np

from tcad.logging.eventLogger import EventLogger
from tcad.perception.occupancy import occupiedCode, unknownCode
from tcad.simulation.engine import SimulationEngine
from tcad.simulation.faultInjection import FaultSpec
from tcad.simulation.scenarios import buildScenario


def testEventLoggerJsonl(tmp_path):
    lg = EventLogger(tmp_path / "e.jsonl", {"runId": "r"})
    lg.log("x", time=1.0, value=np.float64(2.5))
    lg.close()
    rec = json.loads((tmp_path / "e.jsonl").read_text().strip())
    assert rec == {"runId": "r", "event": "x", "time": 1.0, "value": 2.5}


def testFabricationAltersMessageNotLocalPerception(configuration):
    spec = buildScenario("normal", 4, {"duration": 2.0})
    a = spec.cavIds[0]
    spec.faults = [FaultSpec("f", "fabricatedObject", a, 0.5, 2.0, {"ahead": 12.0, "lateral": 0.0})]
    eng = SimulationEngine(spec, configuration)
    for _ in range(10):
        rec, truth = eng.step()
    lab = truth.labels[a]
    assert lab.fabrication and lab.fabricatedCells.size > 10
    message = rec.newMessages[rec.vehicles[a].sentMessageId]
    local = rec.vehicles[a].perception.occupancy.codes
    changed = message.occupancy.codes != local
    assert changed.any()
    assert np.all(message.occupancy.codes[lab.fabricatedCells][message.occupancy.codes[lab.fabricatedCells] != unknownCode] == occupiedCode)
    # phantom is placed in genuinely free space
    assert not truth.groundTruthOccupied[lab.fabricatedCells].any() or truth.groundTruthOccupied[lab.fabricatedCells].mean() < 0.2


def testBenignGhostLabelledBenign(configuration):
    spec = buildScenario("normal", 4, {"duration": 2.0, "benignGhostRate": 0.0})
    a = spec.cavIds[0]
    spec.faults = [FaultSpec("g", "transientGhost", a, 0.5, 0.8, {"ahead": 10.0, "lateral": 0.0, "radius": 1.0})]
    eng = SimulationEngine(spec, configuration)
    labels = []
    for _ in range(10):
        rec, truth = eng.step()
        labels.append(truth.labels[a])
    active = [l for l in labels if l.faultTypes]
    assert active and all(l.benignFault and not l.fabrication for l in active)
