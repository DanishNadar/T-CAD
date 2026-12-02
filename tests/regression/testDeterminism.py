"""Same scenario + seed => identical state evolution, observations and model outputs."""
import numpy as np

from tcad.models.observationModel import ObservationModel
from tcad.models.tcad import TCADPipeline
from tcad.simulation.engine import SimulationEngine
from tcad.simulation.scenarios import buildScenario


def _run(configuration, seed, frames=20):
    eng = SimulationEngine(buildScenario("transientNoise", seed, {"duration": 3.0}), configuration)
    return eng.run(frames), eng


def testTraceDeterminism(configuration):
    a, _ = _run(configuration, 5)
    b, _ = _run(configuration, 5)
    assert a.numberOfFrames == b.numberOfFrames
    for fa, fb, ta, tb in zip(a.frames, b.frames, a.truths, b.truths):
        for aid in fa.vehicles:
            assert np.array_equal(fa.vehicles[aid].perception.occupancy.codes, fb.vehicles[aid].perception.occupancy.codes)
            assert np.array_equal(fa.vehicles[aid].sensors.lidar.ranges, fb.vehicles[aid].sensors.lidar.ranges)
        assert fa.inbox == fb.inbox
        assert ta.entityStates == tb.entityStates
    import pandas as pd
    assert pd.DataFrame(a.networkLog).equals(pd.DataFrame(b.networkLog))


def testDifferentSeedDiffers(configuration):
    a, _ = _run(configuration, 5, 5)
    b, _ = _run(configuration, 6, 5)
    assert a.truths[0].entityStates != b.truths[0].entityStates


def testModelReplayDeterminism(smallTrace, configuration):
    trace, eng = smallTrace
    om = ObservationModel.nominal(configuration)
    r1 = [r for o in TCADPipeline(eng.grid, configuration, om).run(trace.frames) for r in o.rows()]
    r2 = [r for o in TCADPipeline(eng.grid, configuration, om).run(trace.frames) for r in o.rows()]
    keys = ["A0Score", "A1Score", "A2Score", "A3Score", "A4Score", "A5Score", "temporalSurprise"]
    assert [[r[k] for k in keys] for r in r1] == [[r[k] for k in keys] for r in r2]
