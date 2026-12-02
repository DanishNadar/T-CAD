import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("MPLBACKEND", "Agg")
projectRoot = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(projectRoot / "src"))


@pytest.fixture(scope="session")
def configuration():
    from tcad.utils.config import loadConfig
    return loadConfig()


@pytest.fixture(scope="session")
def smallTrace(configuration):
    """A short recorded contradictory scenario (shared by several tests)."""
    from tcad.simulation.engine import SimulationEngine
    from tcad.simulation.scenarios import buildScenario
    spec = buildScenario("contradictory", 11, {"duration": 6.0})
    # force the fabrication into the short window
    spec.faults = [f for f in spec.faults if f.faultType != "fabricatedObject"]
    from tcad.simulation.faultInjection import FaultSpec
    spec.faults.append(FaultSpec("fabricationTest", "fabricatedObject", spec.cavIds[0], 2.0, 5.0, {"ahead": 14.0, "lateral": 0.0}))
    eng = SimulationEngine(spec, configuration)
    trace = eng.run()
    return trace, eng
