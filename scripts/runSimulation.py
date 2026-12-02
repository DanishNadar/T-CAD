"""Interactive PyGame multi-vehicle simulation with live CAD / CAD-HMM / T-CAD inference.

Usage:
    python scripts/runSimulation.py                          # demo scenario C (contradictory report)
    python scripts/runSimulation.py --scenario occlusion --seed 42
    python scripts/runSimulation.py --scenario B --record    # also writes results/experiments/<runId>/trace.pkl.gz on exit
    python scripts/runSimulation.py --presentation           # larger fonts, reduced clutter

Scenarios: A normal, B occlusion, C contradictory, D transientNoise, E movingObject,
F missingObservations, G correlatedErrors, H persistentFabrication (or a family name,
e.g. removal). Press H in the window for all key bindings.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

projectRoot = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(projectRoot / "src"))
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

from tcad.simulation.scenarios import demoAliases, resolveFamily  # noqa: E402
from tcad.utils.config import loadConfig  # noqa: E402


def main(argv=None):
    argumentParser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    argumentParser.add_argument("--scenario", default="C")
    argumentParser.add_argument("--seed", type=int, default=42)
    argumentParser.add_argument("--duration", type=float, default=None)
    argumentParser.add_argument("--record", action="store_true", help="save the recorded trace on exit")
    argumentParser.add_argument("--presentation", action="store_true")
    argumentParser.add_argument("--config", action="append", default=[])
    arguments = argumentParser.parse_args(argv)
    try:
        import pygame  # noqa: F401
    except ImportError:
        sys.exit("PyGame is required: pip install pygame-ce   (or: pip install pygame)")
    from tcad.visualization.pygameRenderer import TCADApp
    from tcad.visualization.replay import LiveSession
    configuration = loadConfig(arguments.config)
    resolveFamily(arguments.scenario)    # validate early with a clear error
    letters = {v: k for k, v in demoAliases.items()}
    start = arguments.scenario if arguments.scenario in demoAliases else letters.get(resolveFamily(arguments.scenario), arguments.scenario)

    def factory(key, seed):
        return LiveSession(key, seed, loadConfig(arguments.config), arguments.duration)

    app = TCADApp(factory, configuration, start, arguments.seed, record=arguments.record, presentation=arguments.presentation)
    app.run()


if __name__ == "__main__":
    main()
