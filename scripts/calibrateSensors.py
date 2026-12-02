"""Estimate the calibrated observation model from the CALIBRATION split only.

Usage:
    python scripts/calibrateSensors.py --config configs/sensors.yaml [--workers 10] [--output data/calibration/observationModel.json]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

projectRoot = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(projectRoot / "src"))

from tcad.experiments.ablations import runCalibration  # noqa: E402
from tcad.experiments.registry import splitSeeds  # noqa: E402
from tcad.utils.config import loadConfig  # noqa: E402


def main(argv=None):
    argumentParser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    argumentParser.add_argument("--config", action="append", default=[], help="extra YAML file(s) merged over configs/*.yaml")
    argumentParser.add_argument("--workers", type=int, default=None)
    argumentParser.add_argument("--output", default=None, help="output JSON (default: observationModel.calibrationFile)")
    arguments = argumentParser.parse_args(argv)
    configuration = loadConfig(arguments.config)
    out = Path(arguments.output or configuration["observationModel"]["calibrationFile"])
    out = out if out.is_absolute() else projectRoot / out
    workers = arguments.workers or int(configuration["experiments"].get("workers", 1))
    runs = splitSeeds(configuration, "calibration")
    print(f"Calibration split: {len(runs)} scenarios ({sorted({f for f, _ in runs})}), workers={workers}")
    t0 = time.time()
    model = runCalibration(configuration, out, workers)
    print(f"Saved calibrated observation model to {out}  ({time.time() - t0:.1f} s)")
    print(f"  prior P(occ)={model.priorOccupied:.4f}  rho={model.rho:.3f}  "
          f"p01={model.pFreeToOcc:.4f}  p10={model.pOccToFree:.4f}")
    import numpy as np
    for b in range(len(model.bins) - 1):
        t = model.table[b]
        print(f"  d in [{model.bins[b]:.0f},{model.bins[b + 1]:.0f}) m: P(O|occ)={t[2, 1]:.3f} P(F|occ)={t[1, 1]:.3f} "
              f"P(F|free)={t[1, 0]:.3f} P(O|free)={t[2, 0]:.3f}  LLR(O)={np.log(t[2, 1] / t[2, 0]):+.2f} "
              f"LLR(F)={np.log(t[1, 1] / t[1, 0]):+.2f}")
    (out.parent / "calibrationSummary.json").write_text(json.dumps({
        "priorOccupied": model.priorOccupied, "rho": model.rho, "pFreeToOcc": model.pFreeToOcc,
        "pOccToFree": model.pOccToFree, "runs": model.meta.get("runs", []), "bins": model.bins.tolist(),
        "table": model.table.tolist()}, indent=2))


if __name__ == "__main__":
    main()
