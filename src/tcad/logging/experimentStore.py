"""Experiment storage: deterministic paths, trace persistence, incremental result files.

Layout of one run directory ``results/experiments/<runId>/``:
    experimentConfig.yaml   exact merged configuration
    runMetadata.json        seed, scenario, software/hardware environment, status
    trace.pkl.gz             recorded simulation trace (inputs + ground truth), replayable
    model/<variant>/         report rows, region histograms, calibration accumulators, timings
    vehicles/, entities/, global/   per-entity exports (tcad.logging.vehicleLogger)
    summary.json
Traces are pickled because they contain nested dataclasses and numpy arrays; they are
generated locally by this code base (never load traces from untrusted sources).
"""
from __future__ import annotations

import gzip
import json
import pickle
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from tcad.utils.config import projectRoot, saveYaml


def resultsRoot(configuration: dict | None = None) -> Path:
    rd = (configuration or {}).get("project", {}).get("resultsDirectory", "results")
    p = Path(rd)
    return p if p.is_absolute() else projectRoot / p


def runDirectory(runId: str, base: Path | None = None) -> Path:
    return (base or resultsRoot() / "experiments") / runId


def environmentInformation() -> dict:
    import importlib
    import os
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
            "processor": platform.processor()}
    try:
        import psutil
        info["cpuCount"] = psutil.cpu_count()
        info["memoryGb"] = round(psutil.virtual_memory().total / 2 ** 30, 1)
    except Exception:  # pragma: no cover
        pass
    for mod in ("numpy", "scipy", "pandas", "matplotlib", "sklearn", "shapely", "pygame"):
        try:
            m = importlib.import_module(mod)
            info[mod] = getattr(m, "__version__", getattr(getattr(m, "version", None), "ver", "?"))
        except Exception:
            info[mod] = None
    return info


def saveTrace(trace, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb", compresslevel=3) as fh:
        pickle.dump(trace, fh, protocol=pickle.HIGHEST_PROTOCOL)


def loadTrace(path: Path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No recorded trace at {path}. Record one with "
                                "`python scripts/runHeadless.py --scenario <name> --seed <n>`.")
    with gzip.open(path, "rb") as fh:
        return pickle.load(fh)


def writeJson(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    path.write_text(json.dumps(obj, indent=2, default=default))


def readJson(path: Path):
    return json.loads(Path(path).read_text())


def saveRunConfig(configuration: dict, directory: Path) -> None:
    saveYaml(configuration, directory / "experimentConfig.yaml")


def saveFrame(dataFrame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    dataFrame.to_csv(path, index=False)


def loadRows(paths) -> pd.DataFrame:
    frames = [pd.read_csv(p) for p in paths if Path(p).exists()]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
