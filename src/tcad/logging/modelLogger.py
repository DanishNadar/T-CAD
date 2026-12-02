"""Model-side logging helpers: frozen model artefacts and per-configuration score tables."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from tcad.logging.experimentStore import writeJson
from tcad.models.tcad import configurationIds


def logModelArtifacts(outDirectory: Path, obsModel, decision) -> None:
    """Record exactly which calibrated model and decision thresholds produced a run."""
    writeJson({"observationModel": obsModel.toDict() | {"meta": {k: v for k, v in obsModel.meta.items()
                                                                     if k in ("runs", "split", "estimatedRho")}},
                "decision": {"source": decision.source, "thresholds": decision.thresholds,
                             "strongCad": decision.strongCad, "ruleTau4": decision.ruleTau4,
                             "lrTau": decision.lrTau, "minOverlapCells": decision.minOverlapCells}},
               Path(outDirectory) / "modelArtifacts.json")


def perConfigScores(rows: pd.DataFrame) -> pd.DataFrame:
    """Long-format table: one row per (frame, ego, reporter, configuration)."""
    keep = ["runId", "time", "frame", "ego", "reporter", "label"]
    out = []
    for c in configurationIds:
        if f"{c}Score" in rows:
            d = rows[[k for k in keep if k in rows]].copy()
            d["config"] = c
            d["score"] = rows[f"{c}Score"]
            d["flag"] = rows[f"{c}Flag"]
            out.append(d)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
