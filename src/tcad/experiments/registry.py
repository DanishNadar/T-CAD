"""Experiment registry: data splits, ablation configurations and job construction."""
from __future__ import annotations

from pathlib import Path

from tcad.models.tcad import configLabels, configurationIds
from tcad.utils.config import projectRoot
from tcad.utils.naming import makeRunId

ablations = {
    "A0": "Original CAD-inspired baseline (binary conflict area: occupancy + spoof + remove checks)",
    "A1": "CAD + calibrated observations (conflicts weighted by calibrated likelihoods; pairwise)",
    "A2": "CAD + Bayesian corroboration (leave-one-agent-out fused posterior, tempered)",
    "A3": "CAD + HMM = CAD-HMM (per-source forward filters; pairwise; no cross-source fusion)",
    "A4": "CAD + Bayesian corroboration + HMM (leave-one-out temporal fused filter)",
    "A5": "Full T-CAD, interpretable rule (strong CAD alert OR A4 alert; abstain without corroboration)",
    "A5-LR": "Full T-CAD, L2-regularised logistic-regression decision layer (+ strong CAD override)",
}
assert set(ablations) == set(configurationIds)
ablationLabels = configLabels


def splitSeeds(configuration: dict, split: str) -> list[tuple[str, int]]:
    ex = configuration["experiments"]
    sp = ex["splits"][split]
    families = sp.get("families", ex["families"])
    return [(family, int(sp["seedStart"]) + k) for family in families for k in range(int(sp["seedsPerFamily"]))]


def splitJobs(configuration: dict, split: str, outDirectory: Path, variants: list | None = None, decisionDirectory: Path | None = None,
               calibrationFile: Path | None = None, saveTrace: bool = False, force: bool = False) -> list[dict]:
    jobs = []
    for family, seed in splitSeeds(configuration, split):
        jobs.append({"family": family, "seed": seed, "split": split, "runId": makeRunId(split, family, seed),
                     "outDirectory": str(outDirectory), "variants": variants or [("main", {})],
                     "decisionDirectory": str(decisionDirectory) if decisionDirectory else None,
                     "calibrationFile": str(calibrationFile) if calibrationFile else None,
                     "saveTrace": saveTrace, "warmup": configuration["experiments"].get("warmupFrames", 5), "force": force})
    return jobs


def defaultPaths() -> dict:
    r = projectRoot / "results"
    return {"experiments": r / "experiments", "ablations": r / "ablations", "robustness": r / "robustness",
            "statistics": r / "statistics", "figures": r / "figures", "presentation": r / "presentation",
            "decision": r / "ablations" / "decision", "calibration": projectRoot / "data" / "calibration"}
