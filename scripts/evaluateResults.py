"""Re-evaluate saved experiment outputs without re-simulating.

Usage:
    python scripts/evaluateResults.py --input results/experiments/ [--bootstrap 1000]

1. Recomputes the ablation tables from the saved train/validation/test runs (refits the decision layer on
   train/validation, re-applies it to test) - identical to `runAblations.py --skipSimulation`.
2. Writes results/statistics/perRunMetrics.csv: per-run TPR/FPR/AUROC for every saved run directory
   (ablation splits, headless/demo runs with global/reportRows.csv) using the frozen thresholds.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

projectRoot = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(projectRoot / "src"))
sys.path.insert(0, str(projectRoot / "scripts"))
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tcad.evaluation.classification import auroc, confusion, rates  # noqa: E402
from tcad.experiments.ablations import applyDecision  # noqa: E402
from tcad.models.tcad import configurationIds, DecisionLayer  # noqa: E402


def perRun(inp: Path, decision: DecisionLayer | None) -> pd.DataFrame:
    out = []
    for d in sorted(p for p in inp.iterdir() if p.is_dir()):
        f = d / "model" / "main" / "reportRows.csv"
        if not f.exists():
            f = d / "global" / "reportRows.csv"
        if not f.exists():
            continue
        r = pd.read_csv(f)
        if decision is not None:
            r = applyDecision(r, decision)
        r = r[r["warmup"] == 0] if "warmup" in r else r
        y = r["label"].astype(bool)
        for c in configurationIds:
            if f"{c}Flag" not in r:
                continue
            m = rates(confusion(y, r[f"{c}Flag"].astype(bool)))
            out.append({"runId": d.name, "family": r["family"].iloc[0] if "family" in r and len(r) else "",
                        "config": c, "numberOfRows": len(r), "numberOfPositives": int(y.sum()), "tpr": m["tpr"], "fpr": m["fpr"],
                        "auroc": auroc(y, r[f"{c}Score"]) if y.any() and (~y).any() else np.nan})
    return pd.DataFrame(out)


def main(argv=None):
    argumentParser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    argumentParser.add_argument("--input", default="results/experiments/")
    argumentParser.add_argument("--bootstrap", type=int, default=1000)
    argumentParser.add_argument("--noAblation", action="store_true")
    arguments = argumentParser.parse_args(argv)
    inp = Path(arguments.input)
    inp = inp if inp.is_absolute() else projectRoot / inp
    if not inp.exists():
        sys.exit(f"Input directory {inp} does not exist. Run scripts/runAblations.py or scripts/runHeadless.py first.")
    if not arguments.noAblation and any(inp.glob("test*")):
        import runAblations
        runAblations.main(["--skipSimulation", "--bootstrap", str(arguments.bootstrap)])
    dd = projectRoot / "results" / "ablations" / "decision" / "main"
    dec = DecisionLayer.load(dd) if (dd / "thresholds.json").exists() else None
    t = perRun(inp, dec)
    (projectRoot / "results" / "statistics").mkdir(parents=True, exist_ok=True)
    t.to_csv(projectRoot / "results" / "statistics" / "perRunMetrics.csv", index=False)
    print(f"per-run metrics for {t['runId'].nunique() if len(t) else 0} runs -> results/statistics/perRunMetrics.csv")


if __name__ == "__main__":
    main()
