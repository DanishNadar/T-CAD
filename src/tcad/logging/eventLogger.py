"""Structured JSONL event logging and evidence-based anomaly snapshots.

Every snapshot explanation is generated from the logged model outputs of that frame
(scores, thresholds, contributing sources) - never from free text or ground truth;
the ground-truth label is appended separately and marked as such.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from tcad.visualization.exporters import configColors, conflictColor, provenance, saveFigure
from tcad.visualization.occupancyRenderer import (drawCells, drawCodes, drawDetections, drawEntities, drawLayer,
                                                   drawRoads, focus)


class EventLogger:
    def __init__(self, path: Path, base: dict):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.base = base
        self._fh = open(self.path, "w", encoding="utf-8")

    def log(self, event: str, **fields) -> None:
        rec = {**self.base, "event": event, **fields}
        self._fh.write(json.dumps(rec, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")

    def close(self) -> None:
        self._fh.close()


def evidenceSummary(row: dict, decision) -> str:
    th = decision.thresholds
    parts = [f"At t = {row['time']:.1f} s (frame {row['frame']}), {row['ego']} evaluated the report of "
             f"{row['reporter']} (message age {row['messageAge'] * 1e3:.0f} ms).",
             f"CAD (A0): inconsistent area {row['A0Score']:.2f} m^2 = occupancy conflict {row['A0Occ']:.2f} + "
             f"spoof {row['A0Spoof']:.2f} + remove {row['A0Remove']:.2f} (alert threshold {th.get('A0', float('nan')):.2f}; "
             f"strong-CAD {decision.strongCad:.2f}). Conflicting sources: {row.get('conflictingSources') or 'none'}.",
             f"Calibrated / Bayesian evidence: A1 = {row['A1Score']:.2f}, A2 = {row['A2Score']:.2f} m^2; "
             f"leave-one-out corroboration fraction {row['corroborationFraction']:.2f} from on average "
             f"{row['numberOfObsMean']:.2f} independent observers per claimed cell.",
             f"CAD-HMM: A3 = {row['A3Score']:.2f}, A4 = {row['A4Score']:.2f} m^2 (rule threshold {decision.ruleTau4:.2f}); "
             f"temporal excess surprise {row['temporalSurprise']:.1f} nats*m^2; mean posterior entropy "
             f"{row['looEntropyMean']:.3f} bit.",
             f"T-CAD decision: {row.get('A5Outcome', '?')} (A5 score {row['A5Score']:.2f}; A5-LR p = "
             f"{row.get('A5-LRScore', float('nan')):.2f}). An alert indicates an inconsistency with independent "
             f"evidence, not proof of malicious intent."]
    return " ".join(parts)


def snapshotFigure(trace, frameIndex: int, egoOut, row: dict, history, grid, roadMap, decision, prov: str):
    """2x3 panel: world, reporter claim, CAD conflicts, Bayesian LOO, HMM LOO, score timeline."""
    truth = trace.truths[frameIndex]
    rec = trace.frames[frameIndex]
    ego, rep = row["ego"], row["reporter"]
    g = egoOut.grids
    pose = rec.vehicles[ego].perception.estimatedPose
    center = (pose.x, pose.y)
    fig, axs = plt.subplots(2, 3, figsize=(16, 10.5))
    ax = axs[0, 0]; drawRoads(ax, roadMap); drawCodes(ax, grid, g["codes"][ego], 0.55)
    drawEntities(ax, truth.entityStates, {ego, rep}); focus(ax, center)
    ax.set_title(f"(a) world + {ego} local map (ego) at t={row['time']:.1f}s")
    ax = axs[0, 1]; drawRoads(ax, roadMap); drawCodes(ax, grid, g["codes"][rep], 0.75)
    drawDetections(ax, g["detections"][rep]); drawEntities(ax, truth.entityStates, {rep}, labels=False); focus(ax, center)
    ax.set_title(f"(b) {rep}'s time-aligned report (claim)")
    ax = axs[0, 2]; drawRoads(ax, roadMap)
    m = g["merged"]
    drawLayer(ax, grid, np.where(m["occupied"], 2.0, np.where(m["free"], 1.0, np.nan)), "Greys", 0, 3, 0.6)
    c = g["cad"][rep]
    drawCells(ax, grid, c.conflictCells, conflictColor, 4, "occupancy conflict")
    drawCells(ax, grid, c.spoofCells, "#ff00ff", 4, "spoof check")
    drawCells(ax, grid, c.removeCells, "#00e5ff", 4, "remove check")
    drawEntities(ax, truth.entityStates, labels=False); focus(ax, center); ax.legend(loc="lower left", fontsize=7)
    ax.set_title(f"(c) CAD conflicts for {rep}: {row['A0Score']:.1f} m$^2$")
    ax = axs[1, 0]; drawRoads(ax, roadMap)
    im = drawLayer(ax, grid, g["looBayes"][rep], "magma", 0, 1, 0.85)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.14, label="P(occupied | others)"); focus(ax, center)
    ax.set_title(f"(d) Bayesian leave-{rep}-out posterior")
    ax = axs[1, 1]; drawRoads(ax, roadMap)
    im = drawLayer(ax, grid, g["looHmm"][rep], "Purples", 0, 1, 0.9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.14, label="filtered P(occupied | others, past)"); focus(ax, center)
    ax.set_title(f"(e) CAD-HMM leave-{rep}-out filtered belief")
    ax = axs[1, 2]
    h = history
    for cfgname in ("A0", "A4"):
        ax.plot(h["time"], h[f"{cfgname}Score"], color=configColors[cfgname], label=f"{cfgname} score (m$^2$)")
    ax.plot(h["time"], h["A5Score"] * decision.thresholds.get("A0", 1), color=configColors["A5"], ls="--",
            label="A5 score x A0 thr")
    ax.axhline(decision.thresholds.get("A0", np.nan), color=configColors["A0"], ls=":", lw=1)
    ax.axhline(decision.ruleTau4, color=configColors["A4"], ls=":", lw=1)
    lab = h["label"].to_numpy() > 0
    if lab.any():
        ax.fill_between(h["time"], 0, ax.get_ylim()[1], where=lab, color=conflictColor, alpha=0.1, label="GT: contradictory report")
    ax.axvline(row["time"], color="k", lw=0.8)
    ax.set_xlabel("simulation time (s)"); ax.set_ylabel("score"); ax.legend(fontsize=7)
    ax.set_title(f"(f) {ego} -> {rep} evidence timeline")
    fig.suptitle(f"T-CAD anomaly snapshot | run {trace.runId} | decision: {row.get('A5Outcome')} | "
                 f"ground-truth label: {'contradictory report' if row.get('label') else 'no synthetic fabrication'}",
                 fontsize=12)
    provenance(fig, prov)
    return fig


def saveSnapshot(outDirectory: Path, name: str, fig, summary: str, row: dict) -> None:
    outDirectory.mkdir(parents=True, exist_ok=True)
    saveFigure(fig, outDirectory / name, ("png",), dpi=110)
    (outDirectory / f"{name}.json").write_text(json.dumps({
        "runId": row.get("runId"), "time": row["time"], "frame": row["frame"], "ego": row["ego"],
        "reporter": row["reporter"], "decision": row.get("A5Outcome"),
        "scores": {k: row[k] for k in row if k.endswith("Score")},
        "evidenceSummary": summary,
        "groundTruthLabel (evaluation only)": {"syntheticContradictoryReport": bool(row.get("label")),
                                                  "faultIds": row.get("fabricationFaultIds", ""),
                                                  "benignFaultReporter": bool(row.get("benignReporter"))}},
        indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
