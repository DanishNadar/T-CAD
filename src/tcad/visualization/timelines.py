"""Per-vehicle and per-entity timeline figures.

Missing observations are never interpolated: series are re-indexed onto the full frame
grid and plotted with NaN gaps (lines break), and sparse series use markers only.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tcad.visualization.exporters import (configColors, conflictColor, consistentColor, probabilisticColor, sensingColor, uncertainColor,
                                          unknownColor, provenance, saveFigure)


def _onGrid(dataFrame: pd.DataFrame, times: np.ndarray, col: str) -> np.ndarray:
    s = dataFrame.groupby("time")[col].mean() if len(dataFrame) else pd.Series(dtype=float)
    return s.reindex(times).to_numpy(dtype=float)


def shadeLabels(ax, times: np.ndarray, mask: np.ndarray, color=conflictColor, label="synthetic contradictory report active"):
    if mask is None or not np.any(mask):
        return
    dt = np.median(np.diff(times)) if len(times) > 1 else 0.1
    first = True
    start = None
    for t, m in zip(np.r_[times, times[-1] + dt], np.r_[mask, False]):
        if m and start is None:
            start = t
        if not m and start is not None:
            ax.axvspan(start, t, color=color, alpha=0.12, lw=0, label=label if first else None)
            first = False
            start = None


def vehicleFigures(agent: str, d: dict, outDirectory: Path, prov: str, formats=("png",)) -> list[Path]:
    """d: DataFrames 'trajectory', 'sensors', 'occupancy', 'messages', 'asEgo', 'asReporter', 'probes'."""
    out = []
    times = d["times"]
    # 1. trajectory
    tr = d["trajectory"]
    fig, ax = plt.subplots(figsize=(5, 5))
    sc = ax.scatter(tr["xTrue"], tr["yTrue"], c=tr["time"], cmap="viridis", s=6, label="true pose")
    ax.plot(tr["xEstimated"], tr["yEstimated"], color=conflictColor, lw=0.8, alpha=0.7, label="self-localisation estimate")
    fig.colorbar(sc, ax=ax, label="simulation time (s)")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_aspect("equal", adjustable="datalim")
    ax.set_title(f"{agent}: trajectory"); ax.legend(loc="best")
    provenance(fig, prov); out += saveFigure(fig, outDirectory / "trajectory", formats)
    # 2. sensor observations + detection confidence
    s = d["sensors"]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
    a1.plot(times, _onGrid(s, times, "numberOfLidarReturns"), color=sensingColor, label="LiDAR returns per sweep")
    a1.plot(times, _onGrid(s, times, "numberOfDetections") * 10, color=consistentColor, label="detections x10")
    a1.set_ylabel("count"); a1.legend(loc="upper right"); a1.set_title(f"{agent}: sensor observation history")
    a2.plot(times, _onGrid(s, times, "meanDetectionConfidence"), "o-", ms=2, color=sensingColor)
    a2.set_ylim(0, 1); a2.set_ylabel("mean raw detector\nconfidence"); a2.set_xlabel("simulation time (s)")
    provenance(fig, prov); out += saveFigure(fig, outDirectory / "sensorConfidence", formats)
    # 3. occupancy timeline
    o = d["occupancy"]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
    for col, c, lab in (("free", "#9cc3e6", "Free"), ("occupied", consistentColor, "Occupied"), ("unknown", unknownColor, "Unknown")):
        a1.plot(times, _onGrid(o, times, col) * 0.25, color=c, label=lab)
    a1.set_ylabel("area (m$^2$)"); a1.legend(loc="upper right"); a1.set_title(f"{agent}: local occupancy map")
    a2.plot(times, _onGrid(o, times, "freeCorrectFraction"), color="#5b8fc7", label="Free cells correct")
    a2.plot(times, _onGrid(o, times, "occCorrectFraction"), color=consistentColor, label="Occupied cells correct")
    a2.set_ylim(0, 1.02); a2.set_ylabel("fraction vs ground truth"); a2.set_xlabel("simulation time (s)"); a2.legend()
    provenance(fig, prov); out += saveFigure(fig, outDirectory / "occupancyTimeline", formats)
    # 4. communication
    m = d["messages"]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    rx = m[(m["receiver"] == agent) & m["event"].isin(["delivered", "late"])]
    ax.scatter(rx["deliverTime"], rx["delay"] * 1e3, s=6, color=sensingColor, label="received (one-way delay)")
    drops = m[(m["receiver"] == agent) & m["event"].str.startswith("dropped")]
    if len(drops):
        ax.scatter(drops["sendTime"], np.zeros(len(drops)), marker="x", color=conflictColor, s=14, label="dropped (send time)")
    ax.set_xlabel("simulation time (s)"); ax.set_ylabel("latency (ms)"); ax.set_title(f"{agent}: received V2V messages")
    ax.legend(loc="upper right")
    provenance(fig, prov); out += saveFigure(fig, outDirectory / "communicationEvents", formats)
    # 5. anomaly scores of this vehicle's reports, as assessed by the other vehicles
    r = d["asReporter"]
    if len(r):
        fig, axs = plt.subplots(4, 1, figsize=(7.5, 8.5), sharex=True)
        lab = r.groupby("time")["label"].max().reindex(times).fillna(0).to_numpy() > 0
        for ax, cols, ylab in ((axs[0], ["A0"], "CAD conflict\narea (m$^2$)"), (axs[1], ["A2"], "Bayesian LOO\nevidence (m$^2$)"),
                               (axs[2], ["A3", "A4"], "HMM evidence\n(m$^2$)"), (axs[3], ["A5"], "T-CAD score\n(1 = alert)")):
            for c in cols:
                ax.plot(times, _onGrid(r, times, f"{c}Score"), color=configColors[c], label=c)
            shadeLabels(ax, times, lab)
            ax.set_ylabel(ylab); ax.legend(loc="upper left", fontsize=7)
        if "thresholdA0" in d:
            axs[0].axhline(d["thresholdA0"], color=conflictColor, ls=":", lw=1)
            axs[3].axhline(1.0, color=conflictColor, ls=":", lw=1)
        axs[0].set_title(f"{agent}: how other vehicles score this vehicle's reports (mean over evaluators)")
        axs[-1].set_xlabel("simulation time (s)")
        provenance(fig, prov); out += saveFigure(fig, outDirectory / "anomalyScores", formats)
        # Bayesian corroboration
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.plot(times, _onGrid(r, times, "corroborationFraction"), color=probabilisticColor, label="corroboration fraction")
        ax.plot(times, _onGrid(r, times, "numberOfObsMean") / 4, color=sensingColor, label="independent observers / 4")
        shadeLabels(ax, times, lab)
        ax.set_ylim(0, 1.05); ax.set_xlabel("simulation time (s)"); ax.set_ylabel("value")
        ax.set_title(f"{agent}: leave-one-out Bayesian corroboration of its reports"); ax.legend(loc="lower left")
        provenance(fig, prov); out += saveFigure(fig, outDirectory / "bayesianBeliefs", formats)
        # temporal surprise
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.plot(times, _onGrid(r, times, "temporalSurprise"), color=probabilisticColor)
        shadeLabels(ax, times, lab)
        ax.set_xlabel("simulation time (s)"); ax.set_ylabel("excess surprise (nats x m$^2$)")
        ax.set_title(f"{agent}: CAD-HMM temporal surprise of its claims")
        provenance(fig, prov); out += saveFigure(fig, outDirectory / "temporalSurprise", formats)
    # 6. HMM beliefs at probe regions (as ego)
    p = d["probes"]
    if len(p):
        regs = sorted(p["regionId"].unique())[:4]
        fig, axs = plt.subplots(len(regs), 1, figsize=(7.5, 1.9 * len(regs) + 0.6), sharex=True, squeeze=False)
        for ax, rid in zip(axs[:, 0], regs):
            q = p[p["regionId"] == rid].set_index("time").reindex(times)
            ax.plot(times, q["predicted"], color=uncertainColor, lw=1, label="predicted P(occ) (before update)")
            ax.plot(times, q["posterior"], color=probabilisticColor, lw=1.4, label="filtered P(occ)")
            obs = q["observed"].fillna(False).astype(bool).to_numpy()
            ax.scatter(times[obs], np.full(obs.sum(), -0.06), s=3, color=sensingColor, label="evidence received")
            ax.step(times, q["groundTruthOccupied"].astype(float), where="post", color="#333", lw=0.8, ls="--", label="ground truth")
            ax.set_ylim(-0.1, 1.05)
            ax.set_ylabel(f"cell {rid}\n({q['x'].dropna().iloc[0]:.0f},{q['y'].dropna().iloc[0]:.0f})" if q["x"].notna().any() else str(rid))
        axs[0, 0].legend(loc="upper right", fontsize=6, ncol=2)
        axs[0, 0].set_title(f"{agent}: CAD-HMM occupancy belief at diagnostic regions (all-source filter)")
        axs[-1, 0].set_xlabel("simulation time (s)")
        provenance(fig, prov); out += saveFigure(fig, outDirectory / "hmmBeliefs", formats)
    return out


def entityFigures(eid: str, obs: pd.DataFrame, vis: pd.DataFrame, est: pd.DataFrame, cons: pd.DataFrame,
                   times: np.ndarray, outDirectory: Path, prov: str, formats=("png",)) -> list[Path]:
    out = []
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(est["xTrue"], est["yTrue"], color="#222", lw=1.5, label="ground truth")
    for o, g in obs[obs["detected"]].groupby("observer"):
        ax.scatter(g["detectionX"], g["detectionY"], s=5, label=f"detected by {o}")
    ax.set_aspect("equal", adjustable="datalim"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.set_title(f"{eid}: true vs estimated position"); ax.legend(fontsize=6)
    provenance(fig, prov); out += saveFigure(fig, outDirectory / "trajectoryEstimates", formats)
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(7.5, 7), sharex=True)
    for o, g in obs.groupby("observer"):
        gd = g[g["detected"]]                      # confidence only where actually detected
        a1.plot(gd["time"], gd["detectionConfidence"], "o", ms=2, label=o)
    a1.set_ylim(0, 1); a1.set_ylabel("raw detector\nconfidence"); a1.legend(fontsize=6, ncol=3)
    a1.set_title(f"{eid}: per-vehicle detection confidence, visibility and availability")
    for o, g in vis.groupby("observer"):
        a2.plot(times, g.set_index("time")["visibleFraction"].reindex(times), lw=1, label=o)
    a2.set_ylim(-0.02, 1.02); a2.set_ylabel("visible fraction\n(ground truth)")
    obsNames = sorted(obs["observer"].unique())
    for k, o in enumerate(obsNames):
        g = obs[(obs["observer"] == o) & obs["detected"]]
        a3.scatter(g["time"], np.full(len(g), k), s=4, marker="s")
    a3.set_yticks(range(len(obsNames))); a3.set_yticklabels(obsNames, fontsize=7)
    a3.set_ylabel("detected by"); a3.set_xlabel("simulation time (s)")
    provenance(fig, prov); out += saveFigure(fig, outDirectory / "detectionHistory", formats)
    if len(cons):
        fig, ax = plt.subplots(figsize=(7, 3))
        ax.plot(cons["time"], cons["conflictAreaM2"], color=conflictColor, lw=1)
        ax.set_xlabel("simulation time (s)"); ax.set_ylabel("merged-map conflict\narea near entity (m$^2$)")
        ax.set_title(f"{eid}: consistency-event timeline")
        provenance(fig, prov); out += saveFigure(fig, outDirectory / "consistencyEvents", formats)
    return out
