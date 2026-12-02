"""Event-level and temporal metrics.

* Fault episodes: contiguous runs of report-level rows (per run, ego, reporter) whose
  reporter label carries the same fault id. Detection delay (s) = time of the first
  alert within the episode minus the episode's first frame time; undetected episodes
  are counted as misses (delay = NaN, excluded from the delay mean but reported).
* Benign episodes (transient ghosts etc.) count as false-alarm events if any alert fires.
* Occupancy change latency: time (s) from a ground-truth cell state change until an
  estimator's MAP state (p >= 0.5) matches the new state (censored after ``timeout``).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def episodes(rows: pd.DataFrame, idColumn: str) -> pd.DataFrame:
    """Return one row per (runId, ego, reporter, fault id) episode with start/end time."""
    r = rows[rows[idColumn].astype(str) != ""].copy()
    if r.empty:
        return pd.DataFrame(columns=["runId", "ego", "reporter", idColumn, "tStart", "tEnd", "numberOfRows"])
    r = r.assign(_fid=r[idColumn].astype(str).str.split(";")).explode("_fid")
    g = r.groupby(["runId", "ego", "reporter", "_fid"])
    ep = g.agg(tStart=("time", "min"), tEnd=("time", "max"), n_rows=("time", "size")).reset_index()
    return ep.rename(columns={"_fid": idColumn})


def eventMetrics(rows: pd.DataFrame, config: str, idColumn: str = "fabricationFaultIds") -> pd.DataFrame:
    """Per-episode detection outcome and delay for one configuration."""
    flag = f"{config}Flag"
    r = rows[rows[idColumn].astype(str) != ""].copy()
    if r.empty:
        return pd.DataFrame()
    r = r.assign(_fid=r[idColumn].astype(str).str.split(";")).explode("_fid")
    out = []
    for key, grp in r.groupby(["runId", "ego", "reporter", "_fid"]):
        grp = grp.sort_values("time")
        t0 = float(grp["time"].min())
        hits = grp[grp[flag]]
        detected = len(hits) > 0
        out.append({"runId": key[0], "ego": key[1], "reporter": key[2], "faultId": key[3], "config": config,
                    "tStart": t0, "tEnd": float(grp["time"].max()), "duration": float(grp["time"].max() - t0),
                    "detected": detected, "delay": float(hits["time"].min() - t0) if detected else np.nan,
                    "observable": bool(grp["observable"].any()) if "observable" in grp else True,
                    "family": grp["family"].iloc[0] if "family" in grp else ""})
    return pd.DataFrame(out)


class ChangeLatencyTracker:
    """Per-cell latency between a ground-truth change and the estimator catching up."""

    def __init__(self, numberOfCells: int, timeout: float = 3.0):
        self.previousGroundTruth = None
        self.flipTime = np.full(numberOfCells, np.nan)
        self.target = np.zeros(numberOfCells, bool)
        self.timeout = timeout
        self.lags: list[float] = []
        self.censored = 0

    def update(self, t: float, gt: np.ndarray, estimateOcc: np.ndarray, observed: np.ndarray) -> None:
        if self.previousGroundTruth is not None:
            flipped = (gt != self.previousGroundTruth)
            # a new flip overrides any pending one (only count observed cells)
            pendingOver = flipped & np.isfinite(self.flipTime)
            self.censored += int(pendingOver.sum())
            self.flipTime[flipped] = np.nan
            start = flipped & observed
            self.flipTime[start] = t
            self.target[start] = gt[start]
        pend = np.isfinite(self.flipTime)
        caught = pend & (estimateOcc == self.target)
        if caught.any():
            self.lags.extend((t - self.flipTime[caught]).tolist())
            self.flipTime[caught] = np.nan
        expired = np.isfinite(self.flipTime) & (t - self.flipTime > self.timeout)
        self.censored += int(expired.sum())
        self.flipTime[expired] = np.nan
        self.previousGroundTruth = gt.copy()

    def summary(self) -> dict:
        lags = np.asarray(self.lags)
        return {"numberOfChanges": int(lags.size + self.censored), "numberOfCaught": int(lags.size), "numberOfCensored": int(self.censored),
                "meanLagS": float(lags.mean()) if lags.size else np.nan,
                "medianLagS": float(np.median(lags)) if lags.size else np.nan,
                "p95LagS": float(np.percentile(lags, 95)) if lags.size else np.nan,
                "fractionWithin0.3s": float(np.mean(lags <= 0.3 + 1e-9)) if lags.size else np.nan}
