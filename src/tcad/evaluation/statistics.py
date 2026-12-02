"""Scenario-level bootstrap confidence intervals and paired comparisons.

Frames within a scenario are strongly correlated, so the resampling unit is the
*scenario run* (cluster bootstrap): each bootstrap replicate resamples runs with
replacement and recomputes the metric on all rows of the selected runs. Paired
comparisons resample the same runs for both configurations, so the difference
distribution accounts for the shared scenarios. No p-values are reported; a difference
is described as "consistent" only if its 95% CI excludes zero.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd


def _groups(dataFrame: pd.DataFrame, unit: str) -> tuple[list, dict]:
    codes, keys = pd.factorize(dataFrame[unit], sort=True)
    order = np.argsort(codes, kind="stable")
    bounds = np.searchsorted(codes[order], np.arange(len(keys) + 1))
    index = {k: order[bounds[i]:bounds[i + 1]] for i, k in enumerate(keys)}
    return list(keys), index


class _Rows:
    """Lightweight row subset: column access returns numpy slices (lazy, cached per column).
    Metric functions must use ``np.asarray(df[col])``-style access, which works for both
    pandas DataFrames and this view; it avoids copying whole DataFrames per resample."""

    def __init__(self, dataFrame: pd.DataFrame, rows: np.ndarray, cache: dict):
        self._dataFrame, self._rows, self._cache = dataFrame, rows, cache

    def __getitem__(self, col):
        if col not in self._cache:
            self._cache[col] = self._dataFrame[col].to_numpy()
        return self._cache[col][self._rows]

    def __contains__(self, col):
        return col in self._dataFrame.columns

    def __len__(self):
        return len(self._rows)


def clusterBootstrap(dataFrame: pd.DataFrame, metric: Callable[[pd.DataFrame], float], unit: str = "runId",
                      numberOfResamples: int = 2000, confidence: float = 0.95, seed: int = 7) -> dict:
    keys, index = _groups(dataFrame, unit)
    point = float(metric(dataFrame))
    if len(keys) < 2:
        return {"estimate": point, "ciLow": np.nan, "ciHigh": np.nan, "numberOfUnits": len(keys)}
    rng = np.random.default_rng(seed)
    vals = []
    cache: dict = {}
    for _ in range(numberOfResamples):
        pick = rng.integers(0, len(keys), len(keys))
        rows = np.concatenate([index[keys[i]] for i in pick])
        v = metric(_Rows(dataFrame, rows, cache))
        if np.isfinite(v):
            vals.append(v)
    a = (1 - confidence) / 2
    lo, hi = (np.quantile(vals, [a, 1 - a]) if vals else (np.nan, np.nan))
    return {"estimate": point, "ciLow": float(lo), "ciHigh": float(hi), "numberOfUnits": len(keys)}


def pairedBootstrapDifference(dataFrame: pd.DataFrame, metricA: Callable, metricB: Callable, unit: str = "runId",
                                numberOfResamples: int = 2000, confidence: float = 0.95, seed: int = 7) -> dict:
    """Bootstrap of metricB - metricA with identical resampled scenario sets."""
    keys, index = _groups(dataFrame, unit)
    a0, b0 = float(metricA(dataFrame)), float(metricB(dataFrame))
    diff = b0 - a0
    rel = diff / abs(a0) if a0 not in (0.0,) and np.isfinite(a0) else np.nan
    if len(keys) < 2:
        return {"a": a0, "b": b0, "diff": diff, "relDiff": rel, "ciLow": np.nan, "ciHigh": np.nan,
                "numberOfUnits": len(keys), "consistent": False}
    rng = np.random.default_rng(seed)
    d = []
    cache: dict = {}
    for _ in range(numberOfResamples):
        pick = rng.integers(0, len(keys), len(keys))
        rows = _Rows(dataFrame, np.concatenate([index[keys[i]] for i in pick]), cache)
        va, vb = metricA(rows), metricB(rows)
        if np.isfinite(va) and np.isfinite(vb):
            d.append(vb - va)
    a = (1 - confidence) / 2
    lo, hi = (np.quantile(d, [a, 1 - a]) if d else (np.nan, np.nan))
    return {"a": a0, "b": b0, "diff": diff, "relDiff": rel, "ciLow": float(lo), "ciHigh": float(hi),
            "numberOfUnits": len(keys), "consistent": bool(np.isfinite(lo) and (lo > 0 or hi < 0))}


def perSeedConsistency(dataFrame: pd.DataFrame, metricA: Callable, metricB: Callable, unit: str = "seed") -> dict:
    """Fraction of seeds (or runs) in which b improves on a (b > a)."""
    wins, total = 0, 0
    for _, g in dataFrame.groupby(unit):
        va, vb = metricA(g), metricB(g)
        if np.isfinite(va) and np.isfinite(vb):
            total += 1
            wins += int(vb > va)
    return {"n": total, "bBetter": wins, "fractionBBetter": wins / total if total else np.nan}
