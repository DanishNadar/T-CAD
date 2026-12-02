"""Numerical validation helpers."""
from __future__ import annotations

import numpy as np

epsilon = 1e-6


def clipProbability(p, eps: float = epsilon):
    return np.clip(p, eps, 1.0 - eps)


def checkProbability(p, name: str = "probability") -> None:
    arr = np.asarray(p, dtype=float)
    if np.any(~np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    if np.any(arr < -1e-9) or np.any(arr > 1 + 1e-9):
        raise ValueError(f"{name} outside [0, 1]: min={arr.min()}, max={arr.max()}")


def logit(p):
    p = clipProbability(np.asarray(p, dtype=float))
    return np.log(p) - np.log1p(-p)


def sigmoid(x):
    x = np.asarray(x, dtype=float)
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def binaryEntropy(p):
    """Entropy in bits of a Bernoulli(p)."""
    p = clipProbability(np.asarray(p, dtype=float))
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
