"""Two-state Hidden Markov Model for per-region occupancy (the core of CAD-HMM).

Hidden state  X_t in {Free (0), Occupied (1)}  -- Unknown is NOT a state; it is an
uninformative observation (or a missing one).

Transition (per frame dt):
    T = [[1 - p01, p01],
         [p10,     1 - p10]]          P(X_t = j | X_{t-1} = i) = T[i, j]

Forward filter, per cell, at each step t:
    1. predicted   b_t^- = P(X_t = occ | z_{1:t-1}) = b_{t-1} (1 - p10) + (1 - b_{t-1}) p01
    2. emission    P(z_t | X_t) from the calibrated observation model (product over the
                   sources that delivered *new* evidence at t, optionally tempered)
    3. posterior   b_t = b_t^- L_occ / (b_t^- L_occ + (1 - b_t^-) L_free)
    4. entropy     H(b_t) in bits
    5. surprise    -log P(z_t | z_{1:t-1}) = -log(b_t^- L_occ + (1 - b_t^-) L_free)  (nats)

With no fresh observation, only step 1 runs: the prediction is propagated through the
transition model and is never treated as evidence, so uncertainty grows towards the
stationary distribution during observation gaps. ``forwardBackward`` is an *offline*
smoother that uses future frames and is labelled separately (never used online).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tcad.utils.validation import binaryEntropy, clipProbability, logit, sigmoid


@dataclass
class HMMStep:
    previous: np.ndarray        # b_{t-1}
    predicted: np.ndarray       # b_t^-
    logLFree: np.ndarray      # log emission likelihoods (0 where no evidence)
    logLOcc: np.ndarray
    posterior: np.ndarray       # b_t
    entropy: np.ndarray         # bits
    surprise: np.ndarray        # nats (0 where no evidence)
    observed: np.ndarray        # bool, cells that received evidence


def transitionMatrix(p01: float, p10: float) -> np.ndarray:
    return np.array([[1 - p01, p01], [p10, 1 - p10]])


def stationary(p01, p10):
    return np.asarray(p01) / (np.asarray(p01) + np.asarray(p10))


class BinaryOccupancyHMM:
    """Vectorised forward filter over n cells (scalar or per-cell transitions)."""

    def __init__(self, numberOfCells: int, p01: float = 0.01, p10: float = 0.03, initial: float | np.ndarray | None = None):
        self.n = int(numberOfCells)
        self.p01 = p01
        self.p10 = p10
        init = stationary(p01, p10) if initial is None else initial
        self.belief = np.full(self.n, float(np.mean(init))) if np.isscalar(init) or np.ndim(init) == 0 else np.asarray(init, float).copy()
        self.belief = clipProbability(self.belief)
        self.tLastObs = np.full(self.n, -np.inf)

    def predict(self, p01=None, p10=None) -> np.ndarray:
        p01 = self.p01 if p01 is None else p01
        p10 = self.p10 if p10 is None else p10
        return clipProbability(self.belief * (1.0 - p10) + (1.0 - self.belief) * p01)

    def step(self, logLFree: np.ndarray | None, logLOcc: np.ndarray | None, observed: np.ndarray | None,
             p01=None, p10=None, predictedOverride: np.ndarray | None = None, t: float | None = None) -> HMMStep:
        prev = self.belief.copy()
        pred = self.predict(p01, p10) if predictedOverride is None else clipProbability(predictedOverride)
        if logLFree is None or observed is None or not np.any(observed):
            zeros = np.zeros(self.n)
            self.belief = pred
            return HMMStep(prev, pred, zeros, zeros, pred.copy(), binaryEntropy(pred), zeros, np.zeros(self.n, bool))
        obs = observed.astype(bool)
        lf = np.where(obs, logLFree, 0.0)
        lo = np.where(obs, logLOcc, 0.0)
        post = sigmoid(logit(pred) + lo - lf)
        # predictive log-evidence via log-sum-exp
        a = np.log(pred) + lo
        b = np.log1p(-pred) + lf
        m = np.maximum(a, b)
        logEv = m + np.log(np.exp(a - m) + np.exp(b - m))
        surprise = np.where(obs, -logEv, 0.0)
        self.belief = clipProbability(post)
        if t is not None:
            self.tLastObs[obs] = t
        return HMMStep(prev, pred, lf, lo, self.belief.copy(), binaryEntropy(self.belief), surprise, obs)

    def stepLlr(self, llr: np.ndarray, observed: np.ndarray, **kw) -> HMMStep:
        """Convenience: evidence given as a log-likelihood ratio (log L_occ - log L_free)."""
        return self.step(np.zeros_like(llr), llr, observed, **kw)


def forwardBackward(logLFree: np.ndarray, logLOcc: np.ndarray, observed: np.ndarray, p01: float, p10: float,
                     initial: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """OFFLINE smoothing (uses future observations). Inputs (T, n). Returns (filtered, smoothed)
    occupancy probabilities, each (T, n). For analysis only - never used for online alerts."""
    T, n = logLFree.shape
    trans = transitionMatrix(p01, p10)
    init = stationary(p01, p10) if initial is None else initial
    alpha = np.zeros((T, n, 2))
    prior = np.stack([np.full(n, 1 - init), np.full(n, init)], axis=1)
    for t in range(T):
        if t > 0:
            prior = alpha[t - 1] @ trans
        lik = np.stack([np.where(observed[t], np.exp(logLFree[t]), 1.0),
                        np.where(observed[t], np.exp(logLOcc[t]), 1.0)], axis=1)
        a = prior * lik
        alpha[t] = a / a.sum(axis=1, keepdims=True)
    beta = np.ones((T, n, 2))
    for t in range(T - 2, -1, -1):
        lik = np.stack([np.where(observed[t + 1], np.exp(logLFree[t + 1]), 1.0),
                        np.where(observed[t + 1], np.exp(logLOcc[t + 1]), 1.0)], axis=1)
        b = (lik * beta[t + 1]) @ trans.T
        beta[t] = b / b.sum(axis=1, keepdims=True)
    gamma = alpha * beta
    gamma /= gamma.sum(axis=2, keepdims=True)
    return alpha[:, :, 1], gamma[:, :, 1]
