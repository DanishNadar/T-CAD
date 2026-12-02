"""Bayesian multi-vehicle corroboration (inter-vehicle fusion, stage 2).

For region (cell) r with latent X_r in {free, occupied} and independently produced
observations Z_1..Z_N:

    logit P(X_r = occ | Z_1..Z_N) = logit(pi) + alpha(numberOfR) * sum_i LLR_i(z_i, d_i)

* only sources that actually observed the cell (Free/Occupied, or Unknown under the
  ``calibrated`` policy) contribute; missing observations contribute nothing;
* ``alpha(n) = 1`` reproduces naive independence (``correlationModel: none``);
  ``alpha(n) = 1 / (1 + (n - 1) rho)`` (``tempered``) shrinks the evidence of n
  sources to an effective sample size under an exchangeable error correlation rho, so
  agreeing-but-correlated sources do not become over-confident;
* messages contain only each sender's *own* local map (never previously fused maps),
  so no source is counted twice;
* leave-one-agent-out (LOO): the corroboration of report j uses all sources except j,
  so a suspicious report can never validate itself.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tcad.utils.validation import binaryEntropy, logit, sigmoid


def temperingFactor(numberOfObs: np.ndarray, rho: float, model: str) -> np.ndarray:
    n = np.maximum(np.asarray(numberOfObs, dtype=float), 1.0)
    if model == "none" or rho <= 0:
        return np.ones_like(n)
    return 1.0 / (1.0 + (n - 1.0) * rho)


def fuseLlr(llrStack: np.ndarray, observed: np.ndarray, rho: float = 0.0, model: str = "tempered") -> tuple[np.ndarray, np.ndarray]:
    """Combine per-source LLRs (k, n) -> (fused LLR (n,), number of observing sources (n,))."""
    if llrStack.size == 0:
        n = llrStack.shape[1] if llrStack.ndim == 2 else 0
        return np.zeros(n), np.zeros(n, dtype=np.int64)
    obs = observed.astype(bool)
    s = np.where(obs, llrStack, 0.0).sum(axis=0)
    numberOfObs = obs.sum(axis=0)
    return s * temperingFactor(numberOfObs, rho, model), numberOfObs


def posteriorFromLlr(prior: float, llr: np.ndarray) -> np.ndarray:
    return sigmoid(logit(prior) + llr)


@dataclass
class CorroborationResult:
    reporter: str
    prior: float
    looPosterior: np.ndarray          # P(occ | Z_{-j}) (n,)
    looNObs: np.ndarray              # number of other sources observing each cell
    reporterLlr: np.ndarray           # LLR of the reporter's own observation
    fullPosterior: np.ndarray         # P(occ | all sources)

    def entropy(self) -> np.ndarray:
        return binaryEntropy(self.looPosterior)


class BayesianCorroboration:
    def __init__(self, prior: float, rho: float, correlationModel: str = "tempered"):
        self.prior = float(prior)
        self.rho = float(rho)
        self.model = correlationModel

    def full(self, llrs: dict[str, np.ndarray], observed: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        ids = sorted(llrs)
        stack = np.stack([llrs[i] for i in ids]) if ids else np.zeros((0, 0))
        obs = np.stack([observed[i] for i in ids]) if ids else np.zeros((0, 0), bool)
        fused, n = fuseLlr(stack, obs, self.rho, self.model)
        return posteriorFromLlr(self.prior, fused), n

    def leaveOneOut(self, reporter: str, llrs: dict[str, np.ndarray], observed: dict[str, np.ndarray],
                      fullPosterior: np.ndarray | None = None) -> CorroborationResult:
        others = sorted(k for k in llrs if k != reporter)
        if others:
            stack = np.stack([llrs[k] for k in others])
            obs = np.stack([observed[k] for k in others])
            fused, n = fuseLlr(stack, obs, self.rho, self.model)
        else:
            numberOfCells = llrs[reporter].shape[0]
            fused, n = np.zeros(numberOfCells), np.zeros(numberOfCells, dtype=np.int64)
        if fullPosterior is None:
            fullPosterior, _ = self.full(llrs, observed)
        return CorroborationResult(reporter, self.prior, posteriorFromLlr(self.prior, fused), n,
                                   llrs[reporter], fullPosterior)


def predictiveProbability(pOcc: np.ndarray, logLFree: np.ndarray, logLOcc: np.ndarray) -> np.ndarray:
    """P(z | evidence) = p * P(z|occ) + (1 - p) * P(z|free)."""
    p = np.clip(pOcc, 1e-9, 1 - 1e-9)
    return p * np.exp(logLOcc) + (1 - p) * np.exp(logLFree)
