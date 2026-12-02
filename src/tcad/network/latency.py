"""Delay, loss and clock-offset models (driven by explicit random generators)."""
from __future__ import annotations

import numpy as np


class LatencyModel:
    """Truncated-normal one-way delay (s): base + |N(0, jitter)| clipped to [min, max]."""

    def __init__(self, configuration: dict):
        self.base = float(configuration.get("delayBase", 0.05))
        self.jitter = float(configuration.get("delayJitter", 0.02))
        self.min = float(configuration.get("delayMin", 0.0))
        self.max = float(configuration.get("delayMax", 1.0))

    def sample(self, rng: np.random.Generator) -> float:
        return float(np.clip(self.base + abs(rng.normal(0.0, self.jitter)) if self.jitter > 0 else self.base,
                             self.min, self.max))


class LossModel:
    """Bernoulli loss, optionally bursty (two-state Gilbert-Elliott per link)."""

    def __init__(self, configuration: dict):
        self.pLoss = float(configuration.get("packetLoss", 0.0))
        self.bursty = bool(configuration.get("burstyLoss", False))
        self.pGoodToBad = float(configuration.get("burstEnterProbability", 0.05))
        self.pBadToGood = float(configuration.get("burstExitProbability", 0.3))
        self.pLossBad = float(configuration.get("burstLossProbability", 0.9))
        self._state: dict[tuple, bool] = {}

    def dropped(self, link: tuple, rng: np.random.Generator) -> bool:
        u1, u2 = rng.random(), rng.random()
        if not self.bursty:
            return u1 < self.pLoss
        bad = self._state.get(link, False)
        bad = (u2 >= self.pBadToGood) if bad else (u2 < self.pGoodToBad)
        self._state[link] = bad
        return u1 < (self.pLossBad if bad else self.pLoss)


def clockOffsets(agentIds: list[str], sigma: float, rng: np.random.Generator) -> dict[str, float]:
    """Constant per-agent timestamp synchronisation error (s)."""
    return {a: float(rng.normal(0.0, sigma)) if sigma > 0 else 0.0 for a in sorted(agentIds)}
