"""Explicit, named random streams.

Every stochastic subsystem draws from its own ``numpy.random.Generator`` derived
from (experiment seed, stream name). Adding a new consumer therefore never shifts
the random numbers seen by an existing one, which keeps traces reproducible.
"""
from __future__ import annotations

import zlib

import numpy as np


def streamKey(name: str) -> int:
    return zlib.crc32(name.encode("utf-8")) & 0xFFFFFFFF


class RandomStreams:
    def __init__(self, seed: int):
        self.seed = int(seed)
        self._streams: dict[str, np.random.Generator] = {}

    def get(self, name: str) -> np.random.Generator:
        if name not in self._streams:
            ss = np.random.SeedSequence([self.seed, streamKey(name)])
            self._streams[name] = np.random.Generator(np.random.PCG64(ss))
        return self._streams[name]

    def fresh(self, name: str) -> np.random.Generator:
        """A new generator for ``name`` independent of previous draws (stateless)."""
        ss = np.random.SeedSequence([self.seed, streamKey(name)])
        return np.random.Generator(np.random.PCG64(ss))
