"""Discrete-event V2V network driven entirely by simulation time.

``send`` schedules one delivery event per in-range receiver (or records a drop);
``deliverUntil(t)`` pops every event with delivery time <= t. No wall-clock sleeps.
Every sent / delivered / delayed / dropped event is recorded in ``log``.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

from tcad.network.latency import LatencyModel, LossModel
from tcad.network.messages import V2VMessage


@dataclass
class NetworkEvent:
    event: str          # sent | droppedLoss | droppedRange | delivered | late
    messageId: str
    sender: str
    receiver: str
    frame: int
    sendTime: float
    deliverTime: float
    delay: float
    distance: float

    def asDict(self) -> dict:
        return self.__dict__.copy()


class V2VNetwork:
    def __init__(self, configuration: dict, rng: np.random.Generator):
        self.configuration = configuration
        self.rng = rng
        self.latency = LatencyModel(configuration)
        self.loss = LossModel(configuration)
        self.commRange = float(configuration.get("commRange", 150.0))
        self.preserveOrder = bool(configuration.get("preserveOrder", False))
        self.lateThreshold = float(configuration.get("lateThreshold", 0.1))
        self._queue: list[tuple[float, int, str, V2VMessage]] = []
        self._seq = 0
        self._lastDelivery: dict[tuple, float] = {}
        self.log: list[NetworkEvent] = []

    def send(self, message: V2VMessage, positions: dict[str, np.ndarray]) -> None:
        """Broadcast ``msg`` to every other agent (receivers in sorted order: deterministic)."""
        src = positions[message.sender]
        for rcv in sorted(positions):
            if rcv == message.sender:
                continue
            dist = float(np.hypot(*(positions[rcv] - src)))
            delay = self.latency.sample(self.rng)
            dropped = self.loss.dropped((message.sender, rcv), self.rng)
            if dist > self.commRange:
                self.log.append(NetworkEvent("droppedRange", message.messageId, message.sender, rcv, message.frame,
                                             message.sendTime, float("nan"), float("nan"), dist))
                continue
            if dropped:
                self.log.append(NetworkEvent("droppedLoss", message.messageId, message.sender, rcv, message.frame,
                                             message.sendTime, float("nan"), float("nan"), dist))
                continue
            tDeliver = message.sendTime + delay
            link = (message.sender, rcv)
            if self.preserveOrder:
                tDeliver = max(tDeliver, self._lastDelivery.get(link, -np.inf))
                self._lastDelivery[link] = tDeliver
            self._seq += 1
            heapq.heappush(self._queue, (round(tDeliver, 9), self._seq, rcv, message))
            self.log.append(NetworkEvent("sent", message.messageId, message.sender, rcv, message.frame, message.sendTime,
                                         tDeliver, tDeliver - message.sendTime, dist))

    def deliverUntil(self, t: float) -> dict[str, list[V2VMessage]]:
        inbox: dict[str, list[V2VMessage]] = {}
        while self._queue and self._queue[0][0] <= t + 1e-9:
            tDel, _, rcv, message = heapq.heappop(self._queue)
            delay = tDel - message.sendTime
            ev = "late" if delay > self.lateThreshold else "delivered"
            self.log.append(NetworkEvent(ev, message.messageId, message.sender, rcv, message.frame, message.sendTime,
                                         tDel, delay, float("nan")))
            inbox.setdefault(rcv, []).append(message)
        return inbox

    def pending(self) -> int:
        return len(self._queue)
