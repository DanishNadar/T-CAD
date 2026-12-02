import numpy as np

from tcad.network.communication import V2VNetwork
from tcad.network.messages import V2VMessage
from tcad.perception.occupancy import OccupancyObservation


def _message(sender, t, frame=0):
    occ = OccupancyObservation(sender, t, frame, np.zeros(4, np.int8), np.zeros(2))
    return V2VMessage(f"{sender}-{frame}", sender, frame, t, t, (0, 0, 0), occ, [])


def testDeliveryDrivenBySimulationTime():
    net = V2VNetwork({"delayBase": 0.15, "delayJitter": 0.0}, np.random.default_rng(0))
    pos = {"a": np.zeros(2), "b": np.array([10.0, 0.0])}
    net.send(_message("a", 0.0), pos)
    assert net.deliverUntil(0.1) == {}
    got = net.deliverUntil(0.2)
    assert list(got) == ["b"] and got["b"][0].messageId == "a-0"
    events = [e.event for e in net.log]
    assert events.count("sent") == 1 and ("late" in events or "delivered" in events)


def testPacketLossAndRange():
    net = V2VNetwork({"packetLoss": 1.0, "commRange": 50.0}, np.random.default_rng(0))
    pos = {"a": np.zeros(2), "b": np.array([10.0, 0.0]), "c": np.array([100.0, 0.0])}
    net.send(_message("a", 0.0), pos)
    assert net.deliverUntil(5.0) == {}
    ev = sorted(e.event for e in net.log)
    assert ev == ["droppedLoss", "droppedRange"]


def testPreserveOrder():
    net = V2VNetwork({"delayBase": 0.05, "delayJitter": 0.2, "preserveOrder": True}, np.random.default_rng(3))
    pos = {"a": np.zeros(2), "b": np.ones(2)}
    for k in range(20):
        net.send(_message("a", k * 0.1, k), pos)
    got = net.deliverUntil(100.0)["b"]
    assert [m.frame for m in got] == sorted(m.frame for m in got)
