import numpy as np

from tcad.sensors.base import GhostBlob, SceneGeometry
from tcad.sensors.lidar import LidarSensor
from tcad.sensors.visibility import visibleFraction
from tcad.simulation.engine import SimulationEngine
from tcad.simulation.scenarios import buildScenario


def _scene(states):
    from tcad.perception.geometry import boxCorners, cornersToSegments
    segs, owners = [], []
    for k, s in enumerate(states):
        sg = cornersToSegments(boxCorners(s["x"], s["y"], s["yaw"], s["length"], s["width"]))
        segs.append(sg)
        owners.append(np.full(4, k))
    return SceneGeometry(np.concatenate(segs), np.concatenate(owners), [s["entityId"] for s in states], states)


def _st(eid, x, y, kind="traffic"):
    return {"entityId": eid, "kind": kind, "x": x, "y": y, "yaw": 0.0, "length": 4.6, "width": 1.9,
            "vx": 0, "vy": 0, "active": True}


def testOccludedEntityNotVisible():
    scene = _scene([_st("ego", 0, 0, "cav"), _st("near", 10, 0), _st("hidden", 20, 0)])
    assert visibleFraction(np.zeros(2), "ego", scene.entityStates[1], scene, 50) > 0.3
    assert visibleFraction(np.zeros(2), "ego", scene.entityStates[2], scene, 50) < 0.3


def testLidarNoiseFreeRangesAndDeterminism():
    scene = _scene([_st("ego", 0, 0, "cav"), _st("car", 10, 0)])
    configuration = {"numberOfRays": 360, "maxRange": 50, "noiseScale": 0.0}
    lid = LidarSensor(configuration)
    s1, t1 = lid.scan("ego", 0.0, 0, (0, 0, 0), scene, np.random.default_rng(1))
    s2, _ = lid.scan("ego", 0.0, 0, (0, 0, 0), scene, np.random.default_rng(1))
    k = int(np.argmin(np.abs(lid.localAngles)))
    assert abs(s1.ranges[k] - (10 - 2.3)) < 1e-3
    assert np.array_equal(s1.ranges, s2.ranges)
    assert t1.hitEntity[k] == "car"


def testGhostBlobCreatesReturns():
    scene = _scene([_st("ego", 0, 0, "cav")])
    lid = LidarSensor({"numberOfRays": 360, "maxRange": 50, "noiseScale": 0.0})
    s, t = lid.scan("ego", 0.0, 0, (0, 0, 0), scene, np.random.default_rng(0), ghosts=[GhostBlob(8, 0, 1.0)])
    assert t.ghostRays.sum() > 3
    assert np.nanmin(s.ranges[t.ghostRays]) > 6.5


def testVehiclesPerceiveDifferentRegions(configuration):
    eng = SimulationEngine(buildScenario("occlusion", 3, {"duration": 1.0}), configuration)
    rec, truth = eng.step()
    codes = [v.perception.occupancy.codes for v in rec.vehicles.values()]
    assert len(codes) >= 3
    assert any(not np.array_equal(codes[0] != 0, c != 0) for c in codes[1:])
    # the occlusion scenario hides trf00 from cav00 at the start but not from every CAV
    vis = truth.visibility
    assert vis["cav00"]["trf00"] < 0.3
    assert max(v.get("trf00", 0) for a, v in vis.items() if a != "cav00") > 0.3
