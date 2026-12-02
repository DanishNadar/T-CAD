import numpy as np
from shapely.geometry import Polygon, box

from tcad.perception.occupancy import (freeCode, occupiedCode, unknownCode, GridSpec, buildOccupancy, fanPolygon,
                                       rasterizeFanPolar, rasterizePolygon)


def _grid():
    return GridSpec.fromRoi((-30, -30, 30, 30), 0.5, box(-30, -30, 30, 30))


def testGridIndexingRoundtrip():
    g = _grid()
    i = g.worldToIndex(np.array([0.1, 29.9, 31.0]), np.array([0.1, -29.9, 0.0]))
    assert i[0] >= 0 and i[1] >= 0 and i[2] == -1
    assert abs(g.cx[i[0]] - 0.25) < 1e-9 and abs(g.cy[i[0]] - 0.25) < 1e-9


def testFanPolarAdapterMatchesShapely():
    g = _grid()
    angles = np.linspace(-np.pi, np.pi, 360, endpoint=False)
    # realistic scan: smooth free-space boundary with a box-shaped occluder (step change)
    ext = 18 + 5 * np.sin(3 * angles)
    ext[(angles > 0.3) & (angles < 0.6)] = 8.0
    origin = np.array([1.0, -2.0])
    fast = rasterizeFanPolar(g, origin, 0.0, angles, ext)
    poly = Polygon(fanPolygon(origin, angles, ext)).buffer(0)
    exact = np.zeros(g.numberOfCells, bool)
    exact[rasterizePolygon(g, poly)] = True
    agreement = np.mean(fast == exact)
    assert agreement > 0.97, agreement


def testBuildOccupancyCodes():
    g = _grid()
    angles = np.linspace(-np.pi, np.pi, 360, endpoint=False)
    ranges = np.full(360, np.inf)
    # a wall segment of returns 10 m ahead (rays within +-10 degrees)
    front = np.abs(angles) < np.deg2rad(10)
    ranges[front] = 10.0 / np.cos(angles[front])
    ground = np.where(front, ranges, 20.0)
    occ, clusters = buildOccupancy("v", 0.0, 0, g, np.zeros(2), 0.0, angles, ranges, ground, 25.0,
                                    {"freeMargin": 0.3, "clusterGap": 1.0, "occupiedBuffer": 0.25})
    c = occ.codes
    at = lambda x, y: c[g.worldToIndex(np.array([x]), np.array([y]))[0]]
    assert at(5.0, 0.0) == freeCode
    nearWall = g.candidateCells(9.4, -0.6, 10.6, 0.6)
    assert np.any(c[nearWall] == occupiedCode)
    assert at(15.0, 0.0) == unknownCode          # behind the wall: occluded, not free
    assert at(0.0, 25.0) == unknownCode          # beyond ground extent
    assert len(clusters) == 1


def testUnknownIsNotFree():
    assert unknownCode != freeCode and unknownCode == 0
