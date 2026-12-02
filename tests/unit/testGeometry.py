import numpy as np

from tcad.perception.coordinateFrames import Pose2D, wrapAngle
from tcad.perception.geometry import (boxCorners, cornersToSegments, pointsInOrientedBox,
                                      raySegmentIntersections, segmentBlocked)


def testPoseRoundtrip():
    p = Pose2D(3.0, -2.0, 0.7)
    points = np.array([[1.0, 2.0], [-4.0, 0.5]])
    assert np.allclose(p.toLocal(p.toWorld(points)), points)


def testPoseRotationQuarterTurn():
    p = Pose2D(0.0, 0.0, np.pi / 2)
    assert np.allclose(p.toWorld(np.array([[1.0, 0.0]])), [[0.0, 1.0]])


def testComposeAndWrap():
    a = Pose2D(1, 0, np.pi / 2)
    b = a.compose(Pose2D(1, 0, np.pi))
    assert np.allclose([b.x, b.y], [1, 1])
    assert np.isclose(abs(b.yaw), np.pi / 2)
    assert np.isclose(wrapAngle(3 * np.pi), np.pi) or np.isclose(wrapAngle(3 * np.pi), -np.pi)


def testRayHitsBoxFrontFace():
    seg = cornersToSegments(boxCorners(10.0, 0.0, 0.0, 4.0, 2.0))
    r, index = raySegmentIntersections(np.zeros(2), np.array([0.0, np.pi]), seg, 50.0)
    assert np.isclose(r[0], 8.0) and index[0] >= 0
    assert np.isinf(r[1]) and index[1] == -1


def testRayMaxRange():
    seg = cornersToSegments(boxCorners(60.0, 0.0, 0.0, 4.0, 2.0))
    r, index = raySegmentIntersections(np.zeros(2), np.array([0.0]), seg, 50.0)
    assert np.isinf(r[0])


def testOcclusionBlocking():
    blocker = cornersToSegments(boxCorners(5.0, 0.0, 0.0, 1.0, 4.0))
    blocked = segmentBlocked(np.zeros(2), np.array([[10.0, 0.0], [10.0, 10.0]]), blocker)
    assert blocked[0] and not blocked[1]


def testPointsInBox():
    inside = pointsInOrientedBox(np.array([0.0, 2.2]), np.array([0.0, 0.0]), 0, 0, 0, 4.0, 2.0)
    assert inside.tolist() == [True, False]
