import numpy as np
from shapely.geometry import box

from tcad.models.anomalyScoring import evidenceScore, excess
from tcad.models.cadBaseline import CADBaseline, SourceView
from tcad.perception.occupancy import freeCode, occupiedCode, unknownCode, GridSpec


def _grid():
    return GridSpec.fromRoi((-10, -10, 10, 10), 0.5, box(-10, -10, 10, 10))


def _view(sid, codes, boxes=None, ego=False):
    b = np.asarray(boxes if boxes is not None else [], dtype=np.int64)
    return SourceView(sid, codes, np.full(codes.size, 5.0, np.float32), b, isEgo=ego, coreCells=b)


def testFreeVsOccupiedConflictArea():
    g = _grid()
    configuration = {"cad": {"sigmaOccM2": 1.0, "sliverOpening": True}}
    region = g.cellsInBox(0, 0, 0, 4.0, 2.0)
    ego = np.full(g.numberOfCells, freeCode, np.int8)
    rep = np.full(g.numberOfCells, freeCode, np.int8)
    rep[region] = occupiedCode
    res = CADBaseline(g, configuration).assess("j", {"ego": _view("ego", ego, ego=True), "j": _view("j", rep)})
    assert np.isclose(res.occConflictArea, region.size * g.cellArea)
    assert res.conflictingSources == ["ego"]


def testUnknownNeverConflicts():
    g = _grid()
    ego = np.full(g.numberOfCells, unknownCode, np.int8)
    rep = np.full(g.numberOfCells, occupiedCode, np.int8)
    res = CADBaseline(g, {"cad": {}}).assess("j", {"ego": _view("ego", ego, ego=True), "j": _view("j", rep)})
    assert res.score == 0.0 and res.overlapCells == 0


def testSmallConflictsBelowSigmaIgnored():
    g = _grid()
    ego = np.full(g.numberOfCells, freeCode, np.int8)
    rep = ego.copy()
    rep[g.worldToIndex(np.array([0.1]), np.array([0.1]))] = occupiedCode   # one 0.25 m^2 cell
    res = CADBaseline(g, {"cad": {"sigmaOccM2": 1.0}}).assess("j", {"ego": _view("ego", ego, ego=True), "j": _view("j", rep)})
    assert res.occConflictArea == 0.0


def testSpoofCheckBoxOverFreeSpace():
    g = _grid()
    cells = g.cellsInBox(0, 0, 0, 4.0, 2.0)
    ego = np.full(g.numberOfCells, freeCode, np.int8)
    rep = np.full(g.numberOfCells, unknownCode, np.int8)
    res = CADBaseline(g, {"cad": {"sigmaOccM2": 1.0}}).assess("j", {"ego": _view("ego", ego, ego=True),
                                                                      "j": _view("j", rep, cells)})
    assert np.isclose(res.spoofArea, cells.size * g.cellArea)


def testExcessOverPrior():
    assert excess(np.array([0.1]), 0.1)[0] == 0.0
    assert np.isclose(excess(np.array([0.55]), 0.1)[0], 0.5)


def testEvidenceScoreZeroWithoutOtherObservers():
    g = _grid()
    codes = np.full(g.numberOfCells, occupiedCode, np.int8)
    prior = 0.05
    s = evidenceScore(g, codes, np.empty(0, np.int64), np.ones(g.numberOfCells), np.full(g.numberOfCells, prior),
                       np.full(g.numberOfCells, 1 - prior), prior)
    assert s["score"] == 0.0
