import numpy as np

from tcad.models.bayesianFusion import BayesianCorroboration, fuseLlr, posteriorFromLlr, temperingFactor
from tcad.models.observationModel import ObservationModel
from tcad.perception.occupancy import freeCode, occupiedCode, unknownCode


def _model(policy="uninformative"):
    # one distance bin; P(z | free) = [U .1, F .8, O .1]; P(z | occ) = [U .2, F .1, O .7]
    table = np.array([[[0.1, 0.2], [0.8, 0.1], [0.1, 0.7]]])
    return ObservationModel(np.array([0.0, 100.0]), table, priorOccupied=0.5, unknownPolicy=policy)


def testManualTwoObservationPosterior():
    om = _model()
    llr = om.llr(np.array([occupiedCode, occupiedCode]), np.array([5.0, 5.0]))
    fused, n = fuseLlr(llr[:, None], np.ones((2, 1), bool), 0.0, "none")
    # P(occ | O, O) with prior .5 = .49 / (.49 + .01) = 0.98
    assert np.isclose(posteriorFromLlr(0.5, fused)[0], 0.49 / 0.50)
    assert n[0] == 2


def testConflictingObservations():
    om = _model()
    llr = om.llr(np.array([occupiedCode, freeCode]), np.array([5.0, 5.0]))
    p = posteriorFromLlr(0.5, fuseLlr(llr[:, None], np.ones((2, 1), bool), 0.0, "none")[0])[0]
    assert np.isclose(p, 0.7 * 0.1 / (0.7 * 0.1 + 0.1 * 0.8))


def testUnknownIsNotEvidenceForFree():
    om = _model()
    assert om.llr(np.array([unknownCode]), np.array([3.0]))[0] == 0.0
    omCalibration = _model("calibrated")
    assert np.isclose(omCalibration.llr(np.array([unknownCode]), np.array([3.0]))[0], np.log(0.2 / 0.1))


def testMissingObservationContributesNothing():
    fused, n = fuseLlr(np.array([[3.0], [-5.0]]), np.array([[True], [False]]), 0.0, "none")
    assert fused[0] == 3.0 and n[0] == 1


def testTemperingReducesOverconfidence():
    assert np.allclose(temperingFactor(np.array([1, 2, 3]), 0.5, "tempered"), [1, 1 / 1.5, 1 / 2.0])
    llr = np.array([[2.0], [2.0], [2.0]])
    naive = fuseLlr(llr, np.ones((3, 1), bool), 0.5, "none")[0]
    temp = fuseLlr(llr, np.ones((3, 1), bool), 0.5, "tempered")[0]
    assert naive[0] == 6.0 and np.isclose(temp[0], 3.0)


def testLeaveOneOutExcludesReporter():
    bc = BayesianCorroboration(0.5, 0.0, "none")
    llrs = {"ego": np.array([2.0]), "j": np.array([10.0]), "k": np.array([-1.0])}
    obs = {k: np.array([True]) for k in llrs}
    r = bc.leaveOneOut("j", llrs, obs)
    assert np.isclose(r.looPosterior[0], posteriorFromLlr(0.5, np.array([1.0]))[0])
    assert r.looNObs[0] == 2


def testPosteriorBoundedAndNormalised():
    om = _model()
    p = om.singlePosterior(np.array([unknownCode, freeCode, occupiedCode]), np.array([1.0, 1.0, 1.0]))
    assert np.all((p > 0) & (p < 1))
    conf = om.claimConfidence(np.array([freeCode, occupiedCode]), np.array([1.0, 1.0]))
    assert np.allclose(conf, [1 - p[1], p[2]])


def testFromCountsRowsSumToOne():
    counts = np.random.default_rng(0).integers(0, 50, (3, 3, 2))
    om = ObservationModel.fromCounts([0, 10, 20, 30], counts)
    assert np.allclose(om.table.sum(axis=1), 1.0)
