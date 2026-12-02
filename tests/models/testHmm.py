import numpy as np

from tcad.models.occupancyHmm import BinaryOccupancyHMM, forwardBackward, stationary, transitionMatrix


def testTransitionMatrixRows():
    T = transitionMatrix(0.1, 0.2)
    assert np.allclose(T.sum(axis=1), 1) and np.isclose(stationary(0.1, 0.2), 1 / 3)


def testForwardStepMatchesManual():
    h = BinaryOccupancyHMM(1, p01=0.1, p10=0.2, initial=0.3)
    lf, lo = np.log([0.2]), np.log([0.6])
    st = h.step(lf, lo, np.array([True]))
    pred = 0.3 * 0.8 + 0.7 * 0.1
    post = pred * 0.6 / (pred * 0.6 + (1 - pred) * 0.2)
    assert np.isclose(st.predicted[0], pred)
    assert np.isclose(st.posterior[0], post)
    assert np.isclose(st.surprise[0], -np.log(pred * 0.6 + (1 - pred) * 0.2))
    assert np.isclose(st.previous[0], 0.3)


def testMissingObservationOnlyPredictsAndUncertaintyGrows():
    h = BinaryOccupancyHMM(1, p01=0.05, p10=0.05, initial=0.99)
    entities = []
    for _ in range(30):
        st = h.step(None, None, None)
        entities.append(st.entropy[0])
        assert st.surprise[0] == 0.0 and not st.observed[0]
    assert np.all(np.diff(entities) >= -1e-12)
    assert abs(h.belief[0] - 0.5) < 0.1


def testFilterRejectsTransientMoreThanInstant():
    """A single contradictory observation moves a long-confident HMM less than it would
    move a memoryless posterior (the mechanism behind fewer transient false alarms)."""
    h = BinaryOccupancyHMM(1, p01=0.01, p10=0.05, initial=0.02)
    freeLlr, occLlr = np.log(0.05 / 0.9), np.log(0.8 / 0.05)
    for _ in range(20):
        h.stepLlr(np.array([freeLlr]), np.array([True]))
    st = h.stepLlr(np.array([occLlr]), np.array([True]))
    instant = 1 / (1 + np.exp(-(np.log(0.02 / 0.98) + occLlr)))
    assert st.posterior[0] < instant


def testNoFutureInformationInFilterButSmootherUsesIt():
    T, n = 6, 1
    lf = np.zeros((T, n)); lo = np.zeros((T, n)); obs = np.zeros((T, n), bool)
    lo[5] = 4.0; obs[5] = True       # strong occupied evidence only at the last frame
    filt, smooth = forwardBackward(lf, lo, obs, 0.1, 0.1, initial=0.5)
    assert np.isclose(filt[4, 0], 0.5)          # filter at t=4 cannot know about t=5
    assert smooth[4, 0] > 0.5                   # offline smoother does (labelled separately)


def testOnlineFilterEqualsForwardPass():
    rng = np.random.default_rng(0)
    T, n = 12, 3
    lf, lo = np.log(rng.uniform(0.05, 1, (T, n))), np.log(rng.uniform(0.05, 1, (T, n)))
    obs = rng.random((T, n)) > 0.3
    filt, _ = forwardBackward(lf, lo, obs, 0.05, 0.1, initial=0.2)
    h = BinaryOccupancyHMM(n, 0.05, 0.1, initial=0.2)
    online = []
    # forwardBackward applies the initial distribution at t=0 without a transition
    h.belief = np.full(n, 0.2)
    for t in range(T):
        st = h.step(lf[t], lo[t], obs[t], predictedOverride=h.belief.copy() if t == 0 else None)
        online.append(st.posterior)
    assert np.allclose(np.array(online), filt, atol=1e-6)
