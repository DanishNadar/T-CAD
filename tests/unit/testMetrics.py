import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from tcad.evaluation.calibration import (CalibrationAccumulator, brierScore, expectedCalibrationError,
                                         negativeLogLikelihood)
from tcad.evaluation.classification import (auprc, auroc, confusion, histAuroc, rates, scoreToBin,
                                            thresholdAtFpr)
from tcad.evaluation.statistics import clusterBootstrap, pairedBootstrapDifference


def testAurocAuprcMatchSklearn():
    rng = np.random.default_rng(0)
    y = rng.random(500) < 0.2
    s = np.round(rng.normal(y * 1.0, 1.0), 1)   # ties included
    assert np.isclose(auroc(y, s), roc_auc_score(y, s))
    assert np.isclose(auprc(y, s), average_precision_score(y, s), atol=1e-9)


def testRates():
    c = confusion([1, 1, 0, 0, 0], [1, 0, 1, 0, 0])
    r = rates(c)
    assert c == {"tp": 1, "fp": 1, "tn": 2, "fn": 1}
    assert np.isclose(r["tpr"], 0.5) and np.isclose(r["fpr"], 1 / 3) and np.isclose(r["precision"], 0.5)
    assert np.isclose(r["balancedAccuracy"], (0.5 + 2 / 3) / 2)


def testThresholdAtFpr():
    y = np.array([0] * 100 + [1] * 10, bool)
    s = np.r_[np.arange(100), np.full(10, 1000.0)]
    thr = thresholdAtFpr(y, s, 0.05)
    assert np.mean(s[~y] >= thr) <= 0.05 and np.all(s[y] >= thr)


def testHistogramAurocCloseToExact():
    rng = np.random.default_rng(1)
    y = rng.random(5000) < 0.3
    s = np.clip(rng.normal(0.4 + 0.3 * y, 0.15), 0, 1)
    b = scoreToBin(s)
    pos = np.bincount(b[y], minlength=101)
    neg = np.bincount(b[~y], minlength=101)
    assert abs(histAuroc(pos, neg) - auroc(y, s)) < 0.01


def testCalibrationMetrics():
    p = np.array([0.1, 0.9, 0.8, 0.3])
    y = np.array([0, 1, 1, 0])
    assert np.isclose(brierScore(p, y), np.mean((p - y) ** 2))
    assert np.isclose(negativeLogLikelihood(p, y), -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    perfect = expectedCalibrationError(np.full(1000, 0.25), (np.arange(1000) % 4 == 0).astype(float))
    assert perfect < 1e-9
    a = CalibrationAccumulator(); a.update(p[:2], y[:2]); b = CalibrationAccumulator(); b.update(p[2:], y[2:])
    m = a.merge(b).metrics()
    assert np.isclose(m["brier"], brierScore(p, y)) and m["accuracy"] == 1.0


def testClusterBootstrapAndPaired():
    rng = np.random.default_rng(0)
    dataFrame = pd.DataFrame({"runId": np.repeat(np.arange(10), 20), "x": rng.normal(size=200)})
    dataFrame["y"] = dataFrame["x"] + 1.0
    r = clusterBootstrap(dataFrame, lambda d: d["x"].mean(), numberOfResamples=300)
    assert r["ciLow"] <= r["estimate"] <= r["ciHigh"] and r["numberOfUnits"] == 10
    d = pairedBootstrapDifference(dataFrame, lambda d: d["x"].mean(), lambda d: d["y"].mean(), numberOfResamples=300)
    assert np.isclose(d["diff"], 1.0) and d["consistent"] and d["ciLow"] > 0.99
