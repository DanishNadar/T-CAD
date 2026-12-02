"""Binary classification metrics (no external metric libraries needed; validated in tests).

Units of evaluation used in T-CAD (kept separate everywhere):
  * report level : one (run, frame, ego, reporter) assessment;
  * frame level  : one (run, frame, ego) - positive if any report used at that frame is a
                   synthetic contradictory report; score = max over reporters;
  * region level : one claimed grid cell of one report (histogram-accumulated);
  * event level  : one contiguous fault episode per (ego, reporter) (evaluation/temporal.py).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def confusion(yTrue, yPred) -> dict:
    y = np.asarray(yTrue, bool)
    p = np.asarray(yPred, bool)
    return {"tp": int(np.sum(y & p)), "fp": int(np.sum(~y & p)), "tn": int(np.sum(~y & ~p)), "fn": int(np.sum(y & ~p))}


def rates(c: dict) -> dict:
    tp, fp, tn, fn = c["tp"], c["fp"], c["tn"], c["fn"]
    nan = float("nan")
    tpr = tp / (tp + fn) if tp + fn else nan
    fpr = fp / (fp + tn) if fp + tn else nan
    prec = tp / (tp + fp) if tp + fp else nan
    f1 = 2 * prec * tpr / (prec + tpr) if (tp + fp) and (tp + fn) and (prec + tpr) > 0 else nan
    tnr = tn / (tn + fp) if tn + fp else nan
    bal = (tpr + tnr) / 2 if np.isfinite(tpr) and np.isfinite(tnr) else nan
    return {"tpr": tpr, "fpr": fpr, "precision": prec, "recall": tpr, "f1": f1, "balancedAccuracy": bal,
            "numberOfPositives": tp + fn, "numberOfNegatives": fp + tn}


def auroc(yTrue, scores) -> float:
    """Area under the ROC curve via the Mann-Whitney U statistic (ties counted 1/2)."""
    y = np.asarray(yTrue, bool)
    s = np.asarray(scores, float)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    numberOfPositives, numberOfNegatives = int(y.sum()), int((~y).sum())
    if numberOfPositives == 0 or numberOfNegatives == 0:
        return float("nan")
    ranks = rankdata(s, method="average")
    return float((ranks[y].sum() - numberOfPositives * (numberOfPositives + 1) / 2) / (numberOfPositives * numberOfNegatives))


def auprc(yTrue, scores) -> float:
    """Average precision (step-wise area under the precision-recall curve)."""
    y = np.asarray(yTrue, bool)
    s = np.asarray(scores, float)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    numberOfPositives = int(y.sum())
    if numberOfPositives == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    ySorted, sSorted = y[order], s[order]
    tp = np.cumsum(ySorted)
    fp = np.cumsum(~ySorted)
    # evaluate only at the last index of each tied score group
    last = np.r_[sSorted[1:] != sSorted[:-1], True]
    tp, fp = tp[last], fp[last]
    precision = tp / (tp + fp)
    recall = tp / numberOfPositives
    previousRecall = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - previousRecall) * precision))


def binaryMetrics(yTrue, scores, flags) -> dict:
    out = rates(confusion(yTrue, flags))
    out["auroc"] = auroc(yTrue, scores)
    out["auprc"] = auprc(yTrue, scores)
    return out


def thresholdAtFpr(yTrue, scores, targetFpr: float) -> float:
    """Smallest threshold whose FPR (score >= threshold) does not exceed ``targetFpr``.
    Selected on VALIDATION data only."""
    y = np.asarray(yTrue, bool)
    s = np.asarray(scores, float)
    neg = np.sort(s[~y & np.isfinite(s)])
    if neg.size == 0:
        return float(np.nanmedian(s))
    k = int(np.floor(targetFpr * neg.size))
    # threshold strictly above the (n - k)-th largest negative score
    index = neg.size - k - 1
    if index < 0:
        return float(neg[0])
    thr = neg[index]
    return float(np.nextafter(thr, np.inf))


# ----------------------------------------------------------------- histogram-based (region level)
numberOfHistBins = 101


def scoreToBin(scores: np.ndarray) -> np.ndarray:
    return np.clip(np.round(np.asarray(scores, float) * (numberOfHistBins - 1)).astype(np.int64), 0, numberOfHistBins - 1)


def histAuroc(posHist: np.ndarray, negHist: np.ndarray) -> float:
    """AUROC from per-bin counts of positive / negative scores (ties within a bin = 1/2)."""
    pos, neg = np.asarray(posHist, float), np.asarray(negHist, float)
    numberOfPositives, numberOfNegatives = pos.sum(), neg.sum()
    if numberOfPositives == 0 or numberOfNegatives == 0:
        return float("nan")
    negBelow = np.cumsum(neg) - neg
    return float(np.sum(pos * (negBelow + 0.5 * neg)) / (numberOfPositives * numberOfNegatives))


def histAuprc(posHist: np.ndarray, negHist: np.ndarray) -> float:
    pos, neg = np.asarray(posHist, float)[::-1], np.asarray(negHist, float)[::-1]
    numberOfPositives = pos.sum()
    if numberOfPositives == 0:
        return float("nan")
    tp, fp = np.cumsum(pos), np.cumsum(neg)
    keep = (tp + fp) > 0
    precision = np.where(keep, tp / np.maximum(tp + fp, 1), 0)
    recall = tp / numberOfPositives
    prev = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - prev) * precision))
