"""Evidence-weighted CAD scores shared by configurations A1-A4.

All probabilistic configurations keep CAD's *structure* (occupancy conflicts +
spoof + remove checks, measured as area in m^2) but replace binary conflicts by
probabilistic evidence:

    score_j = A_cell * sum_c  w_j(c) * e_j(c)        (+ spoof and remove terms)

* w_j(c): credibility of reporter j's claim in cell c (how strongly j's own data supports
  the claimed state): single calibrated observation (A1, A2) or j's temporally filtered
  belief (A3, A4);
* e_j(c): evidence *from other sources* that the claim is wrong, as the excess over the
  prior: e = clip((P(not claimed) - pi_not) / (1 - pi_not), 0, 1). Cells nobody else
  observed give e = 0, so priors alone never create anomalies.

A1 / A3 use pairwise evidence (max over individual other sources, as CAD flags any
single contradiction); A2 / A4 use leave-one-out *fused* evidence.
"""
from __future__ import annotations

import numpy as np

from tcad.models.cadBaseline import largeComponents
from tcad.perception.occupancy import freeCode, occupiedCode, unknownCode, GridSpec


def excess(p: np.ndarray, base: float) -> np.ndarray:
    base = float(np.clip(base, 1e-6, 1 - 1e-6))
    return np.clip((p - base) / (1.0 - base), 0.0, 1.0)


def claimWeight(codes: np.ndarray, pOccBelief: np.ndarray) -> np.ndarray:
    """Probability the reporter's own evidence assigns to its claimed state."""
    return np.where(codes == occupiedCode, pOccBelief, np.where(codes == freeCode, 1.0 - pOccBelief, 0.0))


def evidenceScore(grid: GridSpec, codes: np.ndarray, boxCells: np.ndarray, w: np.ndarray,
                   pOccEv: np.ndarray, pFreeEv: np.ndarray, prior: float, removeMinCells: int = 4,
                   spoof: bool = True, remove: bool = True, spoofCells: np.ndarray | None = None) -> dict:
    area = grid.cellArea
    eOcc = excess(pOccEv, prior)          # others' evidence that the cell is occupied
    eFree = excess(pFreeEv, 1.0 - prior)  # others' evidence that the cell is free
    contra = np.where(codes == occupiedCode, eFree, np.where(codes == freeCode, eOcc, 0.0))
    cell = w * contra
    out = {"occ": float(cell.sum() * area), "spoof": 0.0, "remove": 0.0, "cellScores": cell}
    sc = boxCells if spoofCells is None else spoofCells
    if spoof and sc.size:
        out["spoof"] = float(eFree[sc].sum() * area)
    if remove:
        cand = (codes == occupiedCode) & (eOcc > 0.5)
        if boxCells.size:
            cand[boxCells] = False
        cand = largeComponents(grid, cand, removeMinCells)
        out["remove"] = float(eOcc[cand].sum() * area)
    out["score"] = out["occ"] + out["spoof"] + out["remove"]
    return out


def corroborationFraction(codes: np.ndarray, pOccLoo: np.ndarray, prior: float) -> tuple[float, float, float]:
    """(support, contradiction, fraction) of the reporter's claims under LOO evidence."""
    eOcc = excess(pOccLoo, prior)
    eFree = excess(1.0 - pOccLoo, 1.0 - prior)
    support = np.where(codes == occupiedCode, eOcc, np.where(codes == freeCode, eFree, 0.0)).sum()
    contra = np.where(codes == occupiedCode, eFree, np.where(codes == freeCode, eOcc, 0.0)).sum()
    tot = support + contra
    return float(support), float(contra), float(support / tot) if tot > 0 else float("nan")


def excessSurprise(codes: np.ndarray, predicted: np.ndarray, logLFree: np.ndarray, logLOcc: np.ndarray,
                    prior: float) -> np.ndarray:
    """-log P(z | predicted belief) minus -log P(z | prior), clipped at 0, for claimed cells."""
    lf, lo = np.exp(logLFree), np.exp(logLOcc)
    p = np.clip(predicted, 1e-9, 1 - 1e-9)
    s = -np.log(p * lo + (1 - p) * lf)
    s0 = -np.log(prior * lo + (1 - prior) * lf)
    return np.where(codes != unknownCode, np.maximum(s - s0, 0.0), 0.0)
