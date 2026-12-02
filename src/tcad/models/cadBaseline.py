"""CAD-inspired spatial anomaly detection baseline (configuration A0).

2D re-implementation of the consistency checks of Collaborative Anomaly Detection
(Zhang et al., USENIX Security 2024, Section 5) on time-aligned, ROI-gridded
occupancy maps:

* **Occupancy consistency**: cells one source classifies Free and another Occupied.
  Unknown never conflicts with anything.
* **Perception-occupancy consistency**:
    - *spoof check*  : reported boxes overlapping space that other sources observe as
      free (and nobody else as occupied);
    - *remove check* : space other sources observe as occupied (uncontested, connected
      components of at least ``removeMinCells``) inside the reporter's observed area
      that none of the reporter's boxes covers.

Per-reporter attribution: the ego (trusted, as in the paper) evaluates every received
report j against all *other* sources (its own map and the other reports). The CAD score
is the total inconsistent area in m^2; an alert fires when it exceeds a threshold
(chosen on validation data, analogous to the paper's ROC-based sigma choice).

Simplifications vs the paper (documented in references/methodologyMapping.md):
2D single-plane LiDAR, grid-cell areas instead of exact polygon areas (polygons are
kept and converted by an explicit adapter), late-fusion detections, per-reporter
attribution instead of only frame-level alerts.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from tcad.perception.occupancy import freeCode, occupiedCode, unknownCode, GridSpec


@dataclass
class SourceView:
    """One aligned source as seen by an ego at its evaluation time."""
    sourceId: str
    codes: np.ndarray            # (n,) int8
    distance: np.ndarray         # (n,) float32
    boxCells: np.ndarray        # ROI indices covered by the source's reported boxes
    detections: list = field(default_factory=list)
    isEgo: bool = False
    isNew: bool = True
    age: float = 0.0
    coreCells: np.ndarray | None = None   # box cells shrunk by the spoof tolerance margin


@dataclass
class CADReporterResult:
    reporter: str
    occConflictArea: float
    spoofArea: float
    removeArea: float
    conflictCells: np.ndarray
    spoofCells: np.ndarray
    removeCells: np.ndarray
    conflictingSources: list
    overlapCells: int

    @property
    def score(self) -> float:
        return self.occConflictArea + self.spoofArea + self.removeArea


def boxCellsFor(grid: GridSpec, detections, shrink: float = 0.0) -> np.ndarray:
    """Cells covered by reported boxes; ``shrink`` (m) erodes each box on every side."""
    if not detections:
        return np.empty(0, dtype=np.int64)
    parts = [grid.cellsInBox(d.x, d.y, d.yaw, max(d.length - 2 * shrink, 0.2), max(d.width - 2 * shrink, 0.2))
             for d in detections]
    return np.unique(np.concatenate(parts))


def largeComponents(grid: GridSpec, mask: np.ndarray, minCells: int, opening: bool = False) -> np.ndarray:
    """Keep only 8-connected components of ``mask`` (ROI vector) with >= minCells cells.

    ``opening`` first applies a 2x2 morphological opening, removing one-cell-wide slivers.
    Rationale: along an object edge two maps can disagree by one grid cell purely through
    quantisation; in CAD's continuous polygon geometry such a sliver has negligible area
    (< sigmaOcc), but on a 0.5 m grid a 4.6 m long sliver would count 2.3 m^2."""
    if (minCells <= 1 and not opening) or not mask.any():
        return mask
    img = grid.toImage(mask.astype(float), fill=0.0) > 0.5
    if opening:
        img = ndimage.binary_opening(img, structure=np.ones((2, 2), bool))
        if minCells <= 1:
            return img.ravel()[grid.roiFlat]
    lab, n = ndimage.label(img, structure=np.ones((3, 3)))
    if n == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = np.bincount(lab.ravel())
    keep = sizes >= minCells
    keep[0] = False
    return keep[lab.ravel()[grid.roiFlat]]


class CADBaseline:
    def __init__(self, grid: GridSpec, configuration: dict):
        self.grid = grid
        c = configuration.get("cad", {})
        self.spoofCheck = bool(c.get("spoofCheck", True))
        self.removeCheck = bool(c.get("removeCheck", True))
        self.removeMinCells = int(c.get("removeMinCells", 4))
        self.minConflictCells = max(int(round(float(c.get("sigmaOccM2", 1.0)) / grid.cellArea)), 1)
        self.opening = bool(c.get("sliverOpening", True))

    def mergedMap(self, sources: dict[str, SourceView]) -> dict[str, np.ndarray]:
        """Merged occupancy (CAD): conflicting cells are excluded from both free and occupied."""
        anyFree = np.zeros(self.grid.numberOfCells, bool)
        anyOcc = np.zeros(self.grid.numberOfCells, bool)
        for s in sources.values():
            anyFree |= s.codes == freeCode
            anyOcc |= s.codes == occupiedCode
        conflict = anyFree & anyOcc
        return {"free": anyFree & ~conflict, "occupied": anyOcc & ~conflict, "conflict": conflict}

    def assess(self, reporter: str, sources: dict[str, SourceView]) -> CADReporterResult:
        cellArea = self.grid.cellArea
        rep = sources[reporter]
        others = [s for k, s in sources.items() if k != reporter]
        oFree = np.zeros(self.grid.numberOfCells, bool)
        oOcc = np.zeros(self.grid.numberOfCells, bool)
        conflicting = []
        for s in others:
            f, o = s.codes == freeCode, s.codes == occupiedCode
            if np.any((rep.codes == occupiedCode) & f) or np.any((rep.codes == freeCode) & o):
                conflicting.append(s.sourceId)
            oFree |= f
            oOcc |= o
        conflict = ((rep.codes == occupiedCode) & oFree) | ((rep.codes == freeCode) & oOcc)
        # CAD ignores conflict regions smaller than sigmaOcc (cell-quantisation slivers)
        conflict = largeComponents(self.grid, conflict, self.minConflictCells, self.opening)
        repObs = rep.codes != unknownCode
        overlap = int(np.sum(repObs & (oFree | oOcc)))
        spoof = np.zeros(self.grid.numberOfCells, bool)
        core = rep.coreCells if rep.coreCells is not None else rep.boxCells
        if self.spoofCheck and core.size:
            spoof[core] = True
            spoof &= oFree & ~oOcc
            spoof = largeComponents(self.grid, spoof, self.minConflictCells)
        remove = np.zeros(self.grid.numberOfCells, bool)
        if self.removeCheck:
            # merged occupied (uncontested: nobody, including the reporter, sees it free) that
            # the reporter itself observes as occupied but none of its reported boxes covers
            remove = (rep.codes == occupiedCode) & oOcc & ~oFree
            if rep.boxCells.size:
                remove[rep.boxCells] = False
            remove = largeComponents(self.grid, remove, self.removeMinCells)
        return CADReporterResult(reporter, float(conflict.sum() * cellArea), float(spoof.sum() * cellArea),
                                 float(remove.sum() * cellArea), np.flatnonzero(conflict), np.flatnonzero(spoof),
                                 np.flatnonzero(remove), conflicting, overlap)
