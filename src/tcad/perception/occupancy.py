"""Vehicle-local occupancy maps (CAD Section 5 analogue in 2D).

Representation
--------------
Following the original CAD design, each vehicle first builds a *polygon* occupancy
map from one LiDAR sweep:

* **free polygon**: the star-shaped "fan" bounded, per ray (1 degree sector), by the
  nearest non-ground return or by the visible ground extent;
* **occupied polygons**: convex hulls (buffered) of clustered object returns inside the
  road ROI (background returns outside the ROI are dropped, as the paper does with an
  HD map);
* **unknown**: everything else (occluded, beyond range, outside the sweep).

For temporal and probabilistic inference the polygons are converted to a regular grid
restricted to the ROI by an explicit **polygon-to-grid adapter**:

* ``rasterizePolygon`` - exact, generic (Shapely ``containsXy`` on cell centres);
* ``rasterizeFanPolar`` - fast exact-on-rays adapter for star-shaped fan polygons
  (cell -> ray sector lookup). A unit test checks agreement with the generic adapter.

Codes: UNKNOWN = 0, FREE = 1, OCCUPIED = 2. Unknown is never treated as Free.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely.geometry import MultiPoint, Polygon
from shapely.ops import unary_union

unknownCode, freeCode, occupiedCode = 0, 1, 2
codeNames = {unknownCode: "unknown", freeCode: "free", occupiedCode: "occupied"}


@dataclass
class GridSpec:
    """Regular grid over the world bounds; inference uses only ROI cells (flattened)."""
    xmin: float
    ymin: float
    resolution: float
    nx: int
    ny: int
    roiMask: np.ndarray                     # (ny, nx) bool
    roiGeometry: object = field(default=None, repr=False)

    def __post_init__(self):
        self.roiFlat = np.flatnonzero(self.roiMask.ravel())
        self.numberOfCells = int(self.roiFlat.size)
        iy, ix = np.unravel_index(self.roiFlat, (self.ny, self.nx))
        self.ix, self.iy = ix.astype(np.int32), iy.astype(np.int32)
        self.cx = self.xmin + (ix + 0.5) * self.resolution
        self.cy = self.ymin + (iy + 0.5) * self.resolution
        self.lookup = np.full(self.nx * self.ny, -1, dtype=np.int64)
        self.lookup[self.roiFlat] = np.arange(self.numberOfCells)

    @classmethod
    def fromRoi(cls, bounds: tuple[float, float, float, float], resolution: float, roiGeometry) -> "GridSpec":
        xmin, ymin, xmax, ymax = bounds
        nx = int(round((xmax - xmin) / resolution))
        ny = int(round((ymax - ymin) / resolution))
        xs = xmin + (np.arange(nx) + 0.5) * resolution
        ys = ymin + (np.arange(ny) + 0.5) * resolution
        gx, gy = np.meshgrid(xs, ys)
        mask = shapely.contains_xy(roiGeometry, gx.ravel(), gy.ravel()).reshape(ny, nx)
        return cls(xmin, ymin, resolution, nx, ny, mask, roiGeometry)

    @property
    def cellArea(self) -> float:
        return self.resolution ** 2

    def worldToIndex(self, x, y) -> np.ndarray:
        """ROI index for world points (-1 if outside ROI / bounds)."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        ix = np.floor((x - self.xmin) / self.resolution).astype(np.int64)
        iy = np.floor((y - self.ymin) / self.resolution).astype(np.int64)
        ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        out = np.full(x.shape, -1, dtype=np.int64)
        out[ok] = self.lookup[iy[ok] * self.nx + ix[ok]]
        return out

    def candidateCells(self, xmin: float, ymin: float, xmax: float, ymax: float) -> np.ndarray:
        """ROI indices of cells whose centres lie in an axis-aligned box."""
        ix0 = max(int(np.floor((xmin - self.xmin) / self.resolution)), 0)
        ix1 = min(int(np.ceil((xmax - self.xmin) / self.resolution)), self.nx - 1)
        iy0 = max(int(np.floor((ymin - self.ymin) / self.resolution)), 0)
        iy1 = min(int(np.ceil((ymax - self.ymin) / self.resolution)), self.ny - 1)
        if ix1 < ix0 or iy1 < iy0:
            return np.empty(0, dtype=np.int64)
        gx, gy = np.meshgrid(np.arange(ix0, ix1 + 1), np.arange(iy0, iy1 + 1))
        index = self.lookup[(gy * self.nx + gx).ravel()]
        return index[index >= 0]

    def cellsInBox(self, x: float, y: float, yaw: float, length: float, width: float,
                     margin: float = 0.0) -> np.ndarray:
        r = 0.5 * np.hypot(length, width) + margin + self.resolution
        cand = self.candidateCells(x - r, y - r, x + r, y + r)
        if cand.size == 0:
            return cand
        c, s = np.cos(yaw), np.sin(yaw)
        dx, dy = self.cx[cand] - x, self.cy[cand] - y
        lx = dx * c + dy * s
        ly = -dx * s + dy * c
        keep = (np.abs(lx) <= length / 2 + margin) & (np.abs(ly) <= width / 2 + margin)
        return cand[keep]

    def toImage(self, values: np.ndarray, fill=np.nan) -> np.ndarray:
        """Scatter ROI values back to a (ny, nx) image (row 0 = ymin)."""
        img = np.full(self.ny * self.nx, fill, dtype=float)
        img[self.roiFlat] = values
        return img.reshape(self.ny, self.nx)


def rasterizePolygon(grid: GridSpec, polygon) -> np.ndarray:
    """Generic polygon-to-grid adapter: ROI indices of cells whose centre is inside."""
    if polygon is None or polygon.is_empty:
        return np.empty(0, dtype=np.int64)
    xmin, ymin, xmax, ymax = polygon.bounds
    cand = grid.candidateCells(xmin, ymin, xmax, ymax)
    if cand.size == 0:
        return cand
    inside = shapely.contains_xy(polygon, grid.cx[cand], grid.cy[cand])
    return cand[inside]


def fanPolygon(origin: np.ndarray, worldAngles: np.ndarray, extents: np.ndarray) -> np.ndarray:
    """Vertices (R, 2) of the star-shaped free-space fan."""
    return np.stack([origin[0] + extents * np.cos(worldAngles),
                     origin[1] + extents * np.sin(worldAngles)], axis=1)


def rasterizeFanPolar(grid: GridSpec, origin: np.ndarray, yaw: float, localAngles: np.ndarray,
                        extents: np.ndarray, cellSubset: np.ndarray | None = None) -> np.ndarray:
    """Fast adapter for a star-shaped fan: boolean mask over ROI cells (or ``cellSubset``)
    of cells within the free extent of the angular sector they fall in."""
    cells = np.arange(grid.numberOfCells) if cellSubset is None else cellSubset
    dx = grid.cx[cells] - origin[0]
    dy = grid.cy[cells] - origin[1]
    dist = np.hypot(dx, dy)
    n = localAngles.size
    step = 2 * np.pi / n
    rel = np.mod(np.arctan2(dy, dx) - yaw - localAngles[0] + step / 2, 2 * np.pi)
    k = np.minimum((rel / step).astype(np.int64), n - 1)
    return dist <= extents[k]


@dataclass
class OccupancyObservation:
    """One vehicle's occupancy map for one sweep (world frame, ROI grid)."""
    agentId: str
    timestamp: float
    frame: int
    codes: np.ndarray                        # (numberOfCells,) int8 in {U, F, O}
    origin: np.ndarray                       # (2,) sensor origin used (estimated pose)
    freePolygon: np.ndarray | None = None   # (R, 2) fan vertices
    occupiedPolygons: list = field(default_factory=list)  # list of (K, 2) arrays

    def counts(self) -> dict:
        return {"unknown": int(np.sum(self.codes == unknownCode)), "free": int(np.sum(self.codes == freeCode)),
                "occupied": int(np.sum(self.codes == occupiedCode))}

    def distances(self, grid: "GridSpec") -> np.ndarray:
        """Sensor-to-cell distance (m) for every ROI cell (derived, not stored)."""
        return np.hypot(grid.cx - self.origin[0], grid.cy - self.origin[1]).astype(np.float32)

    def copy(self) -> "OccupancyObservation":
        return OccupancyObservation(self.agentId, self.timestamp, self.frame, self.codes.copy(),
                                    self.origin.copy(),
                                    None if self.freePolygon is None else self.freePolygon.copy(),
                                    [p.copy() for p in self.occupiedPolygons])


def clusterReturns(points: np.ndarray, order: np.ndarray, gap: float) -> list[np.ndarray]:
    """Group returns that are consecutive in ray order and closer than ``gap`` (m).
    ``order`` gives ray indices (sorted) of ``points``. Returns index arrays into points."""
    if len(points) == 0:
        return []
    clusters: list[list[int]] = [[0]]
    for i in range(1, len(points)):
        adjacent = order[i] - order[i - 1] <= 2
        if adjacent and np.hypot(*(points[i] - points[i - 1])) <= gap:
            clusters[-1].append(i)
        else:
            clusters.append([i])
    # wrap-around merge (ray 359 next to ray 0)
    if len(clusters) > 1:
        first, last = clusters[0], clusters[-1]
        numberOfRaysTotal = order.max() + 1
        if (order[first[0]] + numberOfRaysTotal - order[last[-1]]) <= 2 and \
                np.hypot(*(points[first[0]] - points[last[-1]])) <= gap:
            clusters[0] = last + first
            clusters.pop()
    return [np.array(c) for c in clusters]


def occupiedHull(points: np.ndarray, buffer: float) -> Polygon:
    if len(points) == 1:
        return shapely.Point(points[0]).buffer(buffer, quad_segs=2)
    return MultiPoint([tuple(p) for p in points]).convex_hull.buffer(buffer, quad_segs=2)


def buildOccupancy(agentId: str, timestamp: float, frame: int, grid: GridSpec, origin: np.ndarray,
                    yaw: float, localAngles: np.ndarray, ranges: np.ndarray, groundExtent: np.ndarray,
                    maxRange: float, configuration: dict, ownFootprint: tuple | None = None,
                    keepPolygons: bool = True) -> tuple[OccupancyObservation, list[np.ndarray]]:
    """Build polygon occupancy + ROI grid from one LiDAR sweep.

    Parameters are all *perception-side*: the estimated pose (origin, yaw), the measured
    ranges (inf = no object return) and the measured visible ground extent per ray.
    Returns the observation and the list of ROI object-return clusters (world points),
    which the detector consumes.
    """
    freeMargin = float(configuration.get("freeMargin", 0.3))
    clusterGap = float(configuration.get("clusterGap", 1.0))
    # strictly more than half a cell, so a straight surface on a cell boundary is never missed
    occBuffer = max(float(configuration.get("occupiedBuffer", 0.3)), 0.5 * grid.resolution + 0.02)
    worldAngles = yaw + localAngles
    hasRet = np.isfinite(ranges) & (ranges <= maxRange)
    freeExt = np.minimum(np.where(hasRet, ranges, np.inf), groundExtent)
    freeExt = np.clip(np.minimum(freeExt, maxRange) - freeMargin, 0.0, None)
    freeMask = rasterizeFanPolar(grid, origin, yaw, localAngles, freeExt)
    # object returns inside the ROI (HD-map background filter)
    rayIndex = np.flatnonzero(hasRet)
    points = np.stack([origin[0] + ranges[rayIndex] * np.cos(worldAngles[rayIndex]),
                    origin[1] + ranges[rayIndex] * np.sin(worldAngles[rayIndex])], axis=1) if rayIndex.size else np.zeros((0, 2))
    inRoi = grid.worldToIndex(points[:, 0], points[:, 1]) >= 0 if len(points) else np.zeros(0, bool)
    points, rayIndex = points[inRoi], rayIndex[inRoi]
    clustersIndex = clusterReturns(points, rayIndex, clusterGap)
    codes = np.zeros(grid.numberOfCells, dtype=np.int8)
    codes[freeMask] = freeCode
    occPolys = []
    clusters = []
    for ci in clustersIndex:
        cp = points[ci]
        clusters.append(cp)
        hull = occupiedHull(cp, occBuffer)
        # thin hulls: a half-cell buffer guarantees a connected, at most 1-cell-thick band
        cells = rasterizePolygon(grid, hull)
        codes[cells] = occupiedCode
        if keepPolygons:
            occPolys.append(np.asarray(hull.exterior.coords)[:-1])
    if ownFootprint is not None:
        x, y, fyaw, length, width = ownFootprint
        # near-field blind zone: a roof-mounted LiDAR cannot see the ground right next to its
        # own vehicle, so free space there is Unknown rather than Free
        blind = grid.cellsInBox(x, y, fyaw, length, width, margin=float(configuration.get("blindMargin", 1.0)))
        codes[blind[codes[blind] == freeCode]] = unknownCode
        # the sender knows its own body occupies space ("ego area" in CAD)
        codes[grid.cellsInBox(x, y, fyaw, length, width)] = occupiedCode
    fan = fanPolygon(origin, worldAngles, freeExt).astype(np.float32) if keepPolygons else None
    occPolys = [p.astype(np.float32) for p in occPolys]
    return OccupancyObservation(agentId, timestamp, frame, codes, np.asarray(origin, float), fan, occPolys), clusters


def freePolygonShapely(obs: OccupancyObservation) -> Polygon | None:
    if obs.freePolygon is None:
        return None
    poly = Polygon(obs.freePolygon)
    return poly if poly.is_valid else poly.buffer(0)


def occupiedUnion(obs: OccupancyObservation):
    if not obs.occupiedPolygons:
        return None
    return unary_union([Polygon(p) for p in obs.occupiedPolygons if len(p) >= 3])
