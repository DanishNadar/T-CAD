"""Road network: a four-way intersection of two divided roads (right-hand traffic).

All geometry is in world metres. The drivable region of interest (ROI = road plus
parking shoulders) is public HD-map knowledge: perception may use it (the original
paper filters background LiDAR points with HD maps), but it carries no information
about what currently occupies the road.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

directions = ("east", "west", "north", "south")   # direction of travel
heading = {"east": 0.0, "north": np.pi / 2, "west": np.pi, "south": -np.pi / 2}
_ccwOrder = ["east", "north", "west", "south"]


@dataclass
class Path:
    """Dense polyline parameterised by arc length s (m)."""
    points: np.ndarray
    name: str = ""
    cum: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        seg = np.diff(self.points, axis=0)
        self.cum = np.concatenate([[0.0], np.cumsum(np.hypot(seg[:, 0], seg[:, 1]))])

    @property
    def length(self) -> float:
        return float(self.cum[-1])

    def pointAt(self, s: float) -> np.ndarray:
        s = float(np.clip(s, 0.0, self.length))
        return np.array([np.interp(s, self.cum, self.points[:, 0]),
                         np.interp(s, self.cum, self.points[:, 1])])

    def headingAt(self, s: float) -> float:
        s = float(np.clip(s, 0.0, self.length))
        i = int(np.clip(np.searchsorted(self.cum, s, side="right") - 1, 0, len(self.points) - 2))
        d = self.points[i + 1] - self.points[i]
        return float(np.arctan2(d[1], d[0]))

    def closestS(self, p: np.ndarray) -> float:
        d = np.hypot(self.points[:, 0] - p[0], self.points[:, 1] - p[1])
        return float(self.cum[int(np.argmin(d))])


def densify(points: list[np.ndarray], step: float = 0.25) -> np.ndarray:
    out = [np.asarray(points[0], dtype=float)]
    for a, b in zip(points[:-1], points[1:]):
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = max(int(np.ceil(np.hypot(*(b - a)) / step)), 1)
        for k in range(1, n + 1):
            out.append(a + (b - a) * k / n)
    return np.array(out)


@dataclass
class RoadMap:
    halfSize: float = 70.0
    laneWidth: float = 3.5
    lanesPerDirection: int = 2
    shoulderWidth: float = 2.5
    buildingMargin: float = 3.0

    def __post_init__(self):
        self.carriageHalf = self.laneWidth * self.lanesPerDirection
        self.roadHalf = self.carriageHalf + self.shoulderWidth
        h, rh = self.halfSize, self.roadHalf
        self.horizontalRoad = box(-h, -rh, h, rh)
        self.verticalRoad = box(-rh, -h, rh, h)
        self.roiPolygon = unary_union([self.horizontalRoad, self.verticalRoad])
        self.intersectionBox = box(-self.carriageHalf, -self.carriageHalf,
                                    self.carriageHalf, self.carriageHalf)
        b0 = rh + self.buildingMargin
        b1 = h - 2.0
        self.buildings = []
        for sx in (-1, 1):
            for sy in (-1, 1):
                xs = sorted([sx * b0, sx * b1])
                ys = sorted([sy * b0, sy * b1])
                self.buildings.append(box(xs[0], ys[0], xs[1], ys[1]))

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return (-self.halfSize, -self.halfSize, self.halfSize, self.halfSize)

    def laneOffset(self, lane: int) -> float:
        """Lateral offset (m, right of the road centre line) of a lane centre.
        lane 0 = inner (left) lane, lane 1 = outer (right) lane."""
        return self.laneWidth * (lane + 0.5)

    def lanePoint(self, direction: str, lane: int, along: float) -> np.ndarray:
        """Point on a lane centre at signed position ``along`` (m) in the travel direction,
        measured from the intersection centre."""
        off = self.laneOffset(lane)
        if direction == "east":
            return np.array([along, -off])
        if direction == "west":
            return np.array([-along, off])
        if direction == "north":
            return np.array([off, along])
        return np.array([-off, -along])

    def makePath(self, direction: str, lane: int = 1, maneuver: str = "straight",
                  start: float | None = None, end: float | None = None) -> Path:
        """Lane-following path; ``maneuver`` in {straight, right, left}."""
        h = self.halfSize
        start = -h + 1.0 if start is None else float(start)
        end = h - 1.0 if end is None else float(end)
        if maneuver == "straight":
            points = [self.lanePoint(direction, lane, start), self.lanePoint(direction, lane, end)]
            return Path(densify(points), name=f"{direction}-L{lane}-straight")
        i = _ccwOrder.index(direction)
        if maneuver == "right":
            outDirectory, outLane = _ccwOrder[(i - 1) % 4], lane
        elif maneuver == "left":
            outDirectory, outLane = _ccwOrder[(i + 1) % 4], lane
        else:
            raise ValueError(f"unknown maneuver {maneuver}")
        pEntry = self.lanePoint(direction, lane, -self.carriageHalf)
        pExit = self.lanePoint(outDirectory, outLane, self.carriageHalf)
        hdIn, hdOut = heading[direction], heading[outDirectory]
        fwdIn = np.array([np.cos(hdIn), np.sin(hdIn)])
        fwdOut = np.array([np.cos(hdOut), np.sin(hdOut)])
        # quadratic Bezier through the corner point (intersection of the two lane lines)
        a = np.array([fwdIn, -fwdOut]).T
        try:
            tt = np.linalg.solve(a, pExit - pEntry)
            corner = pEntry + fwdIn * tt[0]
        except np.linalg.LinAlgError:
            corner = (pEntry + pExit) / 2
        curve = [(1 - u) ** 2 * pEntry + 2 * (1 - u) * u * corner + u ** 2 * pExit
                 for u in np.linspace(0, 1, 30)]
        pFar = self.lanePoint(outDirectory, outLane, end)
        points = [self.lanePoint(direction, lane, start)] + curve + [pFar]
        return Path(densify(points), name=f"{direction}-L{lane}-{maneuver}")

    def parkingSpot(self, side: str, position: float) -> tuple[float, float, float]:
        """(x, y, yaw) of a parallel-parking spot on a shoulder.
        side: south/north shoulders of the horizontal road, west/east of the vertical road."""
        c = self.carriageHalf + self.shoulderWidth / 2
        if side == "south":
            return (float(position), -c, 0.0)
        if side == "north":
            return (float(position), c, float(np.pi))
        if side == "east":
            return (c, float(position), float(np.pi / 2))
        if side == "west":
            return (-c, float(position), float(-np.pi / 2))
        raise ValueError(side)

    def inRoi(self, x: float, y: float) -> bool:
        return (abs(y) <= self.roadHalf or abs(x) <= self.roadHalf) and \
            abs(x) <= self.halfSize and abs(y) <= self.halfSize

    def roiPolygons(self) -> list[Polygon]:
        return [self.horizontalRoad, self.verticalRoad]

    def buildingCorners(self) -> list[np.ndarray]:
        return [np.array(b.exterior.coords)[:-1] for b in self.buildings]
