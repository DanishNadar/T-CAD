"""Matplotlib renderers for world state, occupancy layers and CAD conflicts (headless)."""
from __future__ import annotations

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Polygon as MplPolygon

from tcad.perception.geometry import boxCorners
from tcad.perception.occupancy import freeCode, occupiedCode, GridSpec
from tcad.visualization.exporters import conflictColor, consistentColor, probabilisticColor, sensingColor, uncertainColor

codeCmap = ListedColormap(["#3a3a3a", "#cfe3f7", consistentColor])   # unknown, free, occupied


def drawRoads(ax, roadMap) -> None:
    h, rh, ch = roadMap.halfSize, roadMap.roadHalf, roadMap.carriageHalf
    ax.set_facecolor("#1c1e22")
    for x0, y0, w, hh, col in ((-h, -rh, 2 * h, 2 * rh, "#46484e"), (-rh, -h, 2 * rh, 2 * h, "#46484e"),
                               (-h, -ch, 2 * h, 2 * ch, "#34363c"), (-ch, -h, 2 * ch, 2 * h, "#34363c")):
        ax.add_patch(MplPolygon([[x0, y0], [x0 + w, y0], [x0 + w, y0 + hh], [x0, y0 + hh]], closed=True,
                                fc=col, ec="none", zorder=0))
    for b in roadMap.buildingCorners():
        ax.add_patch(MplPolygon(b, closed=True, fc="#5f554b", ec="#7a6e60", zorder=1))
    ax.set_aspect("equal")


def drawLayer(ax, grid: GridSpec, values: np.ndarray, cmap="viridis", vmin=0.0, vmax=1.0, alpha=0.85, zorder=2):
    img = grid.toImage(values.astype(float))
    xmax = grid.xmin + grid.nx * grid.resolution
    ymax = grid.ymin + grid.ny * grid.resolution
    return ax.imshow(np.ma.masked_invalid(img), origin="lower", extent=[grid.xmin, xmax, grid.ymin, ymax],
                     cmap=cmap, vmin=vmin, vmax=vmax, alpha=alpha, zorder=zorder, interpolation="nearest")


def drawCodes(ax, grid: GridSpec, codes: np.ndarray, alpha=0.8):
    return drawLayer(ax, grid, codes.astype(float), codeCmap, 0, 2, alpha)


def drawEntities(ax, entityStates, highlight: set | None = None, labels: bool = True, fontsize=6):
    for s in entityStates:
        if not s.get("active", True) or s["kind"] == "building":
            continue
        c = boxCorners(s["x"], s["y"], s["yaw"], s["length"], s["width"])
        col = {"cav": sensingColor, "traffic": "#d0d0d0", "parked": "#9a9a9a", "obstacle": uncertainColor}.get(s["kind"], "#ccc")
        lw = 2.0 if highlight and s["entityId"] in highlight else 0.8
        ax.add_patch(MplPolygon(c, closed=True, fc="none", ec=col, lw=lw, zorder=5))
        if labels:
            ax.text(s["x"], s["y"] + 2.2, s["entityId"], fontsize=fontsize, color="white", ha="center", zorder=6)


def drawDetections(ax, detections, color=sensingColor, lw=0.8, ls="--"):
    for d in detections:
        c = d.corners()
        ax.add_patch(MplPolygon(c, closed=True, fc="none", ec=color, lw=lw, ls=ls, zorder=4))


def drawLidar(ax, origin, worldAngles, ranges, maxRange, step=4, color=sensingColor):
    for a, r in zip(worldAngles[::step], ranges[::step]):
        rr = r if np.isfinite(r) else maxRange
        ax.plot([origin[0], origin[0] + rr * np.cos(a)], [origin[1], origin[1] + rr * np.sin(a)], color=color,
                lw=0.3, alpha=0.35, zorder=3)
    hit = np.isfinite(ranges)
    ax.scatter(origin[0] + ranges[hit] * np.cos(worldAngles[hit]), origin[1] + ranges[hit] * np.sin(worldAngles[hit]),
               s=1.5, c=color, zorder=4)


def drawCells(ax, grid: GridSpec, cells: np.ndarray, color=conflictColor, size=2.0, label=None):
    if len(cells):
        ax.scatter(grid.cx[cells], grid.cy[cells], s=size, c=color, marker="s", zorder=6, label=label, linewidths=0)


def focus(ax, center=(0.0, 0.0), half=45.0):
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.grid(False)


__all__ = ["drawRoads", "drawLayer", "drawCodes", "drawEntities", "drawDetections", "drawLidar", "drawCells",
           "focus", "codeCmap", "freeCode", "occupiedCode", "probabilisticColor"]
