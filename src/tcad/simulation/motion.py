"""Deterministic kinematic motion: path following, car following and intersection yielding.

Vehicles follow precomputed lane paths at a scheduled target speed. They slow to keep
``minGap`` behind any entity in a forward corridor, and yield at the intersection box
to cross-axis traffic that is already inside it (or closer to it). No dynamics, no
randomness: identical inputs give identical trajectories.
"""
from __future__ import annotations

import numpy as np

from tcad.simulation.entities import Entity, EntityKind


def scheduledTargetSpeed(entity: Entity, t: float) -> float:
    target = entity.targetSpeed
    for ev in entity.schedule:
        evT, evV = (ev.t, ev.speed) if hasattr(ev, "t") else ev
        if t >= evT:
            target = evV
    return target


def corridorGap(entity: Entity, others: list[Entity], lookahead: float, halfWidth: float) -> float:
    """Bumper-to-bumper distance (m) to the nearest entity inside the forward corridor."""
    c, s = np.cos(entity.yaw), np.sin(entity.yaw)
    best = np.inf
    for o in others:
        if o is entity or not o.active or o.kind == EntityKind.building:
            continue
        dx, dy = o.x - entity.x, o.y - entity.y
        lx = dx * c + dy * s
        ly = -dx * s + dy * c
        if 0.0 < lx < lookahead and abs(ly) < halfWidth + o.width / 2:
            best = min(best, lx - entity.length / 2 - o.length / 2)
    return best


def _boxInterval(entity: Entity, boxHalf: float) -> tuple[float, float]:
    path = entity.path
    if not hasattr(path, "_boxInterval"):
        inside = (np.abs(path.points[:, 0]) <= boxHalf + 1.0) & (np.abs(path.points[:, 1]) <= boxHalf + 1.0)
        index = np.flatnonzero(inside)
        path._boxInterval = (float(path.cum[index[0]]), float(path.cum[index[-1]])) if index.size else (np.inf, np.inf)
    return path._boxInterval


def _axis(entity: Entity) -> str:
    name = entity.path.name if entity.path is not None else ""
    return "ew" if name.startswith(("east", "west")) else "ns"


def advanceEntities(entities: list[Entity], t: float, dt: float, configuration: dict) -> None:
    """Advance all moving entities from time t to t + dt (in place, deterministic order)."""
    lookahead = float(configuration.get("lookahead", 10.0))
    minGap = float(configuration.get("minGap", 2.0))
    headway = float(configuration.get("timeHeadway", 1.0))
    maxAccel = float(configuration.get("maxAccel", 3.0))
    boxHalf = float(configuration.get("intersectionHalf", 7.0))
    approach = float(configuration.get("approachZone", 10.0))
    movers = sorted([e for e in entities if e.path is not None and e.active], key=lambda e: e.entityId)
    state = {}
    for e in movers:
        sIn, sOut = _boxInterval(e, boxHalf)
        front = e.s + e.length / 2
        state[e.entityId] = {"inBox": (front >= sIn) and (e.s - e.length / 2 <= sOut),
                              "dist": (sIn - front) if front < sIn else -1.0, "axis": _axis(e)}
    newSpeeds = {}
    for e in movers:
        target = scheduledTargetSpeed(e, t)
        gap = corridorGap(e, entities, lookahead, halfWidth=1.2)
        if np.isfinite(gap):
            target = min(target, max(0.0, (gap - minGap) / headway))
        me = state[e.entityId]
        if 0.0 <= me["dist"] < approach:
            conflict = False
            for o in movers:
                st = state[o.entityId]
                if o is e or st["axis"] == me["axis"]:
                    continue
                if st["inBox"] or (0.0 <= st["dist"] < approach and (st["dist"], o.entityId) < (me["dist"], e.entityId)):
                    conflict = True
                    break
            if conflict:
                target = min(target, max(0.0, (me["dist"] - 1.0) / headway))
        dv = float(np.clip(target - e.speed, -2 * maxAccel * dt, maxAccel * dt))
        newSpeeds[e.entityId] = max(0.0, e.speed + dv)
    for e in movers:
        e.speed = newSpeeds[e.entityId]
        e.s += e.speed * dt
        if e.s >= e.path.length - 0.5:
            if e.kind == EntityKind.cav:      # CAVs stop at the end of their route
                e.s = e.path.length - 0.5
                e.speed = 0.0
                e.targetSpeed = 0.0
                e.schedule = []
            else:                             # other traffic leaves the world
                e.active = False
        e.syncToPath()
