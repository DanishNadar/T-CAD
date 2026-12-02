"""World state and the protected ground-truth representation.

``GroundTruth`` is only for evaluation, labelling and comparison visualisation. It is
held by the engine and written to ``FrameTruth``; perception and model modules have no
reference to it (enforced by tests in tests/unit/testGroundTruthIsolation.py).
"""
from __future__ import annotations

import numpy as np

from tcad.perception.occupancy import GridSpec
from tcad.sensors.base import SceneGeometry
from tcad.simulation.entities import Entity, EntityKind
from tcad.simulation.roads import RoadMap


class World:
    def __init__(self, roadMap: RoadMap, entities: list[Entity]):
        self.roadMap = roadMap
        self.entities: dict[str, Entity] = {}
        for i, corners in enumerate(roadMap.buildingCorners()):
            b = Entity(f"bld{i:02d}", EntityKind.building, 0.0, 0.0, polygon=corners)
            b.x, b.y = float(corners[:, 0].mean()), float(corners[:, 1].mean())
            self.entities[b.entityId] = b
        for e in entities:
            if e.entityId in self.entities:
                raise ValueError(f"duplicate entity id {e.entityId}")
            self.entities[e.entityId] = e

    def sortedEntities(self, activeOnly: bool = True) -> list[Entity]:
        return [self.entities[k] for k in sorted(self.entities) if self.entities[k].active or not activeOnly]

    def sceneGeometry(self) -> SceneGeometry:
        entities = self.sortedEntities()
        ids = [e.entityId for e in entities]
        segs, owners = [], []
        for k, e in enumerate(entities):
            s = e.segments()
            segs.append(s)
            owners.append(np.full(len(s), k, dtype=np.int64))
        return SceneGeometry(np.concatenate(segs) if segs else np.zeros((0, 2, 2)),
                             np.concatenate(owners) if owners else np.zeros(0, dtype=np.int64),
                             ids, [e.stateDict() for e in entities])


class GroundTruth:
    """Ground-truth occupancy over ROI cells (environment / evaluation side only)."""

    def __init__(self, grid: GridSpec):
        self.grid = grid

    def occupancy(self, world: World) -> np.ndarray:
        occ = np.zeros(self.grid.numberOfCells, dtype=bool)
        for e in world.sortedEntities():
            if e.kind == EntityKind.building:
                continue
            occ[self.grid.cellsInBox(e.x, e.y, e.yaw, e.length, e.width)] = True
        return occ

    def entityCells(self, state: dict, margin: float = 0.0) -> np.ndarray:
        return self.grid.cellsInBox(state["x"], state["y"], state["yaw"], state["length"], state["width"], margin)
