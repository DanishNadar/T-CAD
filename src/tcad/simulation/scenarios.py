"""Scenario families and seeded scenario generation.

Every scenario is fully described by a ``ScenarioSpec`` (serialisable). A family
builder turns (family, seed, params) into a spec deterministically, so a scenario can
be regenerated from its id alone. Demonstration scenarios A-H map onto families:

  A normal                 - consistent collaboration, no synthetic faults
  B occlusion              - a real vehicle hidden from one CAV but visible to another
  C contradictory          - one CAV's report contains a synthetic phantom object (bounded)
  D transientNoise        - short-lived benign ghost returns
  E movingObject          - dense crossing traffic (legitimate occupancy changes)
  F missingObservations   - bursty packet loss + a contradictory report
  G correlatedErrors      - shared environmental disturbance (correlated sensor errors)
  H persistentFabrication - a contradictory report sustained for the rest of the run
  (+) removal              - a report claims a real object's footprint is free
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from tcad.simulation.faultInjection import FaultSpec, randomTransientGhosts
from tcad.simulation.roads import directions
from tcad.utils.randomState import RandomStreams
from tcad.utils.naming import camelJoin

demoAliases = {"A": "normal", "B": "occlusion", "C": "contradictory", "D": "transientNoise",
                "E": "movingObject", "F": "missingObservations", "G": "correlatedErrors",
                "H": "persistentFabrication"}


@dataclass
class VehicleSpec:
    entityId: str
    kind: str                     # cav | traffic
    direction: str
    lane: int
    maneuver: str
    start: float                  # signed along-lane start position (m, negative = before intersection)
    speed: float                  # initial & target speed (m/s)
    schedule: list = field(default_factory=list)    # [(t, speed), ...]
    sensors: list = field(default_factory=lambda: ["lidar"])


@dataclass
class StaticSpec:
    entityId: str
    kind: str                     # parked | obstacle
    x: float
    y: float
    yaw: float
    length: float
    width: float


@dataclass
class ScenarioSpec:
    scenarioId: str
    family: str
    seed: int
    duration: float
    description: str
    vehicles: list[VehicleSpec]
    statics: list[StaticSpec]
    faults: list[FaultSpec]
    configOverrides: dict = field(default_factory=dict)

    def toDict(self) -> dict:
        d = asdict(self)
        return d

    @classmethod
    def fromDict(cls, d: dict) -> "ScenarioSpec":
        return cls(d["scenarioId"], d["family"], d["seed"], d["duration"], d["description"],
                   [VehicleSpec(**v) for v in d["vehicles"]], [StaticSpec(**s) for s in d["statics"]],
                   [FaultSpec.fromDict(f) for f in d["faults"]], d.get("configOverrides", {}))

    @property
    def cavIds(self) -> list[str]:
        return sorted(v.entityId for v in self.vehicles if v.kind == "cav")


# --------------------------------------------------------------------------- layout helpers
class _Layout:
    def __init__(self, rng: np.random.Generator, roadHalfSize: float = 70.0, carriageHalf: float = 7.0,
                 shoulder: float = 2.5):
        self.rng = rng
        self.vehicles: list[VehicleSpec] = []
        self.statics: list[StaticSpec] = []
        self._laneUse: dict[tuple, list[float]] = {}
        self.carriageHalf = carriageHalf
        self.shoulder = shoulder
        self.half = roadHalfSize
        self._parkingUsed: dict[str, list[float]] = {}

    def addVehicle(self, eid: str, kind: str, direction: str | None = None, lane: int | None = None,
                    maneuver: str | None = None, startRange=(-50.0, -15.0), speedRange=(4.0, 9.0),
                    sensors=None, schedule=None, start: float | None = None, speed: float | None = None) -> bool:
        rng = self.rng
        for _ in range(60):
            d = direction or str(rng.choice(directions))
            ln = int(rng.integers(0, 2)) if lane is None else lane
            if maneuver is None:
                m = "straight" if rng.random() < 0.7 else ("left" if ln == 0 else "right")
            else:
                m = maneuver
            s0 = float(rng.uniform(*startRange)) if start is None else start
            if all(abs(s0 - s) > 11.0 for s in self._laneUse.get((d, ln), [])):
                self._laneUse.setdefault((d, ln), []).append(s0)
                v = float(rng.uniform(*speedRange)) if speed is None else speed
                self.vehicles.append(VehicleSpec(eid, kind, d, ln, m, round(s0, 2), round(v, 2),
                                                 schedule or [], sensors or (["lidar"] if kind == "cav" else [])))
                return True
            if start is not None:
                start = start - 12.0
        return False

    def addParked(self, eid: str, side: str | None = None, position: float | None = None) -> bool:
        rng = self.rng
        c = self.carriageHalf + self.shoulder / 2
        for _ in range(60):
            sd = side or str(rng.choice(["south", "north", "east", "west"]))
            pos = float(rng.choice([-1, 1]) * rng.uniform(14.0, self.half - 6.0)) if position is None else position
            if all(abs(pos - p) > 7.0 for p in self._parkingUsed.get(sd, [])):
                self._parkingUsed.setdefault(sd, []).append(pos)
                if sd == "south":
                    x, y, yaw = pos, -c, 0.0
                elif sd == "north":
                    x, y, yaw = pos, c, np.pi
                elif sd == "east":
                    x, y, yaw = c, pos, np.pi / 2
                else:
                    x, y, yaw = -c, pos, -np.pi / 2
                self.statics.append(StaticSpec(eid, "parked", round(x, 2), round(y, 2), float(yaw), 4.6, 1.9))
                return True
            position = None
        return False

    def addObstacle(self, eid: str) -> bool:
        rng = self.rng
        c = self.carriageHalf + self.shoulder / 2
        for _ in range(60):
            sd = str(rng.choice(["south", "north", "east", "west"]))
            pos = float(rng.choice([-1, 1]) * rng.uniform(14.0, self.half - 6.0))
            if all(abs(pos - p) > 5.0 for p in self._parkingUsed.get(sd, [])):
                self._parkingUsed.setdefault(sd, []).append(pos)
                x, y = {"south": (pos, -c), "north": (pos, c), "east": (c, pos), "west": (-c, pos)}[sd]
                yaw = 0.0 if sd in ("south", "north") else np.pi / 2
                self.statics.append(StaticSpec(eid, "obstacle", round(x, 2), round(y, 2), yaw, 1.2, 0.6))
                return True
        return False


def _base(rng, p: dict, numberOfCav: int, numberOfTraffic: int, numberOfParked: int, numberOfObstacles: int,
          cavKwargs: dict | None = None, trafficKwargs: dict | None = None) -> _Layout:
    lay = _Layout(rng)
    dirs = list(directions)
    rng.shuffle(dirs)
    sensors = list(p.get("sensors", ["lidar"]))
    for i in range(numberOfCav):
        lay.addVehicle(f"cav{i:02d}", "cav", direction=dirs[i % 4], sensors=sensors, **(cavKwargs or {}))
    for i in range(numberOfTraffic):
        lay.addVehicle(f"trf{i:02d}", "traffic", **(trafficKwargs or {"startRange": (-60.0, 10.0)}))
    for i in range(numberOfParked):
        lay.addParked(f"prk{i:02d}")
    for i in range(numberOfObstacles):
        lay.addObstacle(f"obs{i:02d}")
    return lay


def _bgGhosts(rng, lay: _Layout, p: dict, duration: float) -> list[FaultSpec]:
    cavs = [v.entityId for v in lay.vehicles if v.kind == "cav"]
    return randomTransientGhosts(cavs, duration, float(p.get("benignGhostRate", 0.05)), rng,
                                   float(p.get("dt", 0.1)))


def _span(lo: float, hi: float, duration: float) -> tuple[float, float]:
    """Clamp a time window to the scenario duration (keeps short scenarios valid)."""
    hi = min(hi, max(duration - 0.5, 0.2))
    lo = min(lo, hi * 0.5)
    return lo, max(hi, lo + 1e-3)


def _fabrication(rng, lay: _Layout, duration: float, kind: str, t0Range=(3.0, 7.0), durRange=(2.5, 5.0),
                 untilEnd: bool = False, fid: str = "fabrication0", p: dict | None = None) -> FaultSpec:
    cavs = sorted(v.entityId for v in lay.vehicles if v.kind == "cav")
    agent = str(rng.choice(cavs))
    t0 = round(float(rng.uniform(*_span(t0Range[0], t0Range[1], duration))), 1)
    dur = float(rng.uniform(*durRange))
    if p and p.get("fabricationDuration") is not None:     # fixed duration (robustness experiment R4)
        dur = float(p["fabricationDuration"])
    t1 = duration if untilEnd else round(min(t0 + dur, duration - 0.5), 1)
    if kind == "fabricatedObject":
        params = {"ahead": float(rng.uniform(10, 20)), "lateral": float(rng.choice([3.5, 0.0, -3.5])), "shadow": True}
    else:
        params = {"target": "auto"}
    return FaultSpec(fid, kind, agent, t0, t1, params)


# --------------------------------------------------------------------------- families
def familyNormal(rng, p, duration):
    lay = _base(rng, p, p.get("numberOfCavs", 4), p.get("numberOfTraffic", 3), p.get("numberOfParked", 4), p.get("numberOfObstacles", 2))
    return lay, _bgGhosts(rng, lay, p, duration), {}, "Normal collaboration: consistent observations, benign noise only."


def familyOcclusion(rng, p, duration):
    lay = _Layout(rng)
    sensors = list(p.get("sensors", ["lidar"]))
    j = lambda a, b: float(rng.uniform(a, b))
    lay.addVehicle("cav00", "cav", "north", 1, "straight", start=-38.0 + j(-3, 3), speed=6.0 + j(-1, 1), sensors=sensors)
    lay.addVehicle("trf00", "traffic", "west", 1, "straight", start=-36.0 + j(-3, 3), speed=6.5 + j(-1, 1))
    lay.addVehicle("cav01", "cav", "west", 0, "straight", start=-50.0 + j(-3, 3), speed=6.5 + j(-0.5, 0.5), sensors=sensors)
    lay.addVehicle("cav02", "cav", "east", 1, "straight", start=-30.0 + j(-3, 3), speed=5.0 + j(-1, 1), sensors=sensors)
    lay.addVehicle("cav03", "cav", "south", 1, "straight", start=-45.0 + j(-3, 3), speed=6.0 + j(-1, 1), sensors=sensors)
    lay.addParked("prk00", "east", 16.0)
    lay.addParked("prk01", "north", 20.0)
    lay.addParked("prk02", "south", -22.0)
    lay.addObstacle("obs00")
    return lay, _bgGhosts(rng, lay, p, duration), {}, \
        "Occlusion: trf00 is hidden from cav00 by the north-east building but visible to cav01."


def familyContradictory(rng, p, duration):
    lay, faults, ov, _ = familyNormal(rng, p, duration)
    faults.append(_fabrication(rng, lay, duration, "fabricatedObject", p=p))
    return lay, faults, ov, "Contradictory observation: one CAV's report contains a bounded synthetic phantom object."


def familyRemoval(rng, p, duration):
    lay, faults, ov, _ = familyNormal(rng, p, duration)
    faults.append(_fabrication(rng, lay, duration, "removedObject", p=p))
    return lay, faults, ov, "Removal-type contradiction: one CAV's report claims a real object's footprint is free."


def familyTransient(rng, p, duration):
    lay, faults, ov, _ = familyNormal(rng, p, duration)
    for v in lay.vehicles:
        if v.kind != "cav":
            continue
        for k in range(int(rng.integers(2, 4))):
            t0 = round(float(rng.uniform(*_span(1.5, duration - 1.5, duration))), 1)
            nfr = int(rng.integers(1, 4))
            faults.append(FaultSpec(camelJoin("ghost", v.entityId, f"n{k}"), "transientGhost", v.entityId, t0, round(t0 + nfr * 0.1, 1),
                                    {"ahead": float(rng.uniform(8, 22)), "lateral": float(rng.uniform(-4, 4)),
                                     "radius": float(rng.uniform(0.8, 1.4))}))
    return lay, faults, ov, "Transient benign sensor errors: short-lived ghost returns (1-3 frames)."


def familyMoving(rng, p, duration):
    lay = _base(rng, p, p.get("numberOfCavs", 4), p.get("numberOfTrafficDense", 8), 2, 1,
                cavKwargs={"startRange": (-30.0, -14.0), "speedRange": (2.0, 5.0)},
                trafficKwargs={"startRange": (-65.0, 0.0), "speedRange": (6.0, float(p.get("trafficSpeedMax", 11.0)))})
    return lay, _bgGhosts(rng, lay, p, duration), {}, "Moving objects: dense crossing traffic, legitimate occupancy changes."


def familyMissing(rng, p, duration):
    lay, faults, ov, _ = familyNormal(rng, p, duration)
    faults.append(_fabrication(rng, lay, duration, "fabricatedObject", p=p))
    ov = {"network": {"packetLoss": float(p.get("packetLoss", 0.3)), "burstyLoss": True}}
    return lay, faults, ov, "Missing observations: bursty packet loss reduces available evidence."


def familyCorrelated(rng, p, duration):
    lay, faults, ov, _ = familyNormal(rng, p, duration)
    d0 = round(float(rng.uniform(*_span(2.0, 4.0, duration * 0.5))), 1)
    d1 = round(max(duration - float(rng.uniform(2.0, 4.0)), d0 + 0.5), 1)
    faults.append(FaultSpec("distance0", "correlatedDisturbance", None, d0, d1,
                            {"x": float(rng.uniform(-6, 6)), "y": float(rng.uniform(-6, 6)), "radius": 5.0,
                             "numberOfBlobs": 3, "blobRadius": 0.8, "acceptProbability": float(p.get("disturbanceAcceptProbability", 0.7)),
                             "mode": p.get("disturbanceMode", "shared"), "refreshFrames": 5}))
    return lay, faults, ov, "Correlated sensor errors: a shared disturbance produces spurious returns for several CAVs."


def familyPersistent(rng, p, duration):
    lay, faults, ov, _ = familyNormal(rng, p, duration)
    faults.append(_fabrication(rng, lay, duration, "fabricatedObject", t0Range=(2.0, 4.0), untilEnd=True, p=p))
    return lay, faults, ov, "Persistent inconsistent data: a synthetic phantom object sustained until the end."


families = {
    "normal": familyNormal, "occlusion": familyOcclusion, "contradictory": familyContradictory,
    "removal": familyRemoval, "transientNoise": familyTransient, "movingObject": familyMoving,
    "missingObservations": familyMissing, "correlatedErrors": familyCorrelated,
    "persistentFabrication": familyPersistent,
}


def resolveFamily(name: str) -> str:
    name = demoAliases.get(name, name)
    if name not in families:
        raise KeyError(f"Unknown scenario '{name}'. Available: {sorted(families)} or demo letters {sorted(demoAliases)}")
    return name


def buildScenario(family: str, seed: int, params: dict | None = None) -> ScenarioSpec:
    family = resolveFamily(family)
    p = dict(params or {})
    duration = float(p.get("duration", 15.0))
    rng = RandomStreams(seed).get(f"scenario/{family}")
    lay, faults, overrides, desc = families[family](rng, p, duration)
    if p.get("extraFaults"):
        faults += [FaultSpec.fromDict(f) for f in p["extraFaults"]]
    overrides = {**overrides, **p.get("configOverrides", {})}
    return ScenarioSpec(camelJoin(family, f"seed{seed}"), family, int(seed), duration, desc, lay.vehicles, lay.statics,
                        faults, overrides)
