"""T-CAD interactive research interface (PyGame).

PyGame is only the visualisation and input layer: every number shown comes from the
same simulation engine and TCADPipeline used by the headless experiments.

Keys (also shown with H):
  1 world  2 vehicle perception  3 LiDAR  4 sensor fusion  5 occupancy (merged)  6 CAD conflicts
  7 Bayesian posterior  8 HMM temporal belief  9 T-CAD anomaly  0 ground-truth comparison
  - communication network  = evaluation diagnostics
  SPACE play/pause   RIGHT step 1 frame   SHIFT+RIGHT step to next sensor/V2V update   LEFT step back
  UP/DOWN playback speed   R reset   N/B next/previous scenario   J/K jump to next/previous alert
  TAB next vehicle   click vehicle = vehicle inspector, click other entity (or SHIFT+click) = entity
  inspector, CTRL+click = inspect a region (grid cell)   mouse wheel zoom, right-drag pan, Z reset view
  L LiDAR rays  G ground-truth overlay  C comm edges  F sensor FOV  D detections  P presentation mode
  S capture frame  E export diagnostic state  V start/stop video frames  W write recorded trace  H help  Q/ESC quit
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pygame

from tcad.evaluation.classification import confusion, rates
from tcad.logging.experimentStore import saveTrace, writeJson
from tcad.models.tcad import configurationIds
from tcad.perception.geometry import boxCorners
from tcad.perception.occupancy import freeCode, occupiedCode, unknownCode
from tcad.simulation.scenarios import demoAliases
from tcad.utils.config import projectRoot
from tcad.visualization.dashboards import (dimColor, whiteColor, Fonts, kvTable, legend, panel, sparkline, text)
from tcad.visualization.exporters import encodeVideo
from tcad.visualization.networkRenderer import drawNetwork
from tcad.utils.naming import camelJoin

viewsByKey = {
    pygame.K_1: ("world", "1 World view"), pygame.K_2: ("perception", "2 Individual vehicle perception"),
    pygame.K_3: ("lidar", "3 LiDAR view"), pygame.K_4: ("fusion", "4 Sensor-fusion view"),
    pygame.K_5: ("occupancy", "5 Occupancy map (merged, CAD)"), pygame.K_6: ("cad", "6 CAD conflict view"),
    pygame.K_7: ("bayes", "7 Bayesian posterior view"), pygame.K_8: ("hmm", "8 CAD-HMM temporal belief"),
    pygame.K_9: ("tcad", "9 T-CAD combined anomaly view"), pygame.K_0: ("gt", "0 Ground-truth comparison"),
    pygame.K_MINUS: ("network", "- Communication network"), pygame.K_EQUALS: ("diagnostics", "= Evaluation diagnostics"),
}
viewTitles = {v[0]: v[1] for v in viewsByKey.values()}
demoOrder = ["A", "B", "C", "D", "E", "F", "G", "H"]


class TCADApp:
    def __init__(self, sessionFactory, configuration: dict, startScenario: str = "C", seed: int = 42, record: bool = False,
                 presentation: bool = False, headless: bool = False):
        self.vcfg = configuration.get("visualization", {})
        self.colors = {k: tuple(v) for k, v in self.vcfg.get("colors", {}).items()}
        self.sessionFactory = sessionFactory
        self.scenarioKey = startScenario
        self.seed = seed
        self.recordTrace = record
        self.presentation = presentation or bool(self.vcfg.get("presentationMode", False))
        if headless:
            os.environ["SDL_VIDEODRIVER"] = "dummy"
        pygame.init()
        self.W, self.H = self.vcfg.get("window", [1600, 960])
        flags = 0
        self.screen = pygame.display.set_mode((self.W, self.H), flags)
        pygame.display.set_caption("T-CAD: Temporal Collaborative Anomaly Detection (CS 528)")
        self.fonts = Fonts(self.vcfg.get("font", "consolas"), 1.15 if self.presentation else 1.0)
        self.vp = pygame.Rect(10, 10, self.vcfg.get("viewportPx", 940), self.vcfg.get("viewportPx", 940))
        self.view = "world"
        self.layers = {"lidar": False, "gt": False, "comm": True, "fov": False, "det": True}
        self.playing = False
        self.speed = 1.0
        self.acc = 0.0
        self.showHelp = False
        self.selected: str | None = None
        self.entity: str | None = None
        self.region: int | None = None
        self.regionHist: list = []
        self.recordingFrames = False
        self.videoDirectory: Path | None = None
        self.videoCount = 0
        self.message = ""
        self.messageT = 0.0
        self._layerCache = {}
        self.timelineRect = pygame.Rect(0, 0, 0, 0)
        self._drag = None
        self.loadSession()

    # ------------------------------------------------------------------ session
    def loadSession(self):
        t0 = time.time()
        self.session = self.sessionFactory(self.scenarioKey, self.seed)
        self.session.step()
        cav = sorted(self.session.current().rec.vehicles)
        self.selected = cav[0] if cav else None
        self.entity = None
        self.region = None
        self.resetView()
        self.flash(f"Loaded {self.session.scenario.get('scenarioId')} in {time.time() - t0:.1f}s")

    def resetView(self):
        self.center = np.array([0.0, 0.0])
        self.scale = self.vp.width / 100.0   # px per metre

    def flash(self, message: str):
        self.message, self.messageT = message, time.time()

    def outDirectory(self) -> Path:
        d = projectRoot / "results" / "replays" / self.session.runId
        d.mkdir(parents=True, exist_ok=True)
        return d

    # ------------------------------------------------------------------ transforms
    def toScreen(self, p) -> tuple[int, int]:
        x = self.vp.centerx + (p[0] - self.center[0]) * self.scale
        y = self.vp.centery - (p[1] - self.center[1]) * self.scale
        return int(x), int(y)

    def toWorld(self, px) -> np.ndarray:
        return np.array([(px[0] - self.vp.centerx) / self.scale + self.center[0],
                         -(px[1] - self.vp.centery) / self.scale + self.center[1]])

    # ------------------------------------------------------------------ main loop
    def run(self):
        clock = pygame.time.Clock()
        fps = int(self.vcfg.get("fps", 30))
        stepsPerS = float(self.vcfg.get("simulationStepsPerSecond", 10))
        running = True
        while running:
            dt = clock.tick(fps) / 1000.0
            for ev in pygame.event.get():
                running = self.handle(ev) and running
            if self.playing:
                self.acc += dt * self.speed * stepsPerS
                n = 0
                while self.acc >= 1.0 and n < 4:
                    self.acc -= 1.0
                    n += 1
                    if not self.advance():
                        self.playing = False
                        self.acc = 0
                        break
                self.acc = min(self.acc, 1.0)
            self.render()
            pygame.display.flip()
        self.onQuit()
        pygame.quit()

    def advance(self) -> bool:
        ok = self.session.step()
        if ok:
            self._afterFrame()
        return ok

    def _afterFrame(self):
        fs = self.session.current()
        if self.region is not None and fs.out is not None:
            self.regionHist.append(self.regionValues(fs))
        if self.recordingFrames:
            self.render()
            pygame.image.save(self.screen, str(self.videoDirectory / f"frame{self.videoCount:05d}.png"))
            self.videoCount += 1

    def onQuit(self):
        if self.recordingFrames:
            self.toggleVideo()
        if self.recordTrace and hasattr(self.session, "trace"):
            self.writeTrace(complete=True)

    # ------------------------------------------------------------------ input
    def handle(self, ev) -> bool:
        if ev.type == pygame.QUIT:
            return False
        if ev.type == pygame.KEYDOWN:
            mods = pygame.key.get_mods()
            k = ev.key
            if k in (pygame.K_ESCAPE, pygame.K_q):
                return False
            if k in viewsByKey:
                self.view = viewsByKey[k][0]
            elif k == pygame.K_SPACE:
                self.playing = not self.playing
            elif k == pygame.K_RIGHT:
                if mods & pygame.KMOD_SHIFT:
                    period = int(self.session.configuration.get("network", {}).get("updatePeriodFrames", 1))
                    for _ in range(max(period, 1)):
                        if not self.advance():
                            break
                        if self.session.current().rec.newMessages:
                            break
                else:
                    self.advance()
            elif k == pygame.K_LEFT:
                self.seek(self.session.index - 1)
            elif k == pygame.K_UP:
                self.speed = min(self.speed * 2, 8.0)
            elif k == pygame.K_DOWN:
                self.speed = max(self.speed / 2, 0.125)
            elif k == pygame.K_r:
                self.seek(0)
            elif k in (pygame.K_n, pygame.K_b):
                i = demoOrder.index(self.scenarioKey) if self.scenarioKey in demoOrder else 0
                self.scenarioKey = demoOrder[(i + (1 if k == pygame.K_n else -1)) % len(demoOrder)]
                if hasattr(self.session, "spec"):
                    self.loadSession()
                else:
                    self.flash("Scenario switching is only available in live mode")
            elif k in (pygame.K_j, pygame.K_k):
                self.jumpEvent(+1 if k == pygame.K_j else -1)
            elif k == pygame.K_TAB:
                cav = sorted(self.session.current().rec.vehicles)
                if cav:
                    i = cav.index(self.selected) if self.selected in cav else -1
                    self.selected = cav[(i + 1) % len(cav)]
                    self.entity = None
            elif k == pygame.K_l:
                self.layers["lidar"] = not self.layers["lidar"]
            elif k == pygame.K_g:
                self.layers["gt"] = not self.layers["gt"]
            elif k == pygame.K_c:
                self.layers["comm"] = not self.layers["comm"]
            elif k == pygame.K_f:
                self.layers["fov"] = not self.layers["fov"]
            elif k == pygame.K_d:
                self.layers["det"] = not self.layers["det"]
            elif k == pygame.K_p:
                self.presentation = not self.presentation
                self.fonts = Fonts(self.vcfg.get("font", "consolas"), 1.15 if self.presentation else 1.0)
            elif k == pygame.K_z:
                self.resetView()
            elif k == pygame.K_h:
                self.showHelp = not self.showHelp
            elif k == pygame.K_s:
                self.capture()
            elif k == pygame.K_e:
                self.exportState()
            elif k == pygame.K_v:
                self.toggleVideo()
            elif k == pygame.K_w:
                self.writeTrace(complete=False)
        elif ev.type == pygame.MOUSEBUTTONDOWN:
            if ev.button == 1:
                if self.vp.collidepoint(ev.pos):
                    self.clickWorld(ev.pos, pygame.key.get_mods())
                elif self.timelineRect.collidepoint(ev.pos):
                    frac = (ev.pos[0] - self.timelineRect.x) / self.timelineRect.w
                    self.seek(int(frac * (self.session.numberOfFrames - 1)))
            elif ev.button == 3:
                self._drag = ev.pos
            elif ev.button in (4, 5) and self.vp.collidepoint(ev.pos):
                self.zoom(1.15 if ev.button == 4 else 1 / 1.15, ev.pos)
        elif ev.type == pygame.MOUSEWHEEL:
            mp = pygame.mouse.get_pos()
            if self.vp.collidepoint(mp):
                self.zoom(1.15 ** ev.y, mp)
        elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 3:
            self._drag = None
        elif ev.type == pygame.MOUSEMOTION and getattr(self, "_drag", None):
            dx, dy = ev.pos[0] - self._drag[0], ev.pos[1] - self._drag[1]
            self.center -= np.array([dx, -dy]) / self.scale
            self._drag = ev.pos
        return True

    def zoom(self, f, pos):
        before = self.toWorld(pos)
        self.scale = float(np.clip(self.scale * f, 2.0, 60.0))
        after = self.toWorld(pos)
        self.center += before - after

    def seek(self, k: int):
        t0 = time.time()
        self.session.seek(k)
        self.regionHist = []
        self.flash(f"t = {self.session.current().rec.time:.1f} s ({time.time() - t0:.1f}s to recompute)")

    def jumpEvent(self, direction: int):
        frames = self.session.alertFrames()
        cur = self.session.index
        cand = [f for f in frames if (f > cur if direction > 0 else f < cur)]
        if not cand and direction > 0:
            # look ahead by simulating forward until the next alert (bounded)
            start = len(self.session.rows)
            while self.session.step():
                self._afterFrame()
                if any(r.get("A5Flag") for r in self.session.rows[start:]):
                    self.flash(f"Alert at t = {self.session.current().rec.time:.1f} s")
                    return
            self.flash("No further alerts in this scenario")
            return
        if not cand:
            self.flash("No earlier alerts")
            return
        self.seek(cand[0] if direction > 0 else cand[-1])

    def clickWorld(self, pos, mods):
        p = self.toWorld(pos)
        fs = self.session.current()
        if mods & pygame.KMOD_CTRL:
            index = int(self.session.grid.worldToIndex(np.array([p[0]]), np.array([p[1]]))[0])
            self.region = index if index >= 0 else None
            self.regionHist = [self.regionValues(fs)] if self.region is not None and fs.out else []
            return
        best, bd = None, 3.0
        for s in fs.truth.entityStates:
            if s["kind"] == "building" or not s["active"]:
                continue
            d = np.hypot(s["x"] - p[0], s["y"] - p[1])
            if d < bd:
                best, bd = s, d
        if best is None:
            return
        if best["kind"] == "cav" and not (mods & pygame.KMOD_SHIFT):
            self.selected, self.entity = best["entityId"], None
        else:
            self.entity = best["entityId"]

    # ------------------------------------------------------------------ actions
    def capture(self):
        d = self.outDirectory() / "captures"
        d.mkdir(exist_ok=True)
        fs = self.session.current()
        p = d / f"{camelJoin(f'frame{fs.rec.frame:04d}', self.view, self.selected)}.png"
        pygame.image.save(self.screen, str(p))
        self.flash(f"Saved {p.relative_to(projectRoot)}")

    def exportState(self):
        fs = self.session.current()
        d = self.outDirectory() / "exports"
        rows = [r for r in self.session.rows if r["frame"] == fs.rec.frame]
        state = {"runId": self.session.runId, "frame": fs.rec.frame, "time": fs.rec.time, "view": self.view,
                 "selectedVehicle": self.selected, "selectedEntity": self.entity, "region": self.region,
                 "reportAssessments": rows, "regionValues": self.regionValues(fs) if self.region is not None else None,
                 "decisionThresholds": {"thresholds": self.session.decision.thresholds,
                                         "strongCad": self.session.decision.strongCad,
                                         "ruleTau4": self.session.decision.ruleTau4,
                                         "source": self.session.decision.source},
                 "note": "label fields are ground truth for evaluation only"}
        writeJson(state, d / f"stateFrame{fs.rec.frame:04d}.json")
        self.flash(f"Exported diagnostic state -> results/replays/{self.session.runId}/exports/")

    def toggleVideo(self):
        if not self.recordingFrames:
            self.videoDirectory = self.outDirectory() / f"videoFrames{int(time.time())}"
            self.videoDirectory.mkdir(parents=True, exist_ok=True)
            self.videoCount = 0
            self.recordingFrames = True
            self.flash("Recording one image per simulation frame (V to stop)")
        else:
            self.recordingFrames = False
            ok, message = encodeVideo(self.videoDirectory, self.videoDirectory.with_suffix(".mp4"), fps=10)
            self.flash(message if ok else f"Frames kept: {self.videoDirectory.name} ({message[:60]})")

    def writeTrace(self, complete: bool):
        if not hasattr(self.session, "trace"):
            self.flash("Replay mode: trace already recorded")
            return
        if complete:
            while len(self.session._cache) < self.session.numberOfFrames:   # finish the scenario (simulation only)
                self.session._produce(len(self.session._cache))
        tr = self.session.trace()
        d = projectRoot / "results" / "experiments" / tr.runId
        saveTrace(tr, d / "trace.pkl.gz")
        from tcad.logging.experimentStore import saveRunConfig
        saveRunConfig(self.session.configuration, d)
        writeJson({"runId": tr.runId, "scenario": tr.scenario, "seed": tr.seed, "numberOfFrames": tr.numberOfFrames,
                    "recordedFrom": "interactive"}, d / "runMetadata.json")
        self.flash(f"Trace written to results/experiments/{tr.runId}/trace.pkl.gz ({tr.numberOfFrames} frames)")
        print(f"Recorded trace: {d / 'trace.pkl.gz'}")

    # ------------------------------------------------------------------ data helpers
    def regionValues(self, fs) -> dict:
        ci = self.region
        eo = fs.out.egos.get(self.selected) if fs.out else None
        if eo is None or ci is None or not eo.grids:
            return {}
        g = eo.grids
        vals = {"time": fs.rec.time, "frame": fs.rec.frame, "regionId": int(ci),
                "x": float(self.session.grid.cx[ci]), "y": float(self.session.grid.cy[ci]),
                "observations": {s: int(c[ci]) for s, c in g["codes"].items()},
                "bayesFull": float(g["bayesFull"][ci]), "hmmFull": float(g["hmmFull"][ci]),
                "hmmEntropy": float(g["hmmEntropy"][ci]),
                "hmmSurprise": float(g["hmmSurprise"][ci]) if g["hmmSurprise"] is not None else float("nan"),
                "looHmm": {j: float(v[ci]) for j, v in g["looHmm"].items()},
                "looBayes": {j: float(v[ci]) for j, v in g["looBayes"].items()},
                "groundTruthOccupied": bool(fs.truth.groundTruthOccupied[ci])}
        return vals

    def positions(self, fs) -> dict:
        return {a: np.array([vf.perception.estimatedPose.x, vf.perception.estimatedPose.y]) for a, vf in fs.rec.vehicles.items()}

    def currentRows(self, fs, ego=None) -> list[dict]:
        return [r for r in self.session.rows if r["frame"] == fs.rec.frame and (ego is None or r["ego"] == ego)]

    # ------------------------------------------------------------------ rendering
    def col(self, name, default=(200, 200, 200)):
        return self.colors.get(name, default)

    def render(self):
        self.screen.fill(self.col("background", (28, 30, 34)))
        fs = self.session.current()
        self.screen.set_clip(self.vp)
        self.drawWorld(fs)
        self.screen.set_clip(None)
        pygame.draw.rect(self.screen, (80, 82, 90), self.vp, 1)
        self.drawSide(fs)
        if self.showHelp:
            self.drawHelp()

    def gridLayer(self, fs, rgba: np.ndarray, key):
        """Blit an (numberOfCells, 4) RGBA layer, cached per (frame, key)."""
        g = self.session.grid
        ck = (fs.rec.frame, key)
        surf = self._layerCache.get(ck)
        if surf is None:
            img = np.zeros((g.ny * g.nx, 4), np.uint8)
            img[g.roiFlat] = rgba
            img = img.reshape(g.ny, g.nx, 4)[::-1]                       # row 0 = top (ymax)
            surf = pygame.image.frombuffer(np.ascontiguousarray(img).tobytes(), (g.nx, g.ny), "RGBA").convert_alpha()
            self._layerCache = {ck: surf}
        x0, y1 = self.toScreen((g.xmin, g.ymin))
        x1, y0 = self.toScreen((g.xmin + g.nx * g.resolution, g.ymin + g.ny * g.resolution))
        w, h = x1 - x0, y1 - y0
        if w <= 0 or h <= 0:
            return
        if w > 6000:
            return
        self.screen.blit(pygame.transform.scale(surf, (w, h)), (x0, y0))

    @staticmethod
    def _rgba(mask, color, alpha):
        out = np.zeros((mask.size, 4), np.uint8)
        out[mask, :3] = color
        out[mask, 3] = alpha if np.isscalar(alpha) else np.asarray(alpha)[mask]
        return out

    def codesRgba(self, codes):
        out = self._rgba(codes == unknownCode, (90, 90, 95), 70)
        f = codes == freeCode
        out[f] = (*self.col("sensing"), 60)
        o = codes == occupiedCode
        out[o] = (*self.col("consistent"), 210)
        return out

    def probabilityRgba(self, p, color, minP=0.02):
        a = np.clip(p, 0, 1)
        out = np.zeros((p.size, 4), np.uint8)
        m = a > minP
        out[m, :3] = color
        out[m, 3] = (40 + 215 * a[m]).astype(np.uint8)
        return out

    def drawRoads(self):
        rm = self.session.roadMap
        h, rh, ch = rm.halfSize, rm.roadHalf, rm.carriageHalf
        def rect(x0, y0, x1, y1, color):
            a, b = self.toScreen((x0, y1)), self.toScreen((x1, y0))
            pygame.draw.rect(self.screen, color, pygame.Rect(a[0], a[1], b[0] - a[0], b[1] - a[1]))
        rect(-h, -rh, h, rh, self.col("shoulder"))
        rect(-rh, -h, rh, h, self.col("shoulder"))
        rect(-h, -ch, h, ch, self.col("road"))
        rect(-ch, -h, ch, h, self.col("road"))
        for b in rm.buildingCorners():
            pygame.draw.polygon(self.screen, self.col("building"), [self.toScreen(p) for p in b])
        for off in (-ch / 2, 0.0, ch / 2):
            col = (200, 190, 80) if off == 0 else (110, 110, 115)
            for sx in (-1, 1):
                pygame.draw.line(self.screen, col, self.toScreen((sx * ch, off)), self.toScreen((sx * h, off)), 1)
                pygame.draw.line(self.screen, col, self.toScreen((off, sx * ch)), self.toScreen((off, sx * h)), 1)

    def drawBox(self, x, y, yaw, l, w, color, width=0):
        points = [self.toScreen(p) for p in boxCorners(x, y, yaw, l, w)]
        pygame.draw.polygon(self.screen, color, points, width)
        return points

    def drawWorld(self, fs):
        self.drawRoads()
        if fs is None:
            return
        rec, truth, out = fs.rec, fs.truth, fs.out
        eo = out.egos.get(self.selected) if out else None
        g = eo.grids if eo else None
        v = self.view
        # ----- occupancy-style layers
        if g:
            if v == "perception":
                self.gridLayer(fs, self.codesRgba(g["codes"][self.selected]), ("codes", self.selected))
            elif v == "occupancy":
                m = g["merged"]
                rgba = self._rgba(m["free"], self.col("sensing"), 60)
                rgba[m["occupied"]] = (*self.col("consistent"), 210)
                rgba[m["conflict"]] = (*self.col("conflict"), 230)
                self.gridLayer(fs, rgba, ("merged", self.selected))
            elif v == "cad":
                m = g["merged"]
                rgba = self._rgba(m["occupied"], self.col("consistent"), 90)
                for j, c in g["cad"].items():
                    rgba[c.conflictCells] = (*self.col("conflict"), 240)
                    rgba[c.spoofCells] = (255, 0, 255, 240)
                    rgba[c.removeCells] = (0, 229, 255, 240)
                self.gridLayer(fs, rgba, ("cad", self.selected))
            elif v == "bayes":
                p = g["bayesFull"]
                rgba = self.probabilityRgba(p, self.col("probabilistic"))
                unc = (p > 0.25) & (p < 0.75)
                rgba[unc] = (*self.col("uncertain"), 200)
                self.gridLayer(fs, rgba, ("bayes", self.selected))
            elif v == "hmm":
                self.gridLayer(fs, self.probabilityRgba(g["hmmFull"], self.col("probabilistic")), ("hmm", self.selected))
            elif v == "tcad":
                cs = out.egos[self.selected].cellScores
                if cs:
                    m = np.max(np.stack([s["A4"] for s in cs.values()]), axis=0)
                    self.gridLayer(fs, self.probabilityRgba(m, self.col("conflict"), 0.05), ("tcad", self.selected))
            elif v == "gt":
                est = g["bayesFull"] >= 0.5
                obs = eo.fused.get("numberOfObs", np.ones_like(est)) > 0 if eo.fused else np.ones_like(est, bool)
                gt = truth.groundTruthOccupied
                rgba = self._rgba(est & gt & obs, self.col("consistent"), 220)
                rgba[est & ~gt & obs] = (*self.col("conflict"), 230)
                rgba[~est & gt] = (*self.col("uncertain"), 200)
                self.gridLayer(fs, rgba, ("gt", self.selected))
        # ----- sensors
        sel = rec.vehicles.get(self.selected)
        showRays = self.layers["lidar"] or v == "lidar"
        if showRays:
            for a, vf in rec.vehicles.items():
                if v != "lidar" and a != self.selected:
                    continue
                sc = vf.sensors.lidar
                if sc is None:
                    continue
                p = vf.perception.estimatedPose
                ang = p.yaw + sc.localAngles
                o = self.toScreen((p.x, p.y))
                step = 2 if a == self.selected else 4
                for k in range(0, len(ang), step):
                    r = sc.ranges[k]
                    rr = float(r) if np.isfinite(r) else float(sc.groundExtent[k])
                    end = self.toScreen((p.x + rr * np.cos(ang[k]), p.y + rr * np.sin(ang[k])))
                    pygame.draw.line(self.screen, (*self.col("sensing"),), o, end, 1) if a == self.selected else \
                        pygame.draw.aaline(self.screen, (50, 90, 160), o, end)
                hit = np.isfinite(sc.ranges)
                for k in np.flatnonzero(hit):
                    q = self.toScreen((p.x + sc.ranges[k] * np.cos(ang[k]), p.y + sc.ranges[k] * np.sin(ang[k])))
                    pygame.draw.circle(self.screen, (120, 190, 255), q, 2)
        if (self.layers["fov"] or v == "fusion") and sel is not None:
            self.drawFov(sel)
        # ----- entities
        flagged = {(r["ego"], r["reporter"]) for r in self.currentRows(fs) if r.get("A5Flag")}
        flaggedRep = {r["reporter"] for r in self.currentRows(fs, self.selected) if r.get("A5Flag")}
        abstainRep = {r["reporter"] for r in self.currentRows(fs, self.selected) if r.get("abstain")}
        for s in truth.entityStates:
            if s["kind"] == "building" or not s["active"]:
                continue
            col = {"cav": self.col("sensing"), "traffic": (190, 190, 195), "parked": (130, 130, 135),
                   "obstacle": self.col("uncertain")}.get(s["kind"], (200, 200, 200))
            points = self.drawBox(s["x"], s["y"], s["yaw"], s["length"], s["width"], col)
            if s["entityId"] == self.selected or s["entityId"] == self.entity:
                pygame.draw.polygon(self.screen, whiteColor, points, 2)
            if s["entityId"] in flaggedRep:
                pygame.draw.polygon(self.screen, self.col("conflict"), points, 3)
                text(self.screen, self.fonts.large, "!", self.toScreen((s["x"], s["y"] + 3.2)), self.col("conflict"), "center")
            elif s["entityId"] in abstainRep:
                pygame.draw.polygon(self.screen, self.col("uncertain"), points, 2)
            if not self.presentation or s["kind"] == "cav":
                text(self.screen, self.fonts.small, s["entityId"], self.toScreen((s["x"], s["y"] + 2.6)), whiteColor, "center")
        if self.layers["gt"] and v not in ("gt",):
            for s in truth.entityStates:
                if s["kind"] != "building" and s["active"]:
                    self.drawBox(s["x"], s["y"], s["yaw"], s["length"], s["width"], (255, 255, 255), 1)
        # ----- detections
        if self.layers["det"] and v in ("perception", "fusion", "lidar", "occupancy", "cad", "world") and sel is not None:
            detections = g["detections"].items() if (g and v in ("occupancy", "cad")) else [(self.selected, sel.perception.detections)]
            for src, dl in detections:
                for d in dl:
                    c = {"lidar": (120, 190, 255), "radar": (0, 220, 220), "camera": (255, 160, 60),
                         "fused": whiteColor, "self": (90, 90, 90)}.get(d.sensor, whiteColor)
                    if src != self.selected:
                        c = (170, 120, 230)
                    self.drawBox(d.x, d.y, d.yaw, d.length, d.width, c, 1)
        # ----- communication
        if (self.layers["comm"] and v in ("world", "network")) or v == "network":
            drawNetwork(self.screen, self.toScreen, rec, self.positions(fs), self.col("sensing"), self.col("conflict"),
                         flagged, 2 if v == "network" else 1)
        if self.region is not None:
            gr = self.session.grid
            c = self.toScreen((gr.cx[self.region], gr.cy[self.region]))
            pygame.draw.circle(self.screen, (255, 255, 0), c, max(int(self.scale * 0.6), 4), 2)
        if v == "diagnostics":
            self.drawDiagnosticsOverlay(fs)
        self.drawViewportLegend()

    def drawFov(self, vf):
        p = vf.perception.estimatedPose
        o = self.toScreen((p.x, p.y))
        configuration = self.session.configuration.get("sensors", {})
        for name, color in (("radar", (0, 200, 200)), ("camera", (255, 160, 60))):
            c = configuration.get(name, {})
            rng, fov = float(c.get("maxRange", 50)), np.deg2rad(float(c.get("fovDeg", 90)))
            arc = [self.toScreen((p.x + rng * np.cos(p.yaw + a), p.y + rng * np.sin(p.yaw + a)))
                   for a in np.linspace(-fov / 2, fov / 2, 24)]
            pygame.draw.lines(self.screen, color, False, [o] + arc + [o], 1)
        for r in vf.sensors.radar:
            a = p.yaw + r.bearing
            pygame.draw.circle(self.screen, (0, 230, 230), self.toScreen((p.x + r.range * np.cos(a), p.y + r.range * np.sin(a))), 4, 1)
        for c in vf.sensors.camera:
            a = p.yaw + c.bearing
            pygame.draw.circle(self.screen, (255, 160, 60), self.toScreen((p.x + c.rangeEstimate * np.cos(a), p.y + c.rangeEstimate * np.sin(a))), 4)
        lid = self.session.configuration.get("sensors", {}).get("lidar", {})
        pygame.draw.circle(self.screen, (60, 100, 170), o, int(float(lid.get("maxRange", 50)) * self.scale), 1)

    def drawViewportLegend(self):
        x, y = self.vp.x + 8, self.vp.bottom - 128
        s = pygame.Surface((300, 120), pygame.SRCALPHA)
        s.fill((20, 20, 24, 200))
        self.screen.blit(s, (x - 4, y - 4))
        legend(self.screen, self.fonts, [(self.col("sensing"), "raw sensing / free space"),
                                         (self.col("consistent"), "occupied (consistent)"),
                                         (self.col("uncertain"), "uncertain evidence / abstain"),
                                         (self.col("conflict"), "contradiction / alert"),
                                         (self.col("probabilistic"), "probabilistic / HMM belief"),
                                         (self.col("unknown"), "unknown / unobserved")], x, y)

    # ------------------------------------------------------------------ side panel
    def drawSide(self, fs):
        x0 = self.vp.right + 12
        w = self.W - x0 - 10
        sp = self.session
        y = panel(self.screen, (x0, 10, w, 92))
        text(self.screen, self.fonts.title, "T-CAD research interface", (x0 + 10, y))
        sc = sp.scenario
        mode = "LIVE" if hasattr(sp, "spec") else "REPLAY"
        letter = {v: k for k, v in demoAliases.items()}.get(sc.get("family"), "")
        text(self.screen, self.fonts.normal, f"{mode} | scenario {letter} {sc.get('scenarioId')} | "
                                            f"t = {fs.rec.time:5.1f} s | frame {fs.rec.frame}/{sp.numberOfFrames - 1}",
             (x0 + 10, y + 30), whiteColor)
        text(self.screen, self.fonts.small, f"{viewTitles[self.view]} | {'PLAY' if self.playing else 'PAUSE'} x{self.speed:g} "
                                           f"| thr: {sp.decision.source} | obs: {sp.om.source}",
             (x0 + 10, y + 52), dimColor)
        body = pygame.Rect(x0, 110, w, 600)
        if self.view == "diagnostics":
            self.drawDiagnosticsPanel(fs, body)
        elif self.entity:
            self.drawEntityInspector(fs, body)
        else:
            self.drawVehicleInspector(fs, body)
        self.drawTimeline(fs, pygame.Rect(x0, 718, w, 232))
        if time.time() - self.messageT < 4:
            text(self.screen, self.fonts.normal, self.message, (self.vp.x + 10, self.vp.y + 8), (255, 230, 120))

    def drawVehicleInspector(self, fs, r):
        a = self.selected
        y = panel(self.screen, r, f"Vehicle inspector: {a}", self.fonts)
        vf = fs.rec.vehicles.get(a)
        if vf is None:
            text(self.screen, self.fonts.small, "vehicle inactive", (r.x + 10, y))
            return
        p = vf.perception
        sm = p.summary
        st = next((s for s in fs.truth.entityStates if s["entityId"] == a), {})
        sens = self.session.configuration.get("sensors", {})
        rows = [("frame / sim time", f"{fs.rec.frame} / {fs.rec.time:.1f} s"),
                ("estimated pose (x, y, yaw)", f"{p.estimatedPose.x:7.2f} {p.estimatedPose.y:7.2f} {np.rad2deg(p.estimatedPose.yaw):6.1f} deg"),
                ("speed (odometry, true)", f"{st.get('speed', float('nan')):.2f} m/s"),
                ("sensors", "+".join(sp for sp in ("lidar", "radar", "camera") if getattr(vf.sensors, sp, None))),
                ("LiDAR returns / detections", f"{sm.get('numberOfLidarReturns')} / {sm.get('numberOfDetections')}"),
                ("mean raw detector confidence", f"{sm.get('meanDetectionConfidence', float('nan')):.2f}"),
                ("local map F/O/U (m^2)", f"{sm.get('free', 0) * 0.25:.0f} / {sm.get('occupied', 0) * 0.25:.0f} / "
                                                        f"{sm.get('unknown', 0) * 0.25:.0f}")]
        if self.layers["gt"]:
            rows.append(("true pose (GT overlay)", f"{st.get('x', np.nan):7.2f} {st.get('y', np.nan):7.2f}"))
        y = kvTable(self.screen, self.fonts, rows, r.x + 10, y, 260)
        _ = sens
        # received reports as assessed by this ego
        y += 6
        text(self.screen, self.fonts.normal, f"Received reports assessed by {a} (this frame)", (r.x + 10, y))
        y += 22
        hdr = f"{'reporter':9s} {'age':>5s} {'A0 m2':>6s} {'corr':>5s} {'A4 m2':>6s} {'surpr':>6s} {'A5':>5s}  outcome"
        text(self.screen, self.fonts.small, hdr, (r.x + 10, y), dimColor)
        y += 18
        for row in self.currentRows(fs, a):
            outc = row.get("A5Outcome", "")
            col = self.col("conflict") if row.get("A5Flag") else (self.col("uncertain") if row.get("abstain") else whiteColor)
            cf = row["corroborationFraction"]
            line = (f"{row['reporter']:9s} {row['messageAge'] * 1e3:4.0f}ms {row['A0Score']:6.1f} "
                    f"{cf if np.isfinite(cf) else float('nan'):5.2f} {row['A4Score']:6.1f} {row['temporalSurprise']:6.1f} "
                    f"{row['A5Score']:5.2f}  {outc}")
            text(self.screen, self.fonts.small, line, (r.x + 10, y), col)
            if self.layers["gt"]:
                text(self.screen, self.fonts.small, "GT:fab" if row.get("label") else "", (r.right - 60, y), (255, 120, 120))
            y += 17
        # how others score this vehicle
        others = [row for row in self.currentRows(fs) if row["reporter"] == a]
        if others:
            y += 4
            numberOfAlert = sum(1 for o in others if o.get("A5Flag"))
            text(self.screen, self.fonts.small, f"This vehicle's report as assessed by {len(others)} other vehicle(s): "
                                               f"{numberOfAlert} alert(s); mean A5 {np.mean([o['A5Score'] for o in others]):.2f}",
                 (r.x + 10, y), self.col("conflict") if numberOfAlert else whiteColor)
            y += 18
        if self.region is not None and fs.out is not None:
            rv = self.regionValues(fs)
            if rv:
                y += 4
                text(self.screen, self.fonts.normal, f"Region {rv['regionId']} at ({rv['x']:.1f}, {rv['y']:.1f}) as seen by {a}",
                     (r.x + 10, y))
                y += 20
                names = {0: "U", 1: "F", 2: "O"}
                obs = " ".join(f"{s}:{names[c]}" for s, c in rv["observations"].items())
                rows = [("observations (U/F/O)", obs[:60]), ("Bayesian P(occ | all)", f"{rv['bayesFull']:.3f}"),
                        ("HMM filtered P(occ)", f"{rv['hmmFull']:.3f}  H={rv['hmmEntropy']:.2f} bit"),
                        ("HMM temporal surprise", f"{rv['hmmSurprise']:.2f} nats"),
                        ("leave-one-out HMM", " ".join(f"{j}:{v:.2f}" for j, v in rv["looHmm"].items())[:60])]
                if self.layers["gt"]:
                    rows.append(("ground truth (eval only)", "occupied" if rv["groundTruthOccupied"] else "free"))
                y = kvTable(self.screen, self.fonts, rows, r.x + 10, y, 200)
        # recent events
        y = max(y + 6, r.y + 470)
        text(self.screen, self.fonts.normal, "Recent alert history", (r.x + 10, y))
        y += 20
        ev = [row for row in self.session.rows if row.get("A5Flag") and (row["ego"] == a or row["reporter"] == a)]
        last = {}
        for row in ev:
            last[(row["ego"], row["reporter"])] = row
        for row in sorted(last.values(), key=lambda q: -q["time"])[:5]:
            text(self.screen, self.fonts.small, f"t={row['time']:5.1f}s  {row['ego']} flagged {row['reporter']}  "
                                               f"A0={row['A0Score']:.1f} A4={row['A4Score']:.1f}", (r.x + 10, y),
                 self.col("conflict"))
            y += 17

    def drawEntityInspector(self, fs, r):
        e = self.entity
        y = panel(self.screen, r, f"Entity inspector: {e}", self.fonts)
        st = next((s for s in fs.truth.entityStates if s["entityId"] == e), None)
        if st is None:
            text(self.screen, self.fonts.small, "entity inactive", (r.x + 10, y))
            return
        hist = [h for h in self.session.entityHist if h["entityId"] == e]
        cur = hist[-1] if hist else {}
        rows = [("kind", st["kind"]), ("true position / speed (GT)", f"({st['x']:.1f}, {st['y']:.1f})  {st['speed']:.1f} m/s")]
        for a in sorted(fs.rec.vehicles):
            if a == e:
                continue
            vis = cur.get(camelJoin("visibility", a), np.nan)
            det = cur.get(camelJoin("detection", a), np.nan)
            err = cur.get(camelJoin("error", a), np.nan)
            s = f"vis {vis:.2f} | " + (f"detected conf {det:.2f}, pos. err {err:.2f} m" if np.isfinite(det) else "not detected")
            rows.append((f"{a}", s))
        if self.selected:
            rows.append((f"HMM P(occ) in box ({self.selected})", f"{cur.get(camelJoin('hmm', self.selected), np.nan):.3f}"))
            rows.append((f"conflict area near ({self.selected})", f"{cur.get(camelJoin('conflict', self.selected), np.nan):.2f} m^2"))
        y = kvTable(self.screen, self.fonts, rows, r.x + 10, y, 260)
        # trajectory in viewport
        points = [self.toScreen((h["x"], h["y"])) for h in hist]
        if len(points) > 1:
            self.screen.set_clip(self.vp)
            pygame.draw.lines(self.screen, (255, 255, 255), False, points, 1)
            self.screen.set_clip(None)
        t = np.array([h["time"] for h in hist])
        cav = sorted(a for a in fs.rec.vehicles if a != e)
        palette = [(66, 135, 245), (46, 160, 67), (230, 180, 30), (220, 50, 47), (140, 80, 200), (0, 200, 200)]
        series = [(t, np.array([h.get(camelJoin("detection", a), np.nan) for h in hist]), palette[i % 6], a) for i, a in enumerate(cav)]
        y += 8
        sparkline(self.screen, (r.x + 10, y, r.w - 20, 80), series, fs.rec.time, 1.0, fonts=self.fonts,
                  title="detection confidence (gaps = not detected)")
        y += 88
        series = [(t, np.array([h.get(camelJoin("visibility", a), np.nan) for h in hist]), palette[i % 6], a) for i, a in enumerate(cav)]
        sparkline(self.screen, (r.x + 10, y, r.w - 20, 70), series, fs.rec.time, 1.0, fonts=self.fonts,
                  title="visibility (GT)")
        y += 78
        if self.selected:
            sparkline(self.screen, (r.x + 10, y, r.w - 20, 70),
                      [(t, np.array([h.get(camelJoin("hmm", self.selected), np.nan) for h in hist]), self.col("probabilistic"), "HMM P(occ)"),
                       (t, np.array([h.get(camelJoin("conflict", self.selected), np.nan) for h in hist]) / 10, self.col("conflict"), "conflict/10")],
                      fs.rec.time, 1.0, fonts=self.fonts, title=f"belief ({self.selected})")

    def drawDiagnosticsPanel(self, fs, r):
        y = panel(self.screen, r, "Evaluation diagnostics (uses ground-truth labels)", self.fonts)
        rows = [q for q in self.session.rows if q["frame"] >= 5]
        if not rows:
            text(self.screen, self.fonts.small, "no rows yet", (r.x + 10, y))
            return
        lab = np.array([q["label"] for q in rows], bool)
        text(self.screen, self.fonts.small, f"report rows so far: {len(rows)}  positives: {int(lab.sum())}  "
                                           f"(frames < 5 excluded as filter warm-up)", (r.x + 10, y), dimColor)
        y += 22
        text(self.screen, self.fonts.small, f"{'config':8s} {'TP':>5s} {'FP':>5s} {'TN':>6s} {'FN':>5s} {'TPR':>6s} {'FPR':>6s}", (r.x + 10, y), dimColor)
        y += 18
        for c in configurationIds:
            f = np.array([bool(q.get(f"{c}Flag")) for q in rows])
            cm = confusion(lab, f)
            rr = rates(cm)
            text(self.screen, self.fonts.small, f"{c:8s} {cm['tp']:5d} {cm['fp']:5d} {cm['tn']:6d} {cm['fn']:5d} "
                                               f"{rr['tpr']:6.3f} {rr['fpr']:6.3f}", (r.x + 10, y))
            y += 18
        y += 10
        text(self.screen, self.fonts.small, "Running values from this single scenario only; see results/ablations for", (r.x + 10, y), dimColor)
        text(self.screen, self.fonts.small, "the multi-scenario test-split evaluation with confidence intervals.", (r.x + 10, y + 16), dimColor)

    def drawDiagnosticsOverlay(self, fs):
        pass

    def drawTimeline(self, fs, r):
        y = panel(self.screen, r, None)
        sp = self.session
        a = self.entity if self.entity else self.selected
        rows = [q for q in sp.rows if q["reporter"] == self.selected]
        t = np.array(sorted({q["time"] for q in rows}))
        def meanSeries(key):
            d = {}
            for q in rows:
                d.setdefault(q["time"], []).append(q[key])
            return np.array([np.mean(d[x]) for x in t]) if len(t) else np.zeros(0)
        shade = None
        if self.layers["gt"] and len(t):
            lab = {}
            for q in rows:
                lab[q["time"]] = max(lab.get(q["time"], 0), q["label"])
            shade = (t, [lab[x] > 0 for x in t])
        thr0 = sp.decision.thresholds.get("A0", np.nan)
        sparkline(self.screen, (r.x + 10, y, r.w - 20, 70),
                  [(t, meanSeries("A0Score"), (200, 200, 200), "A0 CAD"), (t, meanSeries("A4Score"), (176, 58, 140), "A4")],
                  fs.rec.time, threshold=thr0, fonts=self.fonts, title=f"scores of {self.selected}'s reports (mean)", shade=shade)
        y += 76
        sparkline(self.screen, (r.x + 10, y, r.w - 20, 60), [(t, meanSeries("A5Score"), self.col("conflict"), "A5 T-CAD"),
                                                             (t, meanSeries("temporalSurprise") / 50.0, self.col("probabilistic"), "surprise/50")],
                  fs.rec.time, threshold=1.0, fonts=self.fonts, shade=shade)
        y += 66
        tl = pygame.Rect(r.x + 10, y + 4, r.w - 20, 18)
        self.timelineRect = tl
        pygame.draw.rect(self.screen, (50, 52, 58), tl)
        n = max(sp.numberOfFrames - 1, 1)
        for f in sp.alertFrames():
            xx = tl.x + int(f / n * tl.w)
            pygame.draw.line(self.screen, self.col("conflict"), (xx, tl.y), (xx, tl.bottom), 1)
        xx = tl.x + int(sp.index / n * tl.w)
        pygame.draw.rect(self.screen, whiteColor, (xx - 2, tl.y - 3, 4, tl.h + 6))
        text(self.screen, self.fonts.small, "click timeline to jump | red ticks = T-CAD alerts | J/K next/prev alert",
             (tl.x, tl.bottom + 4), dimColor)
        _ = a

    def drawHelp(self):
        lines = (__doc__ or "").strip().splitlines()
        s = pygame.Surface((self.vp.w - 40, 26 + 19 * len(lines)), pygame.SRCALPHA)
        s.fill((10, 10, 12, 230))
        self.screen.blit(s, (self.vp.x + 20, self.vp.y + 40))
        for i, ln in enumerate(lines):
            text(self.screen, self.fonts.small, ln, (self.vp.x + 32, self.vp.y + 50 + 19 * i))


def renderFramesHeadless(session, frames: range, outDirectory: Path, view: str = "world", selected: str | None = None,
                           configuration: dict | None = None) -> int:
    """Render frames of a session to numbered PNGs without opening a window."""
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    app = TCADApp.__new__(TCADApp)
    configuration = configuration or session.configuration
    app.vcfg = configuration.get("visualization", {})
    app.colors = {k: tuple(v) for k, v in app.vcfg.get("colors", {}).items()}
    pygame.init()
    app.W, app.H = app.vcfg.get("window", [1600, 960])
    app.screen = pygame.display.set_mode((app.W, app.H))
    app.presentation = True
    app.fonts = Fonts(app.vcfg.get("font", "consolas"), 1.15)
    app.vp = pygame.Rect(10, 10, app.vcfg.get("viewportPx", 940), app.vcfg.get("viewportPx", 940))
    app.view = view
    app.layers = {"lidar": False, "gt": False, "comm": True, "fov": False, "det": True}
    app.playing, app.speed, app.showHelp = False, 1.0, False
    app.session = session
    app.entity, app.region, app.regionHist = None, None, []
    app.message, app.messageT = "", 0.0
    app._layerCache = {}
    app.timelineRect = pygame.Rect(0, 0, 0, 0)
    app.resetView()
    outDirectory.mkdir(parents=True, exist_ok=True)
    session.seek(frames.start)
    app.selected = selected or sorted(session.current().rec.vehicles)[0]
    n = 0
    for k in frames:
        if k > session.index:
            session.seek(k)
        app.render()
        pygame.image.save(app.screen, str(outDirectory / f"frame{n:05d}.png"))
        n += 1
    pygame.quit()
    return n
