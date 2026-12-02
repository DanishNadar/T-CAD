"""Publication-style research figures generated ONLY from saved experiment outputs.

Every figure function returns a manifest entry describing its data provenance and
whether it is ``measured`` (computed from recorded simulation data), ``illustrative``
(diagram annotated with measured parameters) or ``architectural`` (system diagram).
Missing inputs produce a clearly marked placeholder entry instead of invented data.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from tcad.evaluation.classification import auroc
from tcad.evaluation.statistics import clusterBootstrap
from tcad.logging.experimentStore import loadTrace
from tcad.models.observationModel import ObservationModel
from tcad.models.tcad import configurationIds, DecisionLayer, TCADPipeline
from tcad.perception.occupancy import occupiedCode
from tcad.simulation.engine import makeGrid, makeRoadMap
from tcad.utils.config import projectRoot
from tcad.visualization.exporters import (configColors, conflictColor, consistentColor, probabilisticColor, sensingColor, uncertainColor,
                                          unknownColor as GRAY, provenance, saveFigure)
from tcad.visualization.occupancyRenderer import (drawCells, drawCodes, drawDetections, drawEntities, drawLayer,
                                                   drawLidar, drawRoads, focus)
from tcad.utils.naming import splitCamel

R = projectRoot / "results"


class FigureContext:
    def __init__(self, outDirectory: Path, formats=("png", "svg", "pdf"), dpi=200):
        self.out = Path(outDirectory)
        self.formats = formats
        self.dpi = dpi
        self.manifest: list[dict] = []

    def save(self, fig, name: str, *, kind: str, description: str, metrics: str, experiment: str, scenario: str = "",
             entity: str = "", slide: str = "", section: str = "results") -> None:
        paths = saveFigure(fig, self.out / name, self.formats, self.dpi)
        try:
            rel = str(paths[0].resolve().relative_to(projectRoot))
        except ValueError:
            rel = str(paths[0])
        self.manifest.append({"filePath": rel, "figure": name, "kind": kind,
                              "experimentId": experiment, "scenarioId": scenario, "vehicleOrEntity": entity,
                              "description": description, "metrics": metrics, "suggestedSlide": slide,
                              "section": section, "formats": ",".join(self.formats)})

    def missing(self, name: str, reason: str) -> None:
        self.manifest.append({"filePath": "", "figure": name, "kind": "missing", "experimentId": "",
                              "scenarioId": "", "vehicleOrEntity": "", "description": f"NOT GENERATED: {reason}",
                              "metrics": "", "suggestedSlide": "", "section": "", "formats": ""})


# ------------------------------------------------------------------------------- data helpers
def _testTrace(family: str) -> tuple[Path | None, object]:
    for d in sorted((R / "experiments").glob(f"test{family}S*")):
        if (d / "trace.pkl.gz").exists():
            return d, loadTrace(d / "trace.pkl.gz")
    return None, None


def _replay(trace, upto: int, keepFrom: int = 0):
    configuration = trace.config
    rm = makeRoadMap(configuration)
    g = makeGrid(configuration, rm)
    from tcad.models.observationModel import loadObservationModel
    om = loadObservationModel(configuration, projectRoot)
    dd = R / "ablations" / "decision" / "main"
    dec = DecisionLayer.load(dd) if (dd / "thresholds.json").exists() else DecisionLayer.default(configuration)
    pipe = TCADPipeline(g, configuration, om, dec, keepGrids=True)
    outs = {}
    for k, rec in enumerate(trace.frames[:upto + 1]):
        o = pipe.step(rec)
        if k >= keepFrom:
            outs[k] = o
    return outs, g, rm, dec


def _read(p: Path) -> pd.DataFrame | None:
    return pd.read_csv(p) if p.exists() else None


def _box(ax, xy, w, h, label, color, fs=8.5, sub=None):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.02,rounding_size=0.02", fc=color, ec="#333", lw=1, alpha=0.9))
    ax.text(xy[0] + w / 2, xy[1] + h / 2 + (0.018 if sub else 0), label, ha="center", va="center", fontsize=fs, weight="bold")
    if sub:
        ax.text(xy[0] + w / 2, xy[1] + h / 2 - 0.03, sub, ha="center", va="center", fontsize=6.8)


def _arrow(ax, a, b, color="#333", text=None):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color=color, lw=1.2))
    if text:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.015, text, fontsize=6.5, ha="center", color=color)


# ------------------------------------------------------------------------------- 1, 6, 7, 8 diagrams
def fig01Architecture(ctx: FigureContext):
    fig, ax = plt.subplots(figsize=(12, 6.2))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    _box(ax, (0.02, 0.70), 0.17, 0.2, "Simulation", "#e8eef7", sub="world, motion, scenarios,\nground truth (protected)")
    _box(ax, (0.02, 0.40), 0.17, 0.2, "Synthetic sensors", "#dbe8fb", sub="2D ray-cast LiDAR,\nradar, camera detector")
    _box(ax, (0.02, 0.10), 0.17, 0.2, "Fault injection", "#fbe3e3", sub="bounded synthetic\ncontradictions + benign faults")
    _box(ax, (0.25, 0.40), 0.17, 0.2, "Local perception", "#dbe8fb", sub="per vehicle: polygon map ->\nROI grid, detections, tracks")
    _box(ax, (0.47, 0.40), 0.15, 0.2, "V2V network", "#eeeeee", sub="discrete-event delay,\nloss, ordering, clock error")
    _box(ax, (0.67, 0.72), 0.14, 0.17, "Sync / align", "#eeeeee", sub="motion compensation")
    _box(ax, (0.67, 0.50), 0.14, 0.17, "CAD (A0)", "#dddddd", sub="occupancy + spoof +\nremove checks")
    _box(ax, (0.67, 0.28), 0.14, 0.17, "Bayesian LOO", "#e6dcf4", sub="calibrated likelihoods,\ntempered fusion")
    _box(ax, (0.67, 0.06), 0.14, 0.17, "CAD-HMM", "#d9c8f0", sub="forward filters,\ntemporal surprise")
    _box(ax, (0.865, 0.38), 0.125, 0.24, "T-CAD decision", "#f6d0cd", sub="rule / logistic layer,\nCAD alert preserved,\nabstention")
    _box(ax, (0.25, 0.72), 0.37, 0.17, "Evaluation & logging (ground truth allowed here only)", "#fff4d6",
         sub="labels, metrics, bootstrap CIs,\nper-vehicle / per-entity exports, figures, PyGame UI")
    for a, b in (((0.19, 0.5), (0.25, 0.5)), ((0.42, 0.5), (0.47, 0.5)), ((0.62, 0.5), (0.67, 0.80)),
                 ((0.74, 0.72), (0.74, 0.67)), ((0.74, 0.50), (0.74, 0.45)), ((0.74, 0.28), (0.74, 0.23)),
                 ((0.81, 0.58), (0.865, 0.52)), ((0.81, 0.36), (0.865, 0.46)), ((0.81, 0.14), (0.865, 0.42)),
                 ((0.19, 0.2), (0.47, 0.44))):
        _arrow(ax, a, b)
    _arrow(ax, (0.1, 0.70), (0.1, 0.60), conflictColor, "")
    ax.text(0.5, 0.97, "T-CAD system architecture: models never read ground truth; it flows only to evaluation",
            ha="center", fontsize=12, weight="bold")
    provenance(fig, "architectural diagram of the implemented code base (src/tcad)")
    ctx.save(fig, "fig01SystemArchitecture", kind="architectural", description="Module and data-flow architecture",
             metrics="-", experiment="-", slide="3/6", section="overview")


def fig06HmmDiagram(ctx: FigureContext):
    p = projectRoot / "data" / "calibration" / "observationModel.json"
    om = ObservationModel.load(p) if p.exists() else None
    p01 = om.pFreeToOcc if om else np.nan
    p10 = om.pOccToFree if om else np.nan
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    for x, lab, col in ((0.25, "Free", "#cfe3f7"), (0.75, "Occupied", "#c8e6c9")):
        ax.add_patch(plt.Circle((x, 0.55), 0.12, fc=col, ec="#333"))
        ax.text(x, 0.55, lab, ha="center", va="center", fontsize=12, weight="bold")
    ax.add_patch(FancyArrowPatch((0.36, 0.62), (0.64, 0.62), connectionstyle="arc3,rad=-0.3", arrowstyle="-|>", mutation_scale=15))
    ax.add_patch(FancyArrowPatch((0.64, 0.48), (0.36, 0.48), connectionstyle="arc3,rad=-0.3", arrowstyle="-|>", mutation_scale=15))
    ax.text(0.5, 0.80, f"p01 = {p01:.4f} / frame", ha="center", fontsize=10)
    ax.text(0.5, 0.30, f"p10 = {p10:.4f} / frame", ha="center", fontsize=10)
    ax.text(0.08, 0.80, f"stay {1 - p01:.4f}", fontsize=9)
    ax.text(0.80, 0.80, f"stay {1 - p10:.4f}", fontsize=9)
    ax.text(0.5, 0.10, "Observations z in {Unknown, Free, Occupied} are emissions (Unknown = no evidence);\n"
            "emission P(z | X, distance) from the calibrated observation model; frame = 0.1 s",
            ha="center", fontsize=8.5)
    ax.set_title("CAD-HMM two-state occupancy model (transition probabilities learned on the calibration split)")
    provenance(fig, "parameters from data/calibration/observationModel.json (calibration split only)")
    ctx.save(fig, "fig06HmmStateTransition", kind="illustrative", description="HMM states with learned transitions",
             metrics="p01, p10", experiment="calibration", slide="6", section="cadHmm")


def fig07BayesDiagram(ctx: FigureContext):
    p = projectRoot / "data" / "calibration" / "observationModel.json"
    om = ObservationModel.load(p) if p.exists() else None
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    for i, (name, col) in enumerate((("ego map  z_ego", "#dbe8fb"), ("report k  z_k", "#dbe8fb"), ("report m  z_m", "#dbe8fb"))):
        _box(ax, (0.03, 0.70 - i * 0.25), 0.2, 0.15, name, col)
        _arrow(ax, (0.23, 0.775 - i * 0.25), (0.40, 0.52))
    _box(ax, (0.03, -0.02 + 0.0), 0.2, 0.12, "report j  z_j (under test)", "#f6d0cd")
    _box(ax, (0.40, 0.40), 0.24, 0.25, "Leave-j-out fusion", "#e6dcf4",
         sub=f"logit P = logit(pi) + a(n) sum LLR_i\na(n) = 1/(1+(n-1) rho)\npi = {om.priorOccupied:.3f}, rho = {om.rho:.2f}" if om else "")
    _box(ax, (0.72, 0.40), 0.25, 0.25, "Corroboration of z_j", "#f6d0cd",
         sub="evidence e = excess of P(not claimed)\nover the prior; weighted by\ncredibility of j's own claim")
    _arrow(ax, (0.64, 0.525), (0.72, 0.525))
    _arrow(ax, (0.23, 0.04), (0.84, 0.40), conflictColor, "j is excluded from its own corroboration")
    ax.set_title("Bayesian multi-vehicle corroboration (A2): a report never validates itself")
    provenance(fig, "illustrative; numeric parameters from data/calibration/observationModel.json")
    ctx.save(fig, "fig07BayesianCorroboration", kind="illustrative", description="Leave-one-agent-out Bayesian corroboration",
             metrics="prior, rho", experiment="calibration", slide="5", section="sensorFusion")


def fig08TcadArchitecture(ctx: FigureContext):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    items = [("A0 CAD conflict area", "#dddddd"), ("A1 calibrated weighting", "#dbe8fb"), ("A2 Bayesian LOO", "#e6dcf4"),
             ("A3 CAD-HMM (per source)", "#d9c8f0"), ("A4 Bayes + HMM (LOO temporal)", "#cdb4ea")]
    for i, (lab, col) in enumerate(items):
        _box(ax, (0.03, 0.82 - i * 0.18), 0.3, 0.13, lab, col, fs=8)
        _arrow(ax, (0.33, 0.885 - i * 0.18), (0.45, 0.5))
    _box(ax, (0.45, 0.32), 0.22, 0.36, "Evidence features", "#fff4d6",
         sub="scores, temporal surprise,\nentropy, corroboration fraction,\n#independent observers, overlap")
    _box(ax, (0.74, 0.58), 0.23, 0.22, "A5 rule", "#f6d0cd", sub="strong CAD alert OR A4 >= tau\n(abstain if overlap < min)")
    _box(ax, (0.74, 0.22), 0.23, 0.22, "A5-LR", "#f6d0cd", sub="L2 logistic regression\n(train split) + strong-CAD override")
    _arrow(ax, (0.67, 0.55), (0.74, 0.69)); _arrow(ax, (0.67, 0.45), (0.74, 0.33))
    ax.set_title("T-CAD decision architecture (thresholds frozen on the validation split)")
    provenance(fig, "architectural diagram of src/tcad/models/tcad.py")
    ctx.save(fig, "fig08TcadArchitecture", kind="architectural", description="T-CAD evidence combination",
             metrics="-", experiment="-", slide="6", section="tcad")


# ------------------------------------------------------------------------------- world / sensing (measured)
def fig02WorldOverview(ctx: FigureContext):
    d, tr = _testTrace("occlusion")
    if tr is None:
        return ctx.missing("fig02WorldOverview", "no stored test trace")
    k = 20
    rm = makeRoadMap(tr.config); g = makeGrid(tr.config, rm)
    fig, ax = plt.subplots(figsize=(8, 8))
    drawRoads(ax, rm)
    truth, rec = tr.truths[k], tr.frames[k]
    for a, vf in rec.vehicles.items():
        sc = vf.sensors.lidar
        p = vf.perception.estimatedPose
        drawLidar(ax, np.array([p.x, p.y]), p.yaw + sc.localAngles, sc.ranges.astype(float), sc.maxRange, step=6)
    drawEntities(ax, truth.entityStates)
    focus(ax, (0, 0), 70)
    ax.set_title(f"Simulator world overview at t = {rec.time:.1f} s ({len(rec.vehicles)} CAVs, LiDAR rays in blue)")
    provenance(fig, f"measured | run {tr.runId} frame {k}")
    ctx.save(fig, "fig02SimulatorWorld", kind="measured", description="Road network, CAVs, traffic, occluders, LiDAR",
             metrics="-", experiment="ablation-test", scenario=tr.scenario["scenarioId"], slide="7", section="overview")


def fig03SensingComparison(ctx: FigureContext):
    d, tr = _testTrace("occlusion")
    if tr is None:
        return ctx.missing("fig03IndependentSensing", "no stored test trace")
    k = 20
    rm = makeRoadMap(tr.config); g = makeGrid(tr.config, rm)
    rec, truth = tr.frames[k], tr.truths[k]
    ids = sorted(rec.vehicles)[:4]
    fig, axs = plt.subplots(1, len(ids), figsize=(4.6 * len(ids), 4.8))
    for ax, a in zip(np.atleast_1d(axs), ids):
        drawRoads(ax, rm); drawCodes(ax, g, rec.vehicles[a].perception.occupancy.codes)
        drawEntities(ax, truth.entityStates, {a}, fontsize=5); focus(ax, (0, 0), 55)
        c = rec.vehicles[a].perception.occupancy.counts()
        ax.set_title(f"{a}: F {c['free'] * g.cellArea:.0f} / O {c['occupied'] * g.cellArea:.0f} m$^2$", fontsize=9)
    fig.suptitle("Independent vehicle sensing: each CAV's own occupancy map (dark = unknown, light = free, green = occupied)")
    provenance(fig, f"measured | run {tr.runId} frame {k}")
    ctx.save(fig, "fig03IndependentSensing", kind="measured", description="Per-vehicle local maps at the same instant",
             metrics="free/occupied area", experiment="ablation-test", scenario=tr.scenario["scenarioId"], slide="1",
             section="overview")


def fig04OcclusionGain(ctx: FigureContext):
    d, tr = _testTrace("occlusion")
    if tr is None:
        return ctx.missing("fig04CollaborativeOcclusion", "no stored test trace")
    rm = makeRoadMap(tr.config); g = makeGrid(tr.config, rm)
    ego = "cav00"
    ts, own, collab, visOwn, visAny = [], [], [], [], []
    for rec, truth in zip(tr.frames, tr.truths):
        if ego not in rec.vehicles:
            continue
        gt = truth.groundTruthOccupied
        ent = gt.sum()
        ownObs = rec.vehicles[ego].perception.occupancy.codes == occupiedCode
        anyObs = np.zeros_like(ownObs)
        for a, vf in rec.vehicles.items():
            anyObs |= vf.perception.occupancy.codes == occupiedCode
        ts.append(rec.time)
        own.append(np.sum(ownObs & gt) / max(ent, 1))
        collab.append(np.sum(anyObs & gt) / max(ent, 1))
        visOwn.append(truth.visibility.get(ego, {}).get("trf00", np.nan))
        visAny.append(max(v.get("trf00", 0) for a, v in truth.visibility.items() if a != ego))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    a1.plot(ts, own, color=sensingColor, label=f"{ego} alone")
    a1.plot(ts, collab, color=consistentColor, label="union of all CAVs (collaborative)")
    a1.set_ylabel("fraction of truly occupied\ncells observed occupied"); a1.legend(); a1.set_ylim(0, None)
    a2.plot(ts, visOwn, color=sensingColor, label=f"visibility of trf00 from {ego}")
    a2.plot(ts, visAny, color=consistentColor, label="best visibility from another CAV")
    a2.set_ylabel("visible fraction (GT)"); a2.set_xlabel("simulation time (s)"); a2.legend(); a2.set_ylim(-0.02, 1.02)
    a1.set_title("Collaborative perception under occlusion (scenario B)")
    provenance(fig, f"measured | run {tr.runId}")
    ctx.save(fig, "fig04CollaborativeOcclusion", kind="measured", description="Coverage gain from shared perception",
             metrics="occupied-cell coverage, visibility", experiment="ablation-test", scenario=tr.scenario["scenarioId"],
             entity="trf00", slide="1", section="scenarios")


def fig05CadConflicts(ctx: FigureContext):
    d, tr = _testTrace("contradictory")
    rows = _read(d / "model" / "main" / "reportRows.csv") if d else None
    if tr is None or rows is None:
        return ctx.missing("fig05CadConflicts", "no stored contradictory test trace")
    pos = rows[rows["label"] == 1]
    if pos.empty:
        return ctx.missing("fig05CadConflicts", "no positive rows in trace")
    best = pos.sort_values("A0Score").iloc[len(pos) // 2]
    k, ego, rep = int(best["frame"]), best["ego"], best["reporter"]
    outs, g, rm, dec = _replay(tr, k, k)
    eo = outs[k].egos[ego]
    c = eo.grids["cad"][rep]
    truth = tr.truths[k]
    p = tr.frames[k].vehicles[ego].perception.estimatedPose
    fig, axs = plt.subplots(1, 2, figsize=(14, 7))
    ax = axs[0]; drawRoads(ax, rm); drawCodes(ax, g, eo.grids["codes"][rep]); drawDetections(ax, eo.grids["detections"][rep])
    drawEntities(ax, truth.entityStates, {ego, rep}); focus(ax, (p.x, p.y), 40)
    ax.set_title(f"{rep}'s time-aligned report as received by {ego}")
    ax = axs[1]; drawRoads(ax, rm)
    m = eo.grids["merged"]
    drawLayer(ax, g, np.where(m["occupied"], 2.0, np.where(m["free"], 1.0, np.nan)), "Greys", 0, 3, 0.6)
    drawCells(ax, g, c.conflictCells, conflictColor, 6, f"occupancy conflict {c.occConflictArea:.1f} m$^2$")
    drawCells(ax, g, c.spoofCells, "#ff00ff", 6, f"spoof check {c.spoofArea:.1f} m$^2$")
    drawCells(ax, g, c.removeCells, "#00e5ff", 6, f"remove check {c.removeArea:.1f} m$^2$")
    drawEntities(ax, truth.entityStates, labels=False); focus(ax, (p.x, p.y), 40); ax.legend(loc="lower left")
    ax.set_title(f"CAD consistency checks: {c.score:.1f} m$^2$ (threshold {dec.thresholds.get('A0', np.nan):.1f})")
    fig.suptitle(f"CAD spatial conflicts for a synthetic contradictory report at t = {best['time']:.1f} s")
    provenance(fig, f"measured | run {tr.runId} frame {k} | ego {ego} reporter {rep}")
    ctx.save(fig, "fig05CadConflicts", kind="measured", description="CAD occupancy/spoof/remove conflict regions",
             metrics="conflict area (m^2)", experiment="ablation-test", scenario=tr.scenario["scenarioId"], entity=rep,
             slide="3", section="cad")


# ------------------------------------------------------------------------------- ablation results
def _ciBars(ax, dataFrame, metric, configs, ylabel):
    d = dataFrame[dataFrame["metric"] == metric].set_index("config").reindex(configs)
    x = np.arange(len(configs))
    err = np.vstack([d["estimate"] - d["ciLow"], d["ciHigh"] - d["estimate"]]).clip(min=0)
    ax.bar(x, d["estimate"], color=[configColors[c] for c in configs], yerr=err, capsize=3)
    ax.set_xticks(x); ax.set_xticklabels(configs, fontsize=8); ax.set_ylabel(ylabel)
    for i, v in enumerate(d["estimate"]):
        ax.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)


def fig09Ablation(ctx: FigureContext):
    rep = _read(R / "ablations" / "report.csv")
    if rep is None:
        return ctx.missing("fig09MainAblation", "results/ablations/report.csv missing")
    s = json.loads((R / "ablations" / "ablationSummary.json").read_text())
    fig, axs = plt.subplots(1, 4, figsize=(16, 4.2))
    for ax, (m, lab) in zip(axs, (("auroc", "AUROC"), ("auprc", "AUPRC"), ("tpr", "TPR at frozen threshold"),
                                  ("fpr", "FPR at frozen threshold"))):
        _ciBars(ax, rep, m, configurationIds, lab)
        ax.set_title(lab)
    axs[3].axhline(0.05, color=conflictColor, ls=":", lw=1)
    fig.suptitle(f"Ablation A0-A5 on the held-out test split (report level; {s['numberOfTestScenarios']} scenarios, "
                 f"{s['numberOfPositiveRows']} positive / {s['numberOfReportRows']} rows; 95% scenario-bootstrap CIs)")
    provenance(fig, "measured | results/ablations/report.csv")
    ctx.save(fig, "fig09MainAblation", kind="measured", description="Main ablation comparison with CIs",
             metrics="AUROC, AUPRC, TPR, FPR", experiment="ablation-test", slide="8", section="ablations")


def _rob(name):
    return _read(R / "robustness" / f"{name}.csv")


def _robustnessLines(ax, dataFrame, metric, configs, variant="main", xlabel="", ylabel=""):
    for c in configs:
        d = dataFrame[(dataFrame["config"] == c) & (dataFrame["variant"] == variant)].copy()
        if d.empty:
            continue
        d["xv"] = pd.to_numeric(d["value"], errors="coerce")
        d = d.sort_values("xv")
        ax.errorbar(d["xv"], d[metric], yerr=[d[metric] - d[f"{metric}Lo"], d[f"{metric}Hi"] - d[metric]],
                    marker="o", ms=4, capsize=2, color=configColors.get(c, "#333"), label=c)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.legend(fontsize=7)


def fig10FprNoise(ctx: FigureContext):
    dataFrame = _rob("R1SensorNoise")
    if dataFrame is None or dataFrame.empty:
        return ctx.missing("fig10FprVsNoise", "R1 results missing")
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    _robustnessLines(axs[0], dataFrame, "fpr", ["A0", "A2", "A3", "A4", "A5"], xlabel="LiDAR noise scale (x default)", ylabel="false-positive rate")
    _robustnessLines(axs[1], dataFrame, "auroc", ["A0", "A2", "A3", "A4", "A5"], xlabel="LiDAR noise scale (x default)", ylabel="AUROC")
    axs[0].set_title("FPR vs benign sensor noise (frozen thresholds)"); axs[1].set_title("AUROC vs benign sensor noise")
    provenance(fig, "measured | results/robustness/R1SensorNoise.csv | 95% CI over scenarios")
    ctx.save(fig, "fig10FprVsNoise", kind="measured", description="R1 sensor-noise sweep", metrics="FPR, AUROC",
             experiment="R1", slide="9/10", section="robustness")


def fig11Observers(ctx: FigureContext):
    dataFrame = _rob("R3Observers")
    if dataFrame is None or dataFrame.empty:
        return ctx.missing("fig11RecallVsObservers", "R3 results missing")
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    _robustnessLines(axs[0], dataFrame, "tpr", ["A0", "A2", "A4", "A5", "A5-LR"], xlabel="number of CAVs (independent observers + reporter)",
               ylabel="detection recall (TPR)")
    for c in ["A0", "A4", "A5"]:
        d = dataFrame[(dataFrame["config"] == c) & (dataFrame["variant"] == "main")].copy()
        d["xv"] = pd.to_numeric(d["value"]); d = d.sort_values("xv")
        axs[1].plot(d["xv"], d["tprUnobservable"], "--", marker="x", color=configColors[c], label=f"{c} unobservable")
        axs[1].plot(d["xv"], d["tprObservable"], "-", marker="o", color=configColors[c], label=f"{c} observable")
    axs[1].set_xlabel("number of CAVs"); axs[1].set_ylabel("TPR"); axs[1].legend(fontsize=7)
    axs[0].set_title("Recall vs number of collaborating vehicles")
    axs[1].set_title("Fabricated region observed by another vehicle or not")
    provenance(fig, "measured | results/robustness/R3Observers.csv")
    ctx.save(fig, "fig11RecallVsObservers", kind="measured", description="R3 observer count", metrics="TPR",
             experiment="R3", slide="10", section="robustness")


def fig12HmmTimeline(ctx: FigureContext):
    for family in ("persistentFabrication", "contradictory"):
        d, _ = _testTrace(family)
        if d is None:
            continue
        p = _read(d / "model" / "main" / "hmmProbes.csv")
        if p is None or p.empty:
            continue
        ego = sorted(p["ego"].unique())[0]
        q = p[p["ego"] == ego]
        regs = sorted(q["regionId"].unique())[:3]
        fig, axs = plt.subplots(len(regs), 1, figsize=(9, 2.4 * len(regs) + 0.6), sharex=True, squeeze=False)
        for ax, rid in zip(axs[:, 0], regs):
            z = q[q["regionId"] == rid].sort_values("time")
            ax.plot(z["time"], z["predicted"], color=uncertainColor, label="predicted P(occ) before update")
            ax.plot(z["time"], z["posterior"], color=probabilisticColor, lw=1.6, label="filtered P(occ)")
            ax.plot(z["time"], z["bayesFull"], color=sensingColor, lw=0.8, alpha=0.7, label="instantaneous Bayesian P(occ)")
            ax.step(z["time"], z["groundTruthOccupied"].astype(float), where="post", color="#222", ls="--", lw=0.8, label="ground truth")
            ax.set_ylabel(f"region {rid}\n({z['x'].iloc[0]:.0f}, {z['y'].iloc[0]:.0f}) m"); ax.set_ylim(-0.05, 1.05)
        axs[0, 0].legend(fontsize=7, ncol=2)
        axs[-1, 0].set_xlabel("simulation time (s)")
        fig.suptitle(f"CAD-HMM occupancy belief over time at diagnostic regions ({ego}, all-source filter)")
        provenance(fig, f"measured | {d.name}/model/main/hmmProbes.csv")
        ctx.save(fig, "fig12HmmProbabilityTimeline", kind="measured", description="HMM predicted/filtered occupancy",
                 metrics="P(occ)", experiment="ablation-test", scenario=d.name, entity=ego, slide="6", section="cadHmm")
        return
    ctx.missing("fig12HmmProbabilityTimeline", "no probe diagnostics")


def _testRows():
    p = R / "ablations" / "testRowsMain.csv.gz"
    if not p.exists():
        return None
    r = pd.read_csv(p)
    return r[r["warmup"] == 0]


def fig13Surprise(ctx: FigureContext):
    rows = _testRows()
    if rows is None:
        return ctx.missing("fig13SurpriseVsEvents", "test rows missing")
    cat = np.where(rows["label"] == 1, "synthetic contradictory report",
                   np.where(rows["benignReporter"] == 1, "benign fault (reporter)",
                            np.where(rows["benignEgo"] == 1, "benign fault (ego)", "clean")))
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.4))
    order = ["clean", "benign fault (ego)", "benign fault (reporter)", "synthetic contradictory report"]
    data = [np.log1p(rows["temporalSurprise"][cat == c]) for c in order]
    axs[0].boxplot(data, showfliers=False)
    axs[0].set_xticks(range(1, 5)); axs[0].set_xticklabels([f"{c}\n(n={len(x)})" for c, x in zip(order, data)], fontsize=7)
    axs[0].set_ylabel("log(1 + excess temporal surprise)"); axs[0].set_title("Temporal surprise by ground-truth condition")
    d, _ = _testTrace("persistentFabrication")
    rr = _read(d / "model" / "main" / "reportRows.csv") if d else None
    if rr is not None and rr["label"].any():
        fab = rr[rr["label"] == 1]["reporter"].iloc[0]
        z = rr[rr["reporter"] == fab].groupby("time").agg(s=("temporalSurprise", "mean"), lab=("label", "max")).reset_index()
        axs[1].plot(z["time"], z["s"], color=probabilisticColor, label=f"surprise of {fab}'s claims (mean over egos)")
        axs[1].fill_between(z["time"], 0, z["s"].max(), where=z["lab"] > 0, color=conflictColor, alpha=0.12,
                            label="synthetic contradictory report active")
        axs[1].set_xlabel("simulation time (s)"); axs[1].set_ylabel("excess surprise (nats x m$^2$)"); axs[1].legend(fontsize=7)
        axs[1].set_title(f"Example: persistent contradictory report ({d.name})")
    provenance(fig, "measured | test split report rows")
    ctx.save(fig, "fig13SurpriseVsEvents", kind="measured", description="Temporal surprise vs actual events",
             metrics="excess temporal surprise", experiment="ablation-test", slide="9", section="cadHmm")


def fig14Delay(ctx: FigureContext):
    ev = _read(R / "ablations" / "eventsSummary.csv")
    r4 = _rob("R4Temporal")
    if ev is None:
        return ctx.missing("fig14DetectionDelayTradeoff", "events summary missing")
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.4))
    for _, r in ev.iterrows():
        axs[0].scatter(r["meanDelayS"], r["detectionRate"], s=60, color=configColors.get(r["config"], "#333"))
        axs[0].annotate(r["config"], (r["meanDelayS"], r["detectionRate"]), xytext=(4, 4), textcoords="offset points", fontsize=8)
    axs[0].set_xlabel("mean detection delay of detected episodes (s)"); axs[0].set_ylabel("episode detection rate")
    axs[0].set_title("Event level: detection rate vs delay (test split)")
    if r4 is not None and not r4.empty:
        _robustnessLines(axs[1], r4, "tpr", ["A0", "A2", "A3", "A4", "A5"], xlabel="duration of the contradictory report (s)",
                   ylabel="report-level TPR")
        axs[1].set_xscale("log"); axs[1].set_title("R4: short-lived vs sustained contradictions")
    provenance(fig, "measured | results/ablations/eventsSummary.csv, results/robustness/R4Temporal.csv")
    ctx.save(fig, "fig14DetectionDelayTradeoff", kind="measured", description="Delay vs detection trade-off",
             metrics="event detection rate, delay, TPR", experiment="ablation-test, R4", slide="9", section="cadHmm")


def fig15Reliability(ctx: FigureContext):
    p = R / "ablations" / "reliability.json"
    m = _read(R / "ablations" / "occupancyCalibration.csv")
    if not p.exists() or m is None:
        return ctx.missing("fig15Reliability", "reliability data missing")
    rel = json.loads(p.read_text())
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
    styles = {"bayesCalibrated": (probabilisticColor, "Bayesian fusion, calibrated + tempered"),
              "bayesNaive": (uncertainColor, "Bayesian fusion, calibrated, naive independence"),
              "bayesNominal": (GRAY, "Bayesian fusion, nominal (uncalibrated)"),
              "hmmCalibrated": (conflictColor, "CAD-HMM filtered posterior"),
              "singleEgo": (sensingColor, "single-vehicle calibrated posterior")}
    axs[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    for k, (c, lab) in styles.items():
        if k in rel:
            r = rel[k]
            cnt = np.array(r["count"])
            ok = cnt > 50
            ece = m.set_index("model").loc[k, "ece"] if k in set(m["model"]) else np.nan
            axs[0].plot(np.array(r["meanPredicted"])[ok], np.array(r["observedFrequency"])[ok], "o-", color=c,
                        label=f"{lab} (ECE {ece:.3f})", ms=3)
    axs[0].set_xlabel("predicted P(occupied)"); axs[0].set_ylabel("observed frequency"); axs[0].legend(fontsize=6.5)
    axs[0].set_title("Reliability diagram (cells observed by >= 1 source; 10 equal-width bins)")
    mm = m.set_index("model")
    keys = [k for k in styles if k in mm.index]
    x = np.arange(len(keys))
    axs[1].bar(x - 0.2, mm.loc[keys, "brier"], 0.4, label="Brier", color="#777")
    axs[1].bar(x + 0.2, mm.loc[keys, "nll"], 0.4, label="NLL (nats)", color=probabilisticColor)
    axs[1].set_xticks(x); axs[1].set_xticklabels([splitCamel(k).replace(" ", "\n") for k in keys], fontsize=7)
    axs[1].set_yscale("log"); axs[1].legend(); axs[1].set_title("Occupancy posterior quality (lower is better)")
    provenance(fig, "measured | results/ablations/occupancyCalibration.csv (test split)")
    ctx.save(fig, "fig15CalibrationReliability", kind="measured", description="Calibration / reliability",
             metrics="ECE, Brier, NLL", experiment="ablation-test", slide="5", section="sensorFusion")


def fig16Missing(ctx: FigureContext):
    dataFrame = _rob("R2Missing")
    dg = _read(R / "robustness" / "R2MissingDiagnostics.csv")
    if dataFrame is None or dataFrame.empty:
        return ctx.missing("fig16MissingObservations", "R2 results missing")
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.2))
    _robustnessLines(axs[0], dataFrame, "tpr", ["A0", "A2", "A4", "A5"], xlabel="packet loss probability", ylabel="TPR")
    _robustnessLines(axs[1], dataFrame, "fpr", ["A0", "A2", "A4", "A5"], xlabel="packet loss probability", ylabel="FPR")
    if dg is not None and not dg.empty:
        g = dg[dg["variant"] == "main"].groupby("value")[["hmmEntropyMean", "observedFraction"]].mean().reset_index()
        g["xv"] = pd.to_numeric(g["value"]); g = g.sort_values("xv")
        axs[2].plot(g["xv"], g["hmmEntropyMean"], "o-", color=probabilisticColor, label="mean HMM posterior entropy (bit)")
        axs[2].plot(g["xv"], g["observedFraction"], "s-", color=sensingColor, label="fraction of nearby cells observed")
        axs[2].set_xlabel("packet loss probability"); axs[2].legend(fontsize=7)
    axs[0].set_title("R2: recall vs missing reports"); axs[1].set_title("R2: false alarms"); axs[2].set_title("R2: uncertainty")
    provenance(fig, "measured | results/robustness/R2Missing*.csv")
    ctx.save(fig, "fig16MissingObservations", kind="measured", description="Missing observations", metrics="TPR, FPR, entropy",
             experiment="R2", slide="10", section="robustness")


def fig17Moving(ctx: FigureContext):
    dataFrame = _rob("R5Moving")
    dg = _read(R / "robustness" / "R5MovingDiagnostics.csv")
    if dataFrame is None or dataFrame.empty:
        return ctx.missing("fig17MovingObjects", "R5 results missing")
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.4))
    names = {"main": "motion-compensated", "hmmStatic": "static", "hmmAdaptive": "adaptive"}
    for v, ls in (("main", "-"), ("hmmStatic", "--"), ("hmmAdaptive", ":")):
        for c in ("A3", "A4"):
            d = dataFrame[(dataFrame["config"] == c) & (dataFrame["variant"] == v)].copy()
            if d.empty:
                continue
            d["xv"] = pd.to_numeric(d["value"]); d = d.sort_values("xv")
            axs[0].plot(d["xv"], d["fpr"], ls, marker="o", color=configColors[c], label=f"{c} {names[v]} HMM")
    axs[0].set_xlabel("max traffic speed (m/s)"); axs[0].set_ylabel("FPR (frozen thresholds)"); axs[0].legend(fontsize=7)
    axs[0].set_title("R5: false alarms vs object speed by HMM motion model")
    if dg is not None and not dg.empty:
        for v, ls in (("main", "-"), ("hmmStatic", "--"), ("hmmAdaptive", ":")):
            g = dg[dg["variant"] == v].groupby("value")[["hmmChangeLagS", "bayesChangeLagS"]].mean().reset_index()
            if g.empty:
                continue
            g["xv"] = pd.to_numeric(g["value"]); g = g.sort_values("xv")
            axs[1].plot(g["xv"], g["hmmChangeLagS"], ls, marker="o", color=probabilisticColor, label=f"HMM ({names[v]})")
            if v == "main":
                axs[1].plot(g["xv"], g["bayesChangeLagS"], "-", marker="s", color=sensingColor, label="instantaneous Bayes")
        axs[1].set_xlabel("max traffic speed (m/s)"); axs[1].set_ylabel("mean occupancy change latency (s)")
        axs[1].legend(fontsize=7); axs[1].set_title("Lag of legitimate occupancy changes")
    provenance(fig, "measured | results/robustness/R5Moving*.csv")
    ctx.save(fig, "fig17MovingObjects", kind="measured", description="Moving-object transitions", metrics="FPR, change latency",
             experiment="R5", slide="10", section="cadHmm")


def fig18Runtime(ctx: FigureContext):
    dataFrame = _read(R / "robustness" / "R10Runtime.csv")
    if dataFrame is None or dataFrame.empty:
        return ctx.missing("fig18RuntimeScaling", "R10 results missing")
    sweeps = list(dict.fromkeys(dataFrame["sweep"]))
    fig, axs = plt.subplots(1, len(sweeps), figsize=(4 * len(sweeps), 4), squeeze=False)
    for ax, sw in zip(axs[0], sweeps):
        d = dataFrame[dataFrame["sweep"] == sw]
        for c in ("A0", "A2", "A4", "A5"):
            z = d[d["config"] == c].copy()
            z["xv"] = pd.to_numeric(z["value"]); z = z.sort_values("xv")
            ax.plot(z["xv"], z["p95Ms"], "o-", color=configColors[c], label=c)
        ax.axhline(100, color=conflictColor, ls=":", lw=1, label="100 ms LiDAR cycle (reference)")
        ax.set_xlabel(sw); ax.set_ylabel("p95 model latency per ego-frame (ms)"); ax.set_yscale("log")
    axs[0, 0].legend(fontsize=6)
    fig.suptitle("R10: model inference latency scaling (Python/NumPy on the benchmark PC; excludes sensing & transmission)")
    provenance(fig, "measured | results/robustness/R10Runtime.csv")
    ctx.save(fig, "fig18RuntimeScaling", kind="measured", description="Runtime scaling", metrics="p95 latency",
             experiment="R10", slide="10", section="robustness")


def fig19Failures(ctx: FigureContext):
    rows = _testRows()
    if rows is None:
        return ctx.missing("fig19FailureCases", "test rows missing")
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.4))
    pos = rows[rows["label"] == 1]
    cats = {"observable by others": pos["observable"] == 1, "not observable by others": pos["observable"] == 0}
    x = np.arange(len(configurationIds))
    for i, (lab, m) in enumerate(cats.items()):
        miss = [1 - pos[m][f"{c}Flag"].mean() if m.any() else np.nan for c in configurationIds]
        axs[0].bar(x + (i - 0.5) * 0.4, miss, 0.4, label=f"{lab} (n={int(m.sum())})")
    axs[0].set_xticks(x); axs[0].set_xticklabels(configurationIds); axs[0].set_ylabel("miss rate (FNR)"); axs[0].legend(fontsize=7)
    axs[0].set_title("Missed contradictory reports by observability")
    neg = rows[rows["label"] == 0]
    conds = {"clean": (neg["benignReporter"] == 0) & (neg["benignEgo"] == 0), "benign fault on reporter": neg["benignReporter"] == 1,
             "benign fault on ego": neg["benignEgo"] == 1}
    for i, (lab, m) in enumerate(conds.items()):
        fpr = [neg[m][f"{c}Flag"].mean() if m.any() else np.nan for c in configurationIds]
        axs[1].bar(x + (i - 1) * 0.27, fpr, 0.27, label=f"{lab} (n={int(m.sum())})")
    axs[1].set_xticks(x); axs[1].set_xticklabels(configurationIds); axs[1].set_ylabel("false-positive rate"); axs[1].legend(fontsize=7)
    axs[1].set_title("False alarms by benign condition")
    provenance(fig, "measured | results/ablations/testRowsMain.csv.gz")
    ctx.save(fig, "fig19FailureCases", kind="measured", description="Failure-case analysis", metrics="FNR, FPR",
             experiment="ablation-test", slide="10", section="statistics")


def _familyDelta(rows, a, b, numberOfBoot=300):
    out = []
    for family, g in rows.groupby("family"):
        if g["label"].sum() == 0:
            # families without fabrications: compare FPR at frozen thresholds
            fa, fb = g[f"{a}Flag"].mean(), g[f"{b}Flag"].mean()
            r = clusterBootstrap(g, lambda d: d[f"{b}Flag"].mean() - d[f"{a}Flag"].mean(), "runId", numberOfBoot)
            out.append({"family": family, "metric": "FPR (lower=better)", "delta": fb - fa, "lo": r["ciLow"], "hi": r["ciHigh"],
                        "betterIf": "negative"})
        else:
            r = clusterBootstrap(g, lambda d: auroc(d["label"].astype(bool), d[f"{b}Score"]) -
                                  auroc(d["label"].astype(bool), d[f"{a}Score"]), "runId", numberOfBoot)
            out.append({"family": family, "metric": "AUROC", "delta": r["estimate"], "lo": r["ciLow"], "hi": r["ciHigh"],
                        "betterIf": "positive"})
    return pd.DataFrame(out)


def fig20HmmHelpsHurts(ctx: FigureContext):
    rows = _testRows()
    if rows is None:
        return ctx.missing("fig20HmmHelpsHurts", "test rows missing")
    fig, axs = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    tables = []
    for ax, (a, b, title) in zip(axs, (("A1", "A3", "Adding the HMM to calibrated CAD (A3 - A1)"),
                                       ("A2", "A4", "Adding the HMM to Bayesian corroboration (A4 - A2)"))):
        d = _familyDelta(rows, a, b)
        d["comparison"] = f"{b}-{a}"
        tables.append(d)
        y = np.arange(len(d))
        good = np.where(d["betterIf"] == "positive", d["lo"] > 0, d["hi"] < 0)
        bad = np.where(d["betterIf"] == "positive", d["hi"] < 0, d["lo"] > 0)
        col = np.where(good, consistentColor, np.where(bad, conflictColor, GRAY))
        ax.errorbar(d["delta"], y, xerr=[d["delta"] - d["lo"], d["hi"] - d["delta"]], fmt="none", ecolor="#555", capsize=3)
        ax.scatter(d["delta"], y, c=col, s=50, zorder=3)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_yticks(y); ax.set_yticklabels([f"{f}\n[{m}]" for f, m in zip(d["family"], d["metric"])], fontsize=7)
        ax.set_title(title, fontsize=10); ax.set_xlabel("difference (95% scenario-bootstrap CI)")
    fig.suptitle("Where the HMM helps (green), hurts (red) or is inconclusive (gray), per scenario family (test split)")
    provenance(fig, "measured | test split; AUROC deltas for families with contradictory reports, FPR deltas otherwise")
    pd.concat(tables).to_csv(R / "statistics" / "hmmEffectByFamily.csv", index=False)
    ctx.save(fig, "fig20HmmHelpsHurts", kind="measured", description="Summary of HMM benefit/harm",
             metrics="delta AUROC / delta FPR", experiment="ablation-test", slide="9/10", section="cadHmm")


allFigures = [fig01Architecture, fig02WorldOverview, fig03SensingComparison, fig04OcclusionGain, fig05CadConflicts,
               fig06HmmDiagram, fig07BayesDiagram, fig08TcadArchitecture, fig09Ablation, fig10FprNoise,
               fig11Observers, fig12HmmTimeline, fig13Surprise, fig14Delay, fig15Reliability, fig16Missing,
               fig17Moving, fig18Runtime, fig19Failures, fig20HmmHelpsHurts]


def generateAll(outDirectory: Path, formats=("png", "svg", "pdf"), only: list[str] | None = None) -> pd.DataFrame:
    (R / "statistics").mkdir(parents=True, exist_ok=True)
    ctx = FigureContext(outDirectory, formats)
    for f in allFigures:
        if only and not any(o in f.__name__ for o in only):
            continue
        try:
            f(ctx)
        except Exception as exc:  # record, never hide
            ctx.missing(f.__name__, f"error: {type(exc).__name__}: {exc}")
            plt.close("all")
    return pd.DataFrame(ctx.manifest)
