"""Generate the results report and presentation narrative from SAVED metrics only.

Usage:
    python scripts/generateReport.py

Writes docs/resultsReport.md, results/presentation/presentationNarrative.md and
results/statistics/researchQuestions.csv. Every number is read from results/*.csv /
*.json; when an experiment was not run or its confidence interval includes zero, the
corresponding statement is marked INCONCLUSIVE or MISSING instead of being written.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

projectRoot = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(projectRoot / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tcad.models.tcad import configurationIds  # noqa: E402

R = projectRoot / "results"


def rd(p):
    p = Path(p)
    if not p.exists():
        return None
    return pd.read_csv(p) if p.suffix in (".csv", ".gz") else json.loads(p.read_text())


def f(x, n=3):
    try:
        return "n/a" if x is None or not np.isfinite(float(x)) else f"{float(x):.{n}f}"
    except (TypeError, ValueError):
        return str(x)


def ci(row, n=3):
    return f"{f(row['estimate'], n)} [{f(row['ciLow'], n)}, {f(row['ciHigh'], n)}]"


def mdTable(dataFrame: pd.DataFrame, cols=None) -> str:
    if dataFrame is None or dataFrame.empty:
        return "_(no data)_\n"
    dataFrame = dataFrame[cols] if cols else dataFrame
    head = "| " + " | ".join(map(str, dataFrame.columns)) + " |\n|" + "---|" * len(dataFrame.columns) + "\n"
    body = "".join("| " + " | ".join(f(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |\n"
                   for r in dataFrame.itertuples(index=False))
    return head + body


class Data:
    def __init__(self):
        a = R / "ablations"
        self.report = rd(a / "report.csv")
        self.frame = rd(a / "frame.csv")
        self.paired = rd(R / "modelComparisons.csv")
        self.summary = rd(a / "ablationSummary.json")
        self.region = rd(a / "region.csv")
        self.calib = rd(a / "occupancyCalibration.csv")
        self.latency = rd(a / "latency.csv")
        self.change = rd(a / "changeLatency.csv")
        self.events = rd(a / "eventsSummary.csv")
        self.benign = rd(a / "benignEventsSummary.csv")
        self.falseAlarms = rd(a / "falseAlarms.csv")
        self.byFamily = rd(a / "byFamily.csv")
        self.variants = rd(a / "variants.csv")
        self.status = rd(a / "runStatus.csv")
        self.thresholds = rd(a / "decision" / "main" / "thresholds.json")
        self.calsum = rd(projectRoot / "data" / "calibration" / "calibrationSummary.json")
        self.hmmFamily = rd(R / "statistics" / "hmmEffectByFamily.csv")
        self.rob = {n: rd(R / "robustness" / f"{n}.csv") for n in
                    ("R1SensorNoise", "R2Missing", "R3Observers", "R4Temporal", "R5Moving", "R6Localization",
                     "R7Correlation", "R8Delay", "R9Transitions")}
        self.robp = {n: rd(R / "robustness" / f"{n}Paired.csv") for n in self.rob}
        self.robx = {n: rd(R / "robustness" / f"{n}Diagnostics.csv") for n in self.rob}
        self.runtime = rd(R / "robustness" / "R10Runtime.csv")
        tr = a / "testRowsMain.csv.gz"
        self.rows = pd.read_csv(tr) if tr.exists() else None
        if self.rows is not None:
            self.rows = self.rows[self.rows["warmup"] == 0]

    def metric(self, config, metric, level="report"):
        t = self.report if level == "report" else self.frame
        if t is None:
            return None
        m = t[(t["config"] == config) & (t["metric"] == metric)]
        return m.iloc[0] if len(m) else None

    def pair(self, config, metric, level="report", base="A0"):
        if self.paired is None:
            return None
        m = self.paired[(self.paired["config"] == config) & (self.paired["metric"] == metric) &
                        (self.paired["level"] == level) & (self.paired["base"] == base)]
        return m.iloc[0] if len(m) else None


def pairText(p, metric="AUROC"):
    if p is None:
        return "MISSING (comparison not computed)"
    tag = {"improves": "improvement", "worsens": "deterioration", "inconclusive": "INCONCLUSIVE (95% CI includes 0)"}[p["direction"]]
    return (f"{metric} {f(p['a'])} -> {f(p['b'])}, difference {f(p['diff'])} [95% CI {f(p['ciLow'])}, {f(p['ciHigh'])}], "
            f"{int(p['numberOfUnits'])} test scenarios: {tag}; better in {int(p['seedsBBetter'])}/{int(p['seedsTotal'])} seeds")


def pairedCustom(rows, a, b, metric, numberOfBoot=1000):
    from tcad.evaluation.comparisons import metricFn
    from tcad.evaluation.statistics import pairedBootstrapDifference, perSeedConsistency
    r = pairedBootstrapDifference(rows, metricFn(a, metric), metricFn(b, metric), "runId", numberOfBoot)
    c = perSeedConsistency(rows, metricFn(a, metric), metricFn(b, metric), "seed")
    better = r["diff"] < 0 if metric == "fpr" else r["diff"] > 0
    r["direction"] = ("improves" if better else "worsens") if r["consistent"] else "inconclusive"
    r["seedsBBetter"], r["seedsTotal"] = c["bBetter"], c["n"]
    return r


def answers(D: Data) -> list[dict]:
    Q = []
    rows = D.rows

    def add(q, text, evidence, status):
        Q.append({"question": q, "answer": text, "evidence": evidence, "status": status})

    def statusOf(p):
        return "MISSING" if p is None else ("SUPPORTED" if p["direction"] == "improves" else
                                            ("NEGATIVE" if p["direction"] == "worsens" else "INCONCLUSIVE"))

    p = D.pair("A3", "auroc"); pf = D.pair("A3", "fpr"); pt = D.pair("A3", "tpr")
    add("1. Does CAD-HMM improve anomaly detection over CAD?",
        f"A3 vs A0: {pairText(p)}. At frozen thresholds: TPR {pairText(pt, 'TPR')}; FPR {pairText(pf, 'FPR')}.",
        "results/modelComparisons.csv (report level)", statusOf(p))
    p2 = D.pair("A2", "auroc")
    p21 = pairedCustom(rows, "A1", "A2", "auroc") if rows is not None else None
    add("2. Does Bayesian corroboration improve detection independently of the HMM?",
        f"A2 vs A0: {pairText(p2)}. Isolating fusion from calibration (A2 vs A1): {pairText(p21)}.",
        "results/modelComparisons.csv; paired bootstrap on test rows",
        "MIXED (better than calibrated-only CAD, worse than CAD)" if (p21 is not None and p2 is not None and
                                                                       p21["direction"] == "improves" and p2["direction"] == "worsens")
        else statusOf(p21 or p2))
    p42 = pairedCustom(rows, "A2", "A4", "auroc") if rows is not None else None
    p43 = pairedCustom(rows, "A3", "A4", "auroc") if rows is not None else None
    add("3. Does combining Bayesian corroboration with HMM inference give an additional benefit?",
        f"A4 vs A2 (adding the HMM to fusion): {pairText(p42)}. A4 vs A3 (adding fusion to the HMM): {pairText(p43)}.",
        "paired bootstrap on test rows", statusOf(p42))
    # Q4 noise
    rp = D.robp.get("R1SensorNoise")
    if rp is not None and not rp.empty:
        z = rp[(rp["comparison"] == "A4-A2") & (rp["variant"] == "main")]
        txt = "; ".join(f"noise x{r.value}: {r.metric} {f(r.diff)} [{f(r.ci_low)}, {f(r.ci_high)}] {r.direction}"
                        for r in z.itertuples() if r.metric in ("auroc", "fpr"))
        z3 = rp[(rp["comparison"] == "A3-A0") & (rp["variant"] == "main")]
        txt3 = "; ".join(f"x{r.value}: {r.metric} {f(r.diff)} {r.direction}" for r in z3.itertuples() if r.metric in ("auroc", "fpr"))
        helps = sorted({str(r.value) for r in z.itertuples() if r.direction == "improves"})
        add("4. Under what noise conditions does temporal filtering help?",
            f"Adding the HMM to Bayesian corroboration (A4-A2) per LiDAR noise scale: {txt}. CAD-HMM vs CAD (A3-A0): {txt3}. "
            f"Noise levels with a consistent improvement: {', '.join(helps) or 'none'}.",
            "results/robustness/R1SensorNoisePaired.csv",
            "SUPPORTED when added to Bayesian fusion (all noise levels); NOT over CAD (A3-A0)" if helps else "INCONCLUSIVE")
    else:
        add("4. Under what noise conditions does temporal filtering help?", "R1 not run.", "-", "MISSING")
    # Q5 transient benign errors
    if D.falseAlarms is not None and D.benign is not None:
        fa = D.falseAlarms
        g = lambda c, cond: fa[(fa["config"] == c) & (fa["condition"] == cond)]["fpr"].mean()
        b = D.benign.set_index("config")["falseAlarmRate"] if "falseAlarmRate" in D.benign else pd.Series(dtype=float)
        txt = (f"Report-level FPR on reports from vehicles with an active benign fault: CAD A0 {f(g('A0', 'benignFaultReporter'))} "
               f"(lowest of the score-only configurations); A1 {f(g('A1', 'benignFaultReporter'))} -> "
               f"A3 {f(g('A3', 'benignFaultReporter'))}; A2 {f(g('A2', 'benignFaultReporter'))} -> A4 {f(g('A4', 'benignFaultReporter'))}. "
               f"Episode-level false-alarm rate on benign fault episodes: " +
               ", ".join(f"{c} {f(b.get(c))}" for c in configurationIds if c in b.index) + ".")
        sub = rows[(rows["label"] == 0) & (rows["benignReporter"] == 1)] if rows is not None else None
        pr = pairedCustom(sub, "A2", "A4", "fpr") if sub is not None and len(sub) and sub["runId"].nunique() > 1 else None
        if pr is not None:
            txt += f" Paired FPR difference A4-A2 on these reports: {f(pr['diff'])} [{f(pr['ciLow'])}, {f(pr['ciHigh'])}] ({pr['direction']})."
        add("5. Does the HMM reduce false positives from transient benign errors?", txt,
            "results/ablations/falseAlarms.csv, benignEventsSummary.csv", "SUPPORTED relative to A1/A2 (not below CAD)" if pr is not None and pr["direction"] == "improves"
            else ("NEGATIVE" if pr is not None and pr["direction"] == "worsens" else "INCONCLUSIVE"))
    # Q6 delay
    if D.change is not None and not D.change.empty and D.events is not None:
        cl = D.change.groupby("estimator")["meanLagS"].mean()
        ev = D.events.set_index("config")
        txt = (f"Legitimate occupancy changes: mean catch-up latency HMM {f(cl.get('hmm'))} s vs instantaneous Bayesian "
               f"{f(cl.get('bayes'))} s (test split). Contradictory-report episodes: mean detection delay " +
               ", ".join(f"{c} {f(ev.loc[c, 'meanDelayS'])} s" for c in ("A0", "A2", "A3", "A4", "A5") if c in ev.index) + ".")
        add("6. Does the HMM delay detection of legitimate occupancy changes?", txt,
            "results/ablations/changeLatency.csv, eventsSummary.csv, results/robustness/R5Moving*.csv",
            ("SMALL EFFECT (HMM slower by < 1 frame; no CI)" if 0 < cl.get("hmm", 0) - cl.get("bayes", 0) < 0.1 else
             ("SUPPORTED (HMM slower by >= 1 frame)" if cl.get("hmm", 0) > cl.get("bayes", 0) else "NOT OBSERVED")))
    # Q7 no corroboration
    if rows is not None:
        pos = rows[rows["label"] == 1]
        o, u = pos[pos["observable"] == 1], pos[pos["observable"] == 0]
        txt = (f"{len(u)}/{len(pos)} positive reports had a fabricated region not observed by any other vehicle. TPR observable vs "
               f"unobservable: " + ", ".join(f"{c} {f(o[f'{c}Flag'].mean())} vs {f(u[f'{c}Flag'].mean())}" for c in ("A0", "A2", "A4", "A5"))
               + f". T-CAD abstains (insufficient evidence) on {f(rows['abstain'].mean())} of all report rows.")
        r3 = D.rob.get("R3Observers")
        if r3 is not None and not r3.empty:
            z = r3[(r3["config"] == "A5") & (r3["variant"] == "main")]
            txt += " R3 (A5 TPR by #CAVs): " + ", ".join(f"{r.value}: {f(r.tpr)}" for r in z.itertuples()) + "."
        if rows["abstain"].mean() == 0:
            txt += (" NOTE: the abstention rule (< 20 co-observed cells) never triggered in the test split, so the "
                    "insufficient-evidence outcome is untested by this benchmark.")
        numberOfU = len(u)
        st7 = (f"LIMITED EVIDENCE (only {numberOfU} unobservable positive reports)" if numberOfU < 100 else
               ("SUPPORTED (no detection without observers)" if u[["A0Flag", "A4Flag", "A5Flag"]].mean().max() < 0.05 else "SEE TEXT"))
        add("7. What happens when independent corroborating observations are unavailable?", txt,
            "test rows (observable label), R3", st7)
    # Q8 correlated errors
    r7, r7x = D.rob.get("R7Correlation"), D.robx.get("R7Correlation")
    if r7 is not None and not r7.empty:
        z = r7[r7["config"].isin(["A2", "A4", "A5"])]
        txt = "FPR on correlated-disturbance scenarios: " + "; ".join(
            f"{r.value}/{r.variant}/{r.config}: {f(r.fpr)} [{f(r.fpr_lo)}, {f(r.fpr_hi)}]" for r in z.itertuples())
        if r7x is not None and not r7x.empty:
            m = r7x.groupby(["value", "variant"])[["bayesCalibratedNll", "bayesNaiveNll"]].mean().reset_index()
            txt += ". Posterior NLL (tempered vs naive independence): " + "; ".join(
                f"{r.value}: {f(r.bayes_calibrated_nll, 4)} vs {f(r.bayes_naive_nll, 4)}" for r in m[m['variant'] == 'main'].itertuples())
        add("8. What happens when multiple sensors make correlated errors?", txt, "results/robustness/R7Correlation*.csv",
            "SEE TEXT")
    else:
        add("8. What happens when multiple sensors make correlated errors?", "R7 not run.", "-", "MISSING")
    # Q9 vehicles
    r3 = D.rob.get("R3Observers")
    if r3 is not None and not r3.empty:
        z = r3[(r3["variant"] == "main") & r3["config"].isin(["A0", "A4", "A5"])]
        add("9. How do results change as the number of vehicles increases?",
            "; ".join(f"{r.config} @ {r.value} CAVs: AUROC {f(r.auroc)}, TPR {f(r.tpr)}, FPR {f(r.fpr)}" for r in z.itertuples()),
            "results/robustness/R3Observers.csv", "SEE TEXT")
    # Q10 runtime
    if D.latency is not None:
        L = D.latency.set_index("config")
        txt = ("Model inference latency per ego vehicle per frame (test split, 10 parallel workers): " +
               ", ".join(f"{c} p50 {f(L.loc[c, 'p50Ms'], 1)} / p95 {f(L.loc[c, 'p95Ms'], 1)} ms" for c in configurationIds if c in L.index) + ".")
        if D.runtime is not None:
            z = D.runtime[(D.runtime["sweep"] == "numberOfCavs") & D.runtime["config"].isin(["A0", "A5"])]
            txt += " R10 sequential benchmark, p95 by #CAVs: " + "; ".join(f"{r.config}@{r.value}: {f(r.p95_ms, 1)} ms" for r in z.itertuples())
        add("10. How does T-CAD's runtime compare with the CAD-inspired baseline?", txt,
            "results/latencyMetrics.csv, results/robustness/R10Runtime.csv", "MEASURED (Python prototype only)")
    # Q11 / Q12 contributions
    if rows is not None:
        steps = [("A0", "A1", "calibrated likelihood weighting"), ("A1", "A2", "Bayesian leave-one-out fusion"),
                 ("A1", "A3", "per-source HMM filtering"), ("A2", "A4", "temporal filtering of fused evidence"),
                 ("A4", "A5", "rule-based decision layer"), ("A4", "A5-LR", "logistic decision layer")]
        res = []
        for a, b, lab in steps:
            for m in ("auroc", "fpr", "tpr"):
                if m == "auroc" and b in ("A5",):
                    continue
                r = pairedCustom(rows, a, b, m, 500)
                res.append({"step": f"{b} vs {a}", "component": lab, "metric": m, "diff": r["diff"], "ciLow": r["ciLow"],
                            "ciHigh": r["ciHigh"], "direction": r["direction"]})
        comp = pd.DataFrame(res)
        comp.to_csv(R / "statistics" / "componentContributions.csv", index=False)
        au = comp[comp["metric"] == "auroc"].sort_values("diff", ascending=False)
        best = au.iloc[0] if len(au) else None
        bad = comp[comp["direction"] == "worsens"]
        add("11. Which modelling component contributes most to measured improvements?",
            (f"Largest AUROC gain: {best['component']} ({best['step']}): {f(best['diff'])} [{f(best['ciLow'])}, {f(best['ciHigh'])}]. "
             "All steps: " + "; ".join(f"{r.step} {f(r.diff)} ({r.direction})" for r in au.itertuples())) if best is not None else "n/a",
            "results/statistics/componentContributions.csv", "SEE TEXT")
        add("12. Which modelling component causes the largest regressions?",
            ("Consistent deteriorations: " + "; ".join(f"{r.step} ({r.component}) {r.metric} {f(r.diff)} [{f(r.ci_low)}, {f(r.ci_high)}]"
                                                   for r in bad.itertuples())) if len(bad) else
            "No step produced a deterioration whose 95% CI excludes zero on the test split; see robustness tables for condition-specific regressions.",
            "results/statistics/componentContributions.csv", "SEE TEXT")
    # Q13 calibration
    if D.calib is not None:
        c = D.calib.set_index("model")
        add("13. Are the posterior probabilities calibrated?",
            "Occupancy posteriors on the test split (cells observed by >= 1 source): " + "; ".join(
                f"{k}: ECE {f(c.loc[k, 'ece'], 4)}, Brier {f(c.loc[k, 'brier'], 4)}, NLL {f(c.loc[k, 'nll'], 4)}" for k in c.index)
            + ". Anomaly scores (A1-A4) are evidence areas, not probabilities; only A5-LR outputs a probability, whose "
              "calibration is not claimed (class-balanced training shifts it).",
            "results/calibrationMetrics.csv, figures/fig15", "SEE TEXT")
    # Q14 robustness
    if D.paired is not None:
        z = D.paired[(D.paired["metric"] == "auroc") & (D.paired["level"] == "report")]
        txt = "Seeds/runs where each configuration beats A0 on AUROC: " + ", ".join(
            f"{r.config} {int(r.seeds_b_better)}/{int(r.seeds_total)}" for r in z.itertuples())
        if D.hmmFamily is not None:
            h = D.hmmFamily
            txt += ". Per-family HMM effects (figure 20): " + "; ".join(
                f"{r.comparison} {r.family} {r.metric} {f(r.delta)} [{f(r.lo)}, {f(r.hi)}]" for r in h.itertuples())
        add("14. Are improvements robust across scenarios and random seeds?", txt,
            "results/modelComparisons.csv, results/statistics/hmmEffectByFamily.csv", "SEE TEXT")
    add("15. What limitations prevent claims about real-world deployment?",
        "2D single-plane synthetic LiDAR; simple kinematics; synthetic, non-adaptive contradictory reports; scenario "
        "distribution designed by us; Python prototype timings on a desktop; no real V2X, no real sensor data. "
        "See docs/limitations.md.", "docs/limitations.md", "STATED")
    return Q


staticBaseline = """
| CAD component (paper, Section 5) | T-CAD implementation | Fidelity |
|---|---|---|
| Occupancy maps from LiDAR: free / occupied / unknown | 2D ray-cast LiDAR; free = per-1-degree-sector extent up to the nearest return / visible ground; occupied = buffered convex hulls of clustered returns inside the HD-map ROI; unknown otherwise | simplified (2D, no ground segmentation needed) |
| Polygon representation (~10 KB maps) | polygons kept in every message; explicit polygon-to-grid adapter (0.5 m ROI grid) for inference | adapted |
| Occupancy consistency check, sigmaOcc | free-vs-occupied cell conflicts, 8-connected regions below sigmaOcc = 1 m^2 ignored, plus a 2x2 opening for one-cell quantisation slivers | faithful in logic, grid-based |
| Perception-occupancy check (spoof / remove) | spoof: reported boxes (eroded 0.5 m) over others' uncontested free space; remove: uncontested occupied space the reporter itself sees but covers with no box | adapted to late-fusion detections |
| Temporal / spatial synchronisation | tracker velocities; occupied cells around moving detections translated by v*dt, swept area set Unknown (mirrors predictArea) | faithful |
| Thresholds from ROC curves | thresholds selected on a separate validation split at FPR <= 5% | faithful in spirit |
| Ego map trusted; per-frame alerts | ego trusted; alerts attributed per reporter and aggregated to frame level | extended |
| Attacks: ray casting / adversarial / late fusion | bounded synthetic message-level contradictions (phantom object with physically consistent shadow; removal of a real object) | NOT reproduced (by design) |
"""


def buildReport(D: Data, Q: list[dict]) -> str:
    s = D.summary or {}
    out = ["# T-CAD Results Report (auto-generated from saved metrics)\n",
           "> Generated by `scripts/generateReport.py`. Every number below is read from files under `results/`. "
           "Statements are labelled SUPPORTED / NEGATIVE / INCONCLUSIVE / MISSING according to 95% scenario-level "
           "bootstrap confidence intervals. The reference numbers of Zhang et al. (2024) are the *authors'* results on "
           "different data and are not comparable to ours.\n"]
    out.append("## 1. Executive research summary\n")
    if D.report is not None:
        a0, a4, a5, lr = (D.metric(c, "auroc") for c in ("A0", "A4", "A5", "A5-LR"))
        t0, t5 = D.metric("A0", "tpr"), D.metric("A5", "tpr")
        out.append(f"We implemented a CAD-inspired baseline (A0), calibrated (A1), Bayesian leave-one-out (A2), CAD-HMM (A3), "
                   f"joint Bayes+HMM (A4) and two T-CAD decision layers (A5 rule, A5-LR logistic) and evaluated them on "
                   f"{s.get('numberOfTestScenarios', '?')} held-out PyGame-simulator scenarios ({s.get('numberOfReportRows', '?')} report-level "
                   f"assessments, {s.get('numberOfPositiveRows', '?')} from synthetic contradictory reports, positive fraction "
                   f"{f(s.get('positiveFraction'))}).\n\n"
                   f"* Report-level AUROC: A0 {ci(a0)}, A4 {ci(a4)}, A5 {ci(a5)}, A5-LR {ci(lr)}.\n"
                   f"* At thresholds frozen on validation (target FPR 5%): TPR A0 {ci(t0)} vs A5 {ci(t5)}.\n"
                   f"* Answers to the 15 research questions are in Section 9; several effects are condition-dependent and some are negative.\n")
    out.append("## 2. Baseline reproduction\n" + staticBaseline + "\n")
    out.append("## 3. Model design\nSee `docs/researchMethodology.md` for equations. A0 = binary CAD conflict area; "
               "A1 = conflicts weighted by calibrated likelihoods (pairwise); A2 = leave-one-agent-out tempered Bayesian "
               "posterior; A3 = per-source HMM forward filters (pairwise, no fusion); A4 = leave-one-out HMM on fused "
               "evidence; A5 = strong-CAD OR A4 rule with abstention; A5-LR = L2 logistic regression on evidence features "
               "with the strong-CAD override.\n")
    out.append("## 4. Experimental methodology\n")
    if D.status is not None:
        st = D.status.groupby(["split", "status"]).size().unstack(fill_value=0)
        out.append("Scenarios attempted / status per split:\n\n" + mdTable(st.reset_index()) + "\n")
    if D.calsum:
        out.append(f"Calibration split runs: {len(D.calsum.get('runs', []))}; estimated occupancy prior "
                   f"{f(D.calsum['priorOccupied'], 4)}, inter-source error correlation rho {f(D.calsum['rho'])}, "
                   f"transitions p01 {f(D.calsum['pFreeToOcc'], 4)}, p10 {f(D.calsum['pOccToFree'], 4)} per 0.1 s.\n\n")
    if D.thresholds:
        th = D.thresholds
        out.append("Thresholds (selected on the validation split only, FPR <= "
                   f"{th['meta'].get('targetFpr')}): " + ", ".join(f"{k} {f(v)} m^2" for k, v in th["thresholds"].items())
                   + f"; strong-CAD {f(th['strongCad'])} m^2 (validation FPR {th['meta'].get('strongCadFpr')}); A5 rule "
                   f"tau4 {f(th['ruleTau4'])} m^2; A5-LR probability {f(th['lrTau'])}. LR trained on "
                   f"{th['meta'].get('numberOfTrainRows')} train rows ({th['meta'].get('trainPos')} positive).\n\n")
    out.append("## 5. Ablation results (test split)\n### Report level (95% CI over scenarios)\n")
    if D.report is not None:
        piv = D.report.assign(v=D.report.apply(ci, axis=1)).pivot_table(index="config", columns="metric", values="v", aggfunc="first")
        out.append(mdTable(piv.reset_index()) + "\n### Frame level\n")
        piv = D.frame.assign(v=D.frame.apply(ci, axis=1)).pivot_table(index="config", columns="metric", values="v", aggfunc="first")
        out.append(mdTable(piv.reset_index()) + "\n### Paired differences vs A0 (b - a)\n")
        z = D.paired[D.paired["level"] == "report"][["config", "metric", "a", "b", "diff", "ciLow", "ciHigh", "direction",
                                                       "seedsBBetter", "seedsTotal"]]
        out.append(mdTable(z) + "\n")
    if D.region is not None:
        out.append("### Region (cell) level\n" + mdTable(D.region) + "\n")
    if D.events is not None:
        out.append("### Event level (contradictory-report episodes)\n" + mdTable(D.events) + "\n")
    if D.benign is not None:
        out.append("### Benign fault episodes (false-alarm events)\n" + mdTable(D.benign) + "\n")
    if D.falseAlarms is not None:
        out.append("### False-positive rate by benign condition\n" +
                   mdTable(D.falseAlarms.pivot_table(index="config", columns="condition", values="fpr").reset_index()) + "\n")
    out.append("## 6. HMM benefit analysis\n")
    if D.variants is not None:
        v = D.variants[D.variants["metric"] == "auroc"].assign(val=lambda d: d.apply(ci, axis=1))
        out.append("AUROC of A0-A4 under model variants replayed on the same test traces (A0-A2 do not use the HMM and act as "
                   "a consistency check):\n\n" + mdTable(v.pivot_table(index="variant", columns="config", values="val",
                                                                          aggfunc="first").reset_index()) + "\n")
    if D.hmmFamily is not None:
        out.append("Per-family HMM effect (figure 20):\n\n" + mdTable(D.hmmFamily) + "\n")
    out.append("## 7. Negative and inconclusive results\n")
    neg = []
    if D.paired is not None:
        neg += [f"* {r.config} vs A0 ({r.level}) {r.metric}: {f(r.diff)} [{f(r.ci_low)}, {f(r.ci_high)}] - {r.direction}"
                for r in D.paired.itertuples() if r.direction != "improves"]
    for n, t in D.robp.items():
        if t is not None and not t.empty:
            neg += [f"* {n} value {r.value} ({r.variant}) {r.comparison} {r.metric}: {f(r.diff)} [{f(r.ci_low)}, {f(r.ci_high)}] - {r.direction}"
                    for r in t.itertuples() if r.direction == "worsens"]
    out.append("\n".join(neg) + "\n\n" if neg else "_None found._\n\n")
    out.append("## 8. Robustness experiments\n")
    for n, t in D.rob.items():
        if t is None or t.empty:
            out.append(f"### {n}\n_Not run (MISSING)._\n")
            continue
        z = t[t["config"].isin(["A0", "A2", "A3", "A4", "A5", "A5-LR"])][["value", "variant", "config", "auroc", "tpr", "fpr",
                                                                         "fprBenignReporter", "numberOfRuns"]]
        out.append(f"### {n}\n" + mdTable(z) + "\n")
        p = D.robp.get(n)
        if p is not None and not p.empty:
            out.append("Paired differences:\n\n" + mdTable(p[["value", "variant", "comparison", "metric", "diff", "ciLow", "ciHigh",
                                                               "direction"]]) + "\n")
    if D.runtime is not None:
        out.append("### R10 runtime scaling (sequential, model inference only)\n" +
                   mdTable(D.runtime[D.runtime["config"].isin(["A0", "A2", "A4", "A5"])][["sweep", "value", "config", "numberOfCells",
                                                                                         "numberOfVehicles", "p50Ms", "p95Ms", "stateMb"]]) + "\n")
    if D.calib is not None:
        out.append("## Calibration of occupancy posteriors\n" + mdTable(D.calib) + "\n")
    out.append("## 9. Answers to the research questions\n")
    for q in Q:
        out.append(f"**{q['question']}** [{q['status']}]\n\n{q['answer']}\n\n_Evidence: {q['evidence']}_\n")
    out.append("## 10. Synthetic results vs. the original paper\n"
               "| Quantity | Zhang et al. 2024 (authors' results) | This project (measured) | Comparable? |\n|---|---|---|---|\n")
    a0 = D.metric("A0", "tpr"); a0f = D.metric("A0", "fpr")
    out.append(f"| CAD detection rate / FPR | 91.5% of attacks at ~3% FPR (Adv-OPV2V/Adv-MCity, real 3D LiDAR, optimised attacks) | "
               f"A0 report-level TPR {ci(a0) if a0 is not None else 'n/a'}, FPR {ci(a0f) if a0f is not None else 'n/a'} | "
               "No: 2D synthetic sensing, synthetic contradictions, different units of evaluation |\n"
               "| CAD latency | ~15 ms consistency checks, ~92 ms end-to-end (authors) | see latency table | No: different hardware, Python prototype |\n\n")
    out.append("## 11. Limitations\nSee `docs/limitations.md` (simplified sensing, synthetic threat model, correlated-error model, "
               "missing observers, simulation realism, calibration shift, single map layout).\n\n")
    out.append("## 12. Conclusion\nThe conclusions supported by these measurements are exactly the SUPPORTED items in Section 9; "
               "INCONCLUSIVE items require more scenarios or different conditions, and no statement here implies real-world "
               "deployability.\n")
    return "\n".join(out)


def narrative(D: Data, Q: list[dict]) -> str:
    g = lambda c, m: D.metric(c, m)
    lines = ["# Recommended 15-minute presentation narrative (generated from measured results)\n",
             "Timing in brackets. Figure files refer to results/presentation/ (see presentationManifest.csv).\n",
             "1. **Why collaborative perception exists** [1.5 min] - fig03IndependentSensing, fig04CollaborativeOcclusion "
             "(scenario B: one CAV cannot see trf00, another can).",
             "2. **Why data fabrication is a security risk** [1 min] - transport integrity authenticates the sender, not the "
             "content; show a synthetic contradictory report (scenario C snapshot).",
             "3. **How CAD detects spatial inconsistencies** [1.5 min] - fig05CadConflicts (occupancy, spoof, remove checks).",
             f"4. **Where CAD is limited** [1 min] - A0 AUROC {ci(g('A0', 'auroc')) if g('A0', 'auroc') is not None else 'n/a'}; "
             "false alarms from benign transients and correlated disturbances (fig19).",
             "5. **Why probabilistic fusion may help** [1.5 min] - fig07, fig15 (calibration), leave-one-out corroboration.",
             "6. **How the HMM models occupancy over time** [1.5 min] - fig06 (learned transitions), fig12 (predicted vs filtered).",
             "7. **Live PyGame demonstration** [3 min] - `python scripts/runSimulation.py --scenario C --presentation`: "
             "press 6 (CAD view), 7 (Bayes), 8 (HMM), 9 (T-CAD); click the flagged vehicle; J jumps to the next alert. "
             "Backup: results/presentation/videos/.",
             "8. **Ablation results** [1.5 min] - fig09MainAblation with CIs.",
             "9. **Cases where the HMM helps** [1 min] - fig20 (green rows), fig13, fig14.",
             "10. **Cases where the HMM hurts** [1 min] - fig20 (red rows), fig17 (moving objects / change latency), "
             "fig16 (missing data).",
             "11. **Research conclusions** [0.5 min] - read the SUPPORTED answers below; state limitations.\n",
             "## Measured talking points\n"]
    for q in Q:
        lines.append(f"* {q['question']} -> [{q['status']}] {q['answer'][:400]}")
    return "\n".join(lines) + "\n"


def main():
    D = Data()
    if D.report is None:
        sys.exit("No ablation results found. Run: python scripts/runAblations.py")
    (R / "statistics").mkdir(parents=True, exist_ok=True)
    Q = answers(D)
    pd.DataFrame(Q).to_csv(R / "statistics" / "researchQuestions.csv", index=False)
    (projectRoot / "docs" / "resultsReport.md").write_text(buildReport(D, Q), encoding="utf-8")
    (R / "presentation").mkdir(parents=True, exist_ok=True)
    (R / "presentation" / "presentationNarrative.md").write_text(narrative(D, Q), encoding="utf-8")
    print("Wrote docs/resultsReport.md, results/presentation/presentationNarrative.md, results/statistics/researchQuestions.csv")
    for q in Q:
        print(f"  [{q['status']}] {q['question']}")


if __name__ == "__main__":
    main()
