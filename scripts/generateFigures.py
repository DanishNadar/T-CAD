"""Generate research figures, demo-scenario diagnostics and presentation exports.

Usage:
    python scripts/generateFigures.py --input results/experiments/ [--demos] [--videos] [--formats png,svg,pdf]

  research figures   -> results/figures/fig01..fig20 (+ manifest)
  --demos            -> records + exports demo scenarios A-H (seed 42) if missing:
                        results/experiments/demo_<letter>_<family>/ (per-vehicle / per-entity figures, snapshots)
  --videos           -> renders short MP4/GIF clips of the demo scenarios (requires ffmpeg or imageio)
  presentation copy  -> results/presentation/<section>/ + presentationManifest.csv
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

projectRoot = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(projectRoot / "src"))
sys.path.insert(0, str(projectRoot / "scripts"))
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("MPLBACKEND", "Agg")

import pandas as pd  # noqa: E402

from tcad.simulation.scenarios import demoAliases  # noqa: E402
from tcad.visualization.plotGenerator import generateAll  # noqa: E402
from tcad.utils.naming import camelJoin, lowerFirst, splitCamel

presentationDirectory = projectRoot / "results" / "presentation"
sections = ["overview", "scenarios", "vehicleDiagnostics", "sensorFusion", "cad", "cadHmm", "tcad", "ablations",
            "robustness", "statistics", "videos"]
demoSlides = {"A": "1", "B": "1/7", "C": "7", "D": "9", "E": "10", "F": "10", "G": "10", "H": "9/10"}


def demoDirectory(letter: str) -> Path:
    return projectRoot / "results" / "experiments" / camelJoin("demo", letter, demoAliases[letter])


def ensureDemos(letters) -> None:
    from runHeadless import recordAndExport
    for L in letters:
        d = demoDirectory(L)
        if (d / "summary.json").exists():
            continue
        print(f"  recording demo scenario {L} ({demoAliases[L]}) ...")
        recordAndExport(demoAliases[L], 42, None, d.name)


def copyDemoArtifacts(manifest: list[dict]) -> None:
    for L, family in demoAliases.items():
        d = demoDirectory(L)
        if not d.exists():
            continue
        for snap in sorted((d / "global" / "snapshots").glob("*.png"))[:2]:
            dst = presentationDirectory / "scenarios" / camelJoin(L, family, snap.name)
            shutil.copy2(snap, dst)
            manifest.append({"filePath": str(dst.relative_to(projectRoot)), "figure": snap.stem, "kind": "measured",
                             "experimentId": d.name, "scenarioId": camelJoin(family, "seed42"), "vehicleOrEntity": lowerFirst(snap.stem.split("To")[-1]),
                             "description": f"Scenario {L} anomaly snapshot (evidence summary in matching .json)",
                             "metrics": "A0..A5 scores, posteriors", "suggestedSlide": demoSlides[L], "section": "scenarios"})
        for vehicle in sorted((d / "vehicles").glob("cav*"))[:4]:
            for fig in ("anomalyScores", "hmmBeliefs", "trajectory", "occupancyTimeline", "communicationEvents",
                        "sensorConfidence", "bayesianBeliefs", "temporalSurprise"):
                src = vehicle / "figures" / f"{fig}.png"
                if src.exists() and (L in ("C", "H", "D") or fig in ("anomalyScores", "trajectory")):
                    dst = presentationDirectory / "vehicleDiagnostics" / f"{camelJoin(L, vehicle.name, fig)}.png"
                    shutil.copy2(src, dst)
                    manifest.append({"filePath": str(dst.relative_to(projectRoot)), "figure": camelJoin(L, vehicle.name, fig),
                                     "kind": "measured", "experimentId": d.name, "scenarioId": camelJoin(family, "seed42"),
                                     "vehicleOrEntity": vehicle.name, "description": f"{vehicle.name} {splitCamel(fig)} (scenario {L})",
                                     "metrics": fig, "suggestedSlide": demoSlides[L], "section": "vehicleDiagnostics"})
        for ent in sorted((d / "entities").glob("*"))[:3] if L == "B" else []:
            for src in sorted((ent / "figures").glob("*.png")):
                dst = presentationDirectory / "vehicleDiagnostics" / camelJoin(L, "entity", ent.name, src.name)
                shutil.copy2(src, dst)
                manifest.append({"filePath": str(dst.relative_to(projectRoot)), "figure": dst.stem, "kind": "measured",
                                 "experimentId": d.name, "scenarioId": camelJoin(family, "seed42"), "vehicleOrEntity": ent.name,
                                 "description": f"entity {ent.name}: {splitCamel(src.stem)}", "metrics": "detections, visibility",
                                 "suggestedSlide": "1/7", "section": "vehicleDiagnostics"})


def makeVideos(manifest: list[dict]) -> None:
    from tcad.visualization.exporters import encodeVideo
    from tcad.visualization.pygameRenderer import renderFramesHeadless
    from tcad.visualization.replay import ReplaySession
    clips = [("C", "cad", None), ("B", "world", "cav00"), ("H", "tcad", None), ("D", "hmm", None)]
    for L, view, vehicle in clips:
        d = demoDirectory(L)
        if not (d / "trace.pkl.gz").exists():
            continue
        s = ReplaySession(d / "trace.pkl.gz")
        out = presentationDirectory / "videos" / camelJoin(L, demoAliases[L], view)
        n = renderFramesHeadless(s, range(0, s.numberOfFrames, 2), out, view, vehicle)
        ok, message = encodeVideo(out, out.with_suffix(".mp4"), fps=5)
        vid = out.with_suffix(".mp4") if out.with_suffix(".mp4").exists() else out.with_suffix(".gif")
        print(f"  video {L}/{view}: {n} frames, {message}")
        manifest.append({"filePath": str((vid if vid.exists() else out).relative_to(projectRoot)), "figure": out.name,
                         "kind": "measured", "experimentId": d.name, "scenarioId": camelJoin(demoAliases[L], "seed42"),
                         "vehicleOrEntity": vehicle or "", "description": f"Replay of scenario {L} in the {view} view (every 2nd frame)",
                         "metrics": "live model outputs", "suggestedSlide": "7", "section": "videos"})


def main(argv=None):
    argumentParser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    argumentParser.add_argument("--input", default="results/experiments/")
    argumentParser.add_argument("--demos", action="store_true")
    argumentParser.add_argument("--videos", action="store_true")
    argumentParser.add_argument("--formats", default="png,svg,pdf")
    argumentParser.add_argument("--only", default=None, help="comma-separated figure name fragments")
    arguments = argumentParser.parse_args(argv)
    for s in sections:
        (presentationDirectory / s).mkdir(parents=True, exist_ok=True)
        if not arguments.only:   # full regeneration: drop previously generated copies (never source data)
            for old in (presentationDirectory / s).glob("*"):
                if old.is_file() and old.suffix in (".png", ".svg", ".pdf", ".mp4", ".gif"):
                    old.unlink()
    if arguments.demos:
        ensureDemos(list(demoAliases))
    figDirectory = projectRoot / "results" / "figures"
    man = generateAll(figDirectory, tuple(arguments.formats.split(",")), arguments.only.split(",") if arguments.only else None)
    rows = man.to_dict("records")
    for r in rows:
        if r["filePath"]:
            src = projectRoot / r["filePath"]
            dst = presentationDirectory / (r["section"] or "overview") / src.name
            shutil.copy2(src, dst)
            r["presentationCopy"] = str(dst.relative_to(projectRoot))
    copyDemoArtifacts(rows)
    if arguments.videos:
        makeVideos(rows)
    out = pd.DataFrame(rows)
    out.to_csv(presentationDirectory / "presentationManifest.csv", index=False)
    man.to_csv(figDirectory / "figureManifest.csv", index=False)
    missing = out[out["kind"] == "missing"]
    print(f"Figures: {int((man['kind'] != 'missing').sum())} generated, {len(missing)} missing")
    for _, m in missing.iterrows():
        print(f"   missing {m['figure']}: {m['description']}")
    print(f"Manifest: {presentationDirectory / 'presentationManifest.csv'} ({len(out)} artefacts)")


if __name__ == "__main__":
    main()
