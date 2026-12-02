"""Replay a recorded experiment (deterministic; independent of frame rate).

Usage:
    python scripts/replayExperiment.py --runId contradictoryS42                 # interactive replay
    python scripts/replayExperiment.py --runId contradictoryS42 --exportVideo --start 5 --end 10 --view cad
    python scripts/replayExperiment.py --runId contradictoryS42 --verify        # re-run models, compare to saved rows

--exportVideo renders the interval headlessly to results/replays/<runId>/video_<view>_<start>_<end>/frame_%05d.png
and encodes MP4 (ffmpeg) or GIF (imageio) when available; otherwise the numbered frames remain.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

projectRoot = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(projectRoot / "src"))
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

viewNames = ["world", "perception", "lidar", "fusion", "occupancy", "cad", "bayes", "hmm", "tcad", "gt", "network"]


def findTrace(runId: str) -> Path:
    p = Path(runId)
    if p.suffix == ".gz" and p.exists():
        return p
    for base in (projectRoot / "results" / "experiments",):
        q = base / runId / "trace.pkl.gz"
        if q.exists():
            return q
    avail = sorted(d.name for d in (projectRoot / "results" / "experiments").glob("*") if (d / "trace.pkl.gz").exists())
    sys.exit(f"No recorded trace for run id '{runId}'. Record one with\n"
             f"  python scripts/runHeadless.py --scenario contradictory --seed 42\n"
             f"Available: {', '.join(avail[:20]) or 'none'}")


def verify(tracePath: Path) -> bool:
    import numpy as np
    import pandas as pd

    from tcad.visualization.replay import ReplaySession
    s = ReplaySession(tracePath)
    while s.step():
        pass
    rows = pd.DataFrame(s.rows)
    saved = tracePath.parent / "global" / "reportRows.csv"
    if not saved.exists():
        print(f"Replayed {len(rows)} rows (no saved rows at {saved} to compare)")
        return True
    ref = pd.read_csv(saved)
    cols = ["A0Score", "A1Score", "A2Score", "A3Score", "A4Score", "A5Score"]
    ok = len(ref) == len(rows) and all(np.allclose(ref[c].to_numpy(), rows[c].to_numpy(), rtol=1e-9, atol=1e-9) for c in cols)
    print(f"Replay determinism check: {'IDENTICAL' if ok else 'MISMATCH'} ({len(rows)} rows vs {len(ref)} saved)")
    return ok


def main(argv=None):
    argumentParser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    argumentParser.add_argument("--runId", required=True)
    argumentParser.add_argument("--exportVideo", action="store_true")
    argumentParser.add_argument("--start", type=float, default=0.0, help="interval start (s)")
    argumentParser.add_argument("--end", type=float, default=None, help="interval end (s)")
    argumentParser.add_argument("--view", default="world", choices=viewNames)
    argumentParser.add_argument("--vehicle", default=None)
    argumentParser.add_argument("--fps", type=int, default=10)
    argumentParser.add_argument("--verify", action="store_true")
    arguments = argumentParser.parse_args(argv)
    path = findTrace(arguments.runId)
    if arguments.verify:
        sys.exit(0 if verify(path) else 1)
    from tcad.visualization.replay import ReplaySession
    if arguments.exportVideo:
        from tcad.visualization.exporters import encodeVideo
        from tcad.utils.naming import camelJoin
        from tcad.visualization.pygameRenderer import renderFramesHeadless
        s = ReplaySession(path)
        dt = float(s.configuration["simulation"]["dt"])
        k0 = int(round(arguments.start / dt))
        k1 = min(int(round((arguments.end if arguments.end is not None else s.numberOfFrames * dt) / dt)), s.numberOfFrames - 1)
        out = projectRoot / "results" / "replays" / s.runId / camelJoin("video", arguments.view, f"{arguments.start:g}s", (format(arguments.end, "g") + "s") if arguments.end is not None else "end").replace(".", "p")
        n = renderFramesHeadless(s, range(k0, k1 + 1), out, arguments.view, arguments.vehicle)
        ok, message = encodeVideo(out, out.with_suffix(".mp4"), arguments.fps)
        print(f"Rendered {n} frames to {out}\n{message}")
        return
    from tcad.utils.config import loadConfig
    from tcad.visualization.pygameRenderer import TCADApp
    configuration = loadConfig()

    def factory(_key, _seed):
        return ReplaySession(path)

    TCADApp(factory, configuration, "C", 0).run()


if __name__ == "__main__":
    main()
