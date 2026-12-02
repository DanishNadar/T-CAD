"""Figure / frame / video export helpers and the shared research plotting style."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib  # noqa: E402

matplotlib.use(os.environ.get("MPLBACKEND", "Agg"))
import matplotlib.pyplot as plt  # noqa: E402

# Semantic palette (matches configs/visualization.yaml and the PyGame interface)
sensingColor = "#4287f5"        # blue   - raw perception
consistentColor = "#2ea043"     # green  - consistent / verified
uncertainColor = "#e6b41e"      # yellow - uncertain evidence
conflictColor = "#dc322f"       # red    - contradictions / alerts
probabilisticColor = "#8c50c8"  # purple - HMM / probabilistic inference
unknownColor = "#787878"        # gray   - unknown / unobserved
configColors = {"A0": "#444444", "A1": "#4287f5", "A2": "#17a2b8", "A3": "#8c50c8", "A4": "#b03a8c",
                 "A5": "#dc322f", "A5-LR": "#e67e22"}

plotStyle = {"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "legend.fontsize": 8,
         "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100, "savefig.bbox": "tight",
         "axes.grid": True, "grid.alpha": 0.25, "font.family": "DejaVu Sans"}
plt.rcParams.update(plotStyle)


def provenance(axOrFig, text: str) -> None:
    """Small provenance footer (experiment / data source) on every figure."""
    fig = axOrFig if hasattr(axOrFig, "text") and not hasattr(axOrFig, "plot") else axOrFig.figure
    fig.text(0.995, 0.005, text, ha="right", va="bottom", fontsize=6, color="#666666")


def saveFigure(fig, pathStem: Path, formats=("png", "svg", "pdf"), dpi: int = 200) -> list[Path]:
    pathStem = Path(pathStem)
    pathStem.parent.mkdir(parents=True, exist_ok=True)
    out = []
    for fmt in formats:
        p = pathStem.with_suffix(f".{fmt}")
        fig.savefig(p, dpi=dpi)
        out.append(p)
    plt.close(fig)
    return out


def encodeVideo(frameDirectory: Path, outPath: Path, fps: int = 10) -> tuple[bool, str]:
    """Encode numbered PNG frames (frame00000.png ...) into MP4 (ffmpeg) or GIF (imageio).
    Returns (success, message). If no encoder is available the frames remain on disk."""
    frameDirectory, outPath = Path(frameDirectory), Path(outPath)
    frames = sorted(frameDirectory.glob("frame*.png"))
    if not frames:
        return False, f"no frames in {frameDirectory}"
    if outPath.suffix == ".mp4" and shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(frameDirectory / "frame%05d.png"),
               "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p", str(outPath)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        return (r.returncode == 0, r.stderr.strip() or f"wrote {outPath}")
    try:
        import imageio.v2 as imageio
        gif = outPath.with_suffix(".gif")
        with imageio.get_writer(gif, mode="I", duration=1.0 / fps, loop=0) as w:
            for f in frames:
                w.append_data(imageio.imread(f))
        return True, f"wrote {gif}"
    except Exception as exc:  # pragma: no cover
        return False, (f"No encoder available ({exc}). Frames kept in {frameDirectory}; encode with: "
                       f"ffmpeg -framerate {fps} -i {frameDirectory}/frame%05d.png -pix_fmt yuv420p out.mp4")
