"""PyGame UI primitives: text, tables, sparklines, legends, buttons."""
from __future__ import annotations

import numpy as np
import pygame

whiteColor = (235, 235, 235)
dimColor = (150, 150, 150)
panelColor = (36, 38, 44)
panelEdgeColor = (70, 72, 80)


class Fonts:
    def __init__(self, name: str = "consolas", scale: float = 1.0):
        s = lambda n: max(int(n * scale), 8)
        self.small = pygame.font.SysFont(name, s(13))
        self.normal = pygame.font.SysFont(name, s(15))
        self.large = pygame.font.SysFont(name, s(19), bold=True)
        self.title = pygame.font.SysFont(name, s(23), bold=True)


def text(surf, font, s, pos, color=whiteColor, anchor="topleft") -> pygame.Rect:
    img = font.render(str(s), True, color)
    r = img.get_rect(**{anchor: pos})
    surf.blit(img, r)
    return r


def panel(surf, rect, title=None, fonts=None):
    pygame.draw.rect(surf, panelColor, rect, border_radius=6)
    pygame.draw.rect(surf, panelEdgeColor, rect, 1, border_radius=6)
    if title and fonts:
        text(surf, fonts.large, title, (rect[0] + 10, rect[1] + 6))
        return rect[1] + 32
    return rect[1] + 8


def kvTable(surf, fonts, rows, x, y, keyW=210, color=whiteColor, lineH=18) -> int:
    for k, v in rows:
        text(surf, fonts.small, k, (x, y), dimColor)
        col = color
        if isinstance(v, tuple):
            v, col = v
        text(surf, fonts.small, v, (x + keyW, y), col)
        y += lineH
    return y


def sparkline(surf, rect, series: list[tuple], tNow=None, yMax=None, threshold=None, fonts=None, title=None,
              shade=None):
    """series: list of (times, values, color, label); NaN values break the line (no interpolation)."""
    x0, y0, w, h = rect
    pygame.draw.rect(surf, (28, 30, 34), rect)
    pygame.draw.rect(surf, panelEdgeColor, rect, 1)
    parts = [np.asarray(s[0], float) for s in series if len(s[0])]
    allT = np.concatenate(parts) if parts else np.zeros(0)
    if allT.size == 0:
        if fonts:
            text(surf, fonts.small, (title or "") + " (no data yet)", (x0 + 4, y0 + 2), dimColor)
        return
    t0, t1 = float(allT.min()), float(max(allT.max(), allT.min() + 1.0))
    vals = np.concatenate([np.asarray(s[1], float) for s in series])
    vmax = yMax or (np.nanmax(vals) * 1.1 if np.isfinite(vals).any() and np.nanmax(vals) > 0 else 1.0)
    if threshold is not None and np.isfinite(threshold):
        vmax = max(vmax, threshold * 1.15)
    tx = lambda t: x0 + 2 + (t - t0) / (t1 - t0) * (w - 4)
    ty = lambda v: y0 + h - 2 - min(max(v / vmax, 0), 1) * (h - 14)
    if shade is not None:
        st, sm = shade
        for t, m in zip(st, sm):
            if m:
                pygame.draw.line(surf, (90, 40, 40), (tx(t), y0 + 12), (tx(t), y0 + h - 2), 2)
    if threshold is not None and np.isfinite(threshold):
        pygame.draw.line(surf, (220, 50, 47), (x0, ty(threshold)), (x0 + w, ty(threshold)), 1)
    for ts, vs, col, _ in series:
        points = []
        for t, v in zip(ts, vs):
            if np.isfinite(v):
                points.append((tx(t), ty(v)))
            else:
                if len(points) > 1:
                    pygame.draw.lines(surf, col, False, points, 2)
                elif len(points) == 1:
                    pygame.draw.circle(surf, col, points[0], 2)
                points = []
        if len(points) > 1:
            pygame.draw.lines(surf, col, False, points, 2)
        elif len(points) == 1:
            pygame.draw.circle(surf, col, points[0], 2)
    if tNow is not None:
        pygame.draw.line(surf, whiteColor, (tx(tNow), y0), (tx(tNow), y0 + h), 1)
    if fonts:
        lx = x0 + 4
        if title:
            lx = text(surf, fonts.small, title, (lx, y0 + 1), dimColor).right + 8
        for _, _, col, lab in series:
            lx = text(surf, fonts.small, lab, (lx, y0 + 1), col).right + 8
        text(surf, fonts.small, f"{vmax:.3g}", (x0 + w - 4, y0 + 1), dimColor, "topright")


def legend(surf, fonts, entries, x, y, cols=1, columnW=230) -> int:
    for i, (col, lab) in enumerate(entries):
        cx = x + (i % cols) * columnW
        cy = y + (i // cols) * 18
        pygame.draw.rect(surf, col, (cx, cy + 3, 12, 12))
        text(surf, fonts.small, lab, (cx + 18, cy), whiteColor)
    return y + ((len(entries) + cols - 1) // cols) * 18


def bar(surf, rect, frac, color, bg=(50, 52, 58)):
    pygame.draw.rect(surf, bg, rect)
    x, y, w, h = rect
    pygame.draw.rect(surf, color, (x, y, int(w * float(np.clip(frac, 0, 1))), h))
