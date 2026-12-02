"""Communication-network overlay for the PyGame viewport."""
from __future__ import annotations

import numpy as np
import pygame


def drawNetwork(surf, toScreen, rec, positions: dict, colorOk=(66, 135, 245), colorFlag=(220, 50, 47),
                 flagged: set | None = None, width: int = 1) -> None:
    """Edges sender -> receiver for messages delivered in this frame (arrivals pulse thicker)."""
    flagged = flagged or set()
    for rcv, mids in rec.inbox.items():
        for mid in mids:
            snd = mid.rsplit("-", 1)[0]
            if snd not in positions or rcv not in positions:
                continue
            col = colorFlag if (rcv, snd) in flagged else colorOk
            a, b = toScreen(positions[snd]), toScreen(positions[rcv])
            pygame.draw.line(surf, col, a, b, width + 1)
            # arrow head at the receiver
            v = np.array(b, float) - np.array(a, float)
            n = np.linalg.norm(v)
            if n > 1:
                u = v / n
                p = np.array(b) - u * 10
                left = p + np.array([-u[1], u[0]]) * 5
                right = p - np.array([-u[1], u[0]]) * 5
                pygame.draw.polygon(surf, col, [tuple(b), tuple(left), tuple(right)])
