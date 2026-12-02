"""Drive the interactive TCADApp through every control with SDL's dummy video driver."""
import os

import pygame
import pytest


@pytest.mark.slow
def testAllControls(tmp_path, monkeypatch, configuration):
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    from tcad.visualization import pygameRenderer as pr
    from tcad.visualization.replay import LiveSession
    monkeypatch.setattr(pr, "projectRoot", tmp_path)          # captures/exports go to tmp

    app = pr.TCADApp(lambda key, seed: LiveSession(key, seed, configuration, 3.0), configuration, "C", 3, headless=True)
    key = lambda k, mod=0: pygame.event.Event(pygame.KEYDOWN, key=k, mod=mod)
    for _ in range(12):
        assert app.advance()
    for k in list(pr.viewsByKey):
        app.handle(key(k))
        app.render()
    for k in (pygame.K_l, pygame.K_g, pygame.K_c, pygame.K_f, pygame.K_d, pygame.K_p, pygame.K_h, pygame.K_z,
              pygame.K_UP, pygame.K_DOWN, pygame.K_TAB, pygame.K_RIGHT, pygame.K_SPACE, pygame.K_SPACE):
        app.handle(key(k))
        app.render()
    app.handle(key(pygame.K_LEFT))                               # step back (deterministic recompute)
    app.render()
    # select a vehicle, an entity and a region with the mouse
    fs = app.session.current()
    cav = next(s for s in fs.truth.entityStates if s["kind"] == "cav" and s["active"])
    other = next(s for s in fs.truth.entityStates if s["kind"] in ("traffic", "parked") and s["active"])
    app.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=app.toScreen((cav["x"], cav["y"]))))
    assert app.selected == cav["entityId"]
    app.render()
    app.clickWorld(app.toScreen((other["x"], other["y"])), 0)
    assert app.entity == other["entityId"]
    app.render()
    app.clickWorld(app.toScreen((0.0, 0.0)), pygame.KMOD_CTRL)
    assert app.region is not None
    app.entity = None
    app.render()
    app.handle(key(pygame.K_s))
    app.handle(key(pygame.K_e))
    assert list((tmp_path / "results" / "replays").rglob("*.png")) and list((tmp_path / "results" / "replays").rglob("*.json"))
    app.handle(key(pygame.K_j))                                  # jump to next alert (or end)
    app.render()
    app.handle(key(pygame.K_n))                                  # next scenario (D)
    assert app.scenarioKey == "D"
    app.render()
    assert app.handle(pygame.event.Event(pygame.QUIT)) is False
    pygame.quit()
