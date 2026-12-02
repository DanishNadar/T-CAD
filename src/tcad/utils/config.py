"""Configuration loading with deep merging and stable identifiers."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import yaml

projectRoot = Path(__file__).resolve().parents[3]
defaultConfigDirectory = projectRoot / "configs"
defaultConfigFiles = (
    "default.yaml", "simulation.yaml", "sensors.yaml", "network.yaml", "cad.yaml",
    "fusion.yaml", "hmm.yaml", "experiments.yaml", "visualization.yaml",
)


def deepMerge(base: dict, override: dict) -> dict:
    """Return a new dict with ``override`` recursively merged into ``base``."""
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deepMerge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def loadYaml(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Configuration file {path} must contain a mapping at top level")
    return data


def loadConfig(extraFiles: Iterable[str | Path] = (), overrides: dict | None = None,
                configDirectory: str | Path | None = None) -> dict:
    """Load all default config files, then optional extra files, then overrides."""
    cdir = Path(configDirectory) if configDirectory else defaultConfigDirectory
    configuration: dict = {}
    for name in defaultConfigFiles:
        p = cdir / name
        if p.exists():
            configuration = deepMerge(configuration, loadYaml(p))
    for f in extraFiles:
        f = Path(f)
        if f.name in defaultConfigFiles and f.resolve().parent == cdir.resolve():
            continue  # already loaded
        configuration = deepMerge(configuration, loadYaml(f))
    if overrides:
        configuration = deepMerge(configuration, overrides)
    return configuration


def setByPath(configuration: dict, dotted: str, value: Any) -> dict:
    """Set ``cfg['a']['b']['c'] = value`` for dotted key ``a.b.c`` (in place, returns cfg)."""
    keys = dotted.split(".")
    node = configuration
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    node[keys[-1]] = value
    return configuration


def getByPath(configuration: dict, dotted: str, default: Any = None) -> Any:
    node: Any = configuration
    for k in dotted.split("."):
        if not isinstance(node, dict) or k not in node:
            return default
        node = node[k]
    return node


def configHash(configuration: dict, length: int = 10) -> str:
    """Stable short hash identifying a configuration."""
    payload = json.dumps(configuration, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:length]


def saveYaml(configuration: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(configuration, fh, sort_keys=False)
