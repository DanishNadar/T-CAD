"""camelCase helpers for names built at run time (run ids, file names, record keys)."""
from __future__ import annotations

import re


def upperFirst(text: str) -> str:
    """Capitalise the first character only ("transientNoise" -> "TransientNoise")."""
    return text[:1].upper() + text[1:]


def lowerFirst(text: str) -> str:
    """Lower-case the first character only ("Cav01" -> "cav01")."""
    return text[:1].lower() + text[1:]


def camelJoin(*parts) -> str:
    """Join name parts into one camelCase name: camelJoin("test", "transientNoise", "seed4000")."""
    textParts = [str(part) for part in parts if str(part) != ""]
    if not textParts:
        return ""
    return textParts[0] + "".join(upperFirst(part) for part in textParts[1:])


def splitCamel(text: str) -> str:
    """Readable label from a camelCase name ("anomalyScores" -> "anomaly scores")."""
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text).lower()


def makeRunId(prefix: str, family: str, seed: int, *extraParts) -> str:
    """Run identifier such as "testTransientNoiseSeed4000" or "R1SensorNoiseScale2TransientNoiseSeed5000"."""
    return camelJoin(prefix, *extraParts, family, f"seed{seed}")
