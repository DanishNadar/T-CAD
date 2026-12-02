"""Model-side sensitivity variants (replayed on identical traces)."""
from __future__ import annotations


def transitionVariants(values: list) -> list[tuple[str, dict]]:
    """R9: HMM transition matrices. Each value is [p01, p10] (fixed, per 0.1 s frame) or 'learned'."""
    out = []
    for v in values:
        if v == "learned":
            out.append(("transLearned", {"hmm": {"transition": {"mode": "learned"}}}))
        else:
            p01, p10 = float(v[0]), float(v[1])
            out.append((f"transition{p01:g}And{p10:g}",
                        {"hmm": {"transition": {"mode": "fixed", "pFreeToOcc": p01, "pOccToFree": p10}}}))
    return out


def variantDict(spec: dict | None) -> list[tuple[str, dict]]:
    return [("main", {})] + list((spec or {}).items())
