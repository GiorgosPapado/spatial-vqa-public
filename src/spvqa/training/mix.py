"""Question-mix cap for the training set: spatial question types must make up at least a given share of the pairs."""

from __future__ import annotations

import random
from collections import Counter
from typing import Any

SPATIAL_TYPES = ("what_relation", "where", "yes_no")


def type_counts(qa: list[dict]) -> dict[str, int]:
    return dict(sorted(Counter(r["type"] for r in qa).items()))


def cap_question_mix(qa: list[dict], min_spatial_frac: float, seed: int) -> tuple[list[dict], dict[str, Any]]:
    """Seeded downsampling of the non-spatial pairs ('What is there?', counting) so that the spatial pairs are at
    least `min_spatial_frac` of the result. Spatial pairs are never dropped. The kept pairs are a uniform sample of
    the non-spatial ones (type proportions preserved on average) and keep their original order. Deterministic for a
    given (qa order, fraction, seed). Returns (qa, report with before/after type counts)."""
    if not 0.0 <= min_spatial_frac < 1.0:
        raise ValueError(f"qa_mix.min_spatial_frac must be in [0, 1), got {min_spatial_frac}")
    spatial = [i for i, r in enumerate(qa) if r["type"] in SPATIAL_TYPES]
    other = [i for i, r in enumerate(qa) if r["type"] not in SPATIAL_TYPES]
    if min_spatial_frac > 0 and qa and not spatial:
        raise ValueError("qa_mix: no spatial question pairs in the training data, cannot reach min_spatial_frac")
    max_other = int(len(spatial) * (1.0 - min_spatial_frac) / min_spatial_frac) if min_spatial_frac > 0 else len(other)
    keep_other = other
    if len(other) > max_other:
        keep_other = sorted(random.Random(seed * 1_000_003 + 17).sample(other, max_other))
    out = [qa[i] for i in sorted(spatial + keep_other)]
    report = {
        "min_spatial_frac": min_spatial_frac,
        "seed": seed,
        "spatial_types": list(SPATIAL_TYPES),
        "before": type_counts(qa),
        "after": type_counts(out),
        "n_before": len(qa),
        "n_after": len(out),
        "spatial_frac_before": len(spatial) / len(qa) if qa else None,
        "spatial_frac_after": len(spatial) / len(out) if out else None,
    }
    return out, report
