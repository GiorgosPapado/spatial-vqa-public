"""Horizontal-flip augmentation helpers: the left/right text mirror and the per-image flip decision. Pure Python.

A flipped image is the original mirrored left-right, so every `to the left of` in its question or answer must become
`to the right of` and vice versa, simultaneously (never one after the other). The label of a mirrored image is
defined as "the original label, mirrored"; it equals what the relation rules give on the mirrored boxes (tested)."""

from __future__ import annotations

import hashlib
import re

MIRROR_VERSION = 1  # bump when the swap rule changes; recorded in metrics

_PHRASE = re.compile(r"\b([Tt])o the (left|right) of\b")
_STRAY = re.compile(r"\b(left|right)\b", re.IGNORECASE)
_OTHER = {"left": "right", "right": "left"}


def _swap(m: re.Match[str]) -> str:
    return f"{m.group(1)}o the {_OTHER[m.group(2)]} of"


def mirror_text(text: str) -> str:
    """Swap `to the left of` and `to the right of` in one pass, keeping the case of the leading T/t.
    Raises ValueError when a standalone `left`/`right` word is left over (template drift such as `left of`, `LEFT`):
    a silent miss would teach a wrong label. `light`, `bright` and `upright` are not standalone words."""
    stray = _STRAY.search(_PHRASE.sub("", text))
    if stray:
        raise ValueError(
            f"cannot mirror {text!r}: unexpected standalone {stray.group(0)!r} outside 'to the left/right of'"
        )
    return _PHRASE.sub(_swap, text)


def mirror_pair(record: dict) -> dict:
    """Copy of a QA record with question and answer mirrored. Types need no special case: the yes/no and
    what_relation questions and the where answers carry the phrases, every other text has none and is unchanged."""
    return {**record, "question": mirror_text(record["question"]), "answer": mirror_text(record["answer"])}


def flip_for(seed: int, epoch: int, image_id: str, p: float) -> bool:
    """Whether the image is mirrored in this epoch. A pure function of (seed, epoch, image_id): no RNG state, so it
    does not depend on worker count, batch position or a mid-epoch resume. All pairs of an image share the decision."""
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"flip probability must be within [0, 1], got {p}")
    if p == 0.0:
        return False
    if p == 1.0:
        return True
    digest = hashlib.sha256(f"{seed}:{epoch}:{image_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < p
