"""Exact-match scoring, baselines and image-level bootstrap CIs. Pure Python: no torch, no model."""

from __future__ import annotations

import random
import re
from collections import Counter
from typing import Any, Iterable

from ..data.relations import PHRASE

_SPACE = re.compile(r"\s+")


def normalise_answer(text: str) -> str:
    """lowercase, trim, drop trailing period(s), collapse whitespace. Nothing else: 'a cup' != 'cup'."""
    t = _SPACE.sub(" ", str(text).strip().lower())
    return t.rstrip(".").strip()


def is_match(pred: str, gold: str) -> bool:
    return normalise_answer(pred) == normalise_answer(gold)


def relations_of(rec: dict) -> list[str]:
    """Relations a record is about, read from the template text (qa.jsonl has no relation field).
    what_relation and yes_no: the one in the question; where: those in the answer; other types: none."""
    t = rec.get("type")
    if t in ("what_relation", "yes_no"):
        text = rec["question"].lower()
    elif t == "where":
        text = rec["answer"].lower()
    else:
        return []
    return [rel for rel, phrase in PHRASE.items() if re.search(rf"\b{re.escape(phrase)}\b", text)]


def _keys(rec: dict) -> list[str]:
    return [f"type:{rec['type']}"] + [f"relation:{rec['type']}:{r}" for r in relations_of(rec)]


def per_image_counts(records: list[dict], preds: list[str]) -> dict[str, dict[str, list[int]]]:
    """image_id -> group key -> [correct, total]."""
    out: dict[str, dict[str, list[int]]] = {}
    for rec, pred in zip(records, preds, strict=True):
        ok = int(is_match(pred, rec["answer"]))
        cell = out.setdefault(str(rec["image_id"]), {})
        for k in _keys(rec):
            c = cell.setdefault(k, [0, 0])
            c[0] += ok
            c[1] += 1
    return out


def _summary(totals: dict[str, list[int]]) -> dict[str, float | None]:
    """Group totals -> EM per group plus 'micro' (all pairs) and 'macro' (mean over question types)."""
    em: dict[str, float | None] = {k: (c / t if t else None) for k, (c, t) in totals.items()}
    types = [k for k in totals if k.startswith("type:") and totals[k][1]]
    em["micro"] = sum(totals[k][0] for k in types) / max(1, sum(totals[k][1] for k in types)) if types else None
    em["macro"] = sum(em[k] for k in types) / len(types) if types else None
    return em


def _sum_images(images: Iterable[dict[str, list[int]]], keys: list[str]) -> dict[str, list[int]]:
    totals = {k: [0, 0] for k in keys}
    for cell in images:
        for k, (c, t) in cell.items():
            totals[k][0] += c
            totals[k][1] += t
    return totals


def bootstrap_ci(
    counts: dict[str, dict[str, list[int]]], n_boot: int, seed: int, level: float = 0.95
) -> dict[str, list[float]]:
    """Percentile CI per group (and micro/macro), resampling whole images with replacement. Seeded."""
    ids = sorted(counts)
    keys = sorted({k for cell in counts.values() for k in cell})
    if not ids or n_boot <= 0:
        return {}
    rng = random.Random(seed)
    cells = [counts[i] for i in ids]
    draws: dict[str, list[float]] = {}
    for _ in range(n_boot):
        em = _summary(_sum_images((cells[j] for j in rng.choices(range(len(cells)), k=len(cells))), keys))
        for k, v in em.items():
            if v is not None:
                draws.setdefault(k, []).append(v)
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    out = {}
    for k, vals in draws.items():
        vals.sort()
        out[k] = [vals[int(lo * (len(vals) - 1))], vals[int(round(hi * (len(vals) - 1)))]]
    return out


def score(records: list[dict], preds: list[str], n_boot: int = 1000, seed: int = 42) -> dict[str, Any]:
    """Exact match overall (micro), macro over types, per type, per relation, each with a bootstrap CI."""
    if not records:
        return {"n": 0}
    counts = per_image_counts(records, preds)
    keys = sorted({k for cell in counts.values() for k in cell})
    totals = _sum_images(counts.values(), keys)
    em = _summary(totals)
    ci = bootstrap_ci(counts, n_boot, seed)

    def entry(k: str) -> dict[str, Any]:
        return {"em": em[k], "n": totals[k][1] if k in totals else len(records), "ci95": ci.get(k)}

    return {
        "n": len(records),
        "n_images": len(counts),
        "n_boot": n_boot,
        "seed": seed,
        "micro": {"em": em["micro"], "ci95": ci.get("micro")},
        "macro": {"em": em["macro"], "ci95": ci.get("macro")},
        "per_type": {k[5:]: entry(k) for k in keys if k.startswith("type:")},
        "per_relation": {k[9:]: entry(k) for k in keys if k.startswith("relation:")},
    }


def score_by_completeness(records: list[dict], preds: list[str], n_boot: int = 1000, seed: int = 42) -> dict[str, Any]:
    """'all', plus 'complete' / 'incomplete' (scene.complete of the record; missing counts as incomplete)."""
    out = {"all": score(records, preds, n_boot, seed)}
    for name, flag in (("complete", True), ("incomplete", False)):
        idx = [i for i, r in enumerate(records) if bool(r.get("complete")) is flag]
        out[name] = score([records[i] for i in idx], [preds[i] for i in idx], n_boot, seed)
    return out


class Baselines:
    """Answer predictors fitted on train qa only. None of them sees an image.
    majority_global: the most common train answer. majority_per_type: the most common one of the question's type.
    question_only: the most common train answer to the exact same (normalised) question, else the type majority."""

    def __init__(self, train: list[dict]):
        if not train:
            raise ValueError("baselines need a non-empty train qa set")
        self.global_ = _top(Counter(normalise_answer(r["answer"]) for r in train))
        by_type: dict[str, Counter] = {}
        by_q: dict[str, Counter] = {}
        for r in train:
            a = normalise_answer(r["answer"])
            by_type.setdefault(r["type"], Counter())[a] += 1
            by_q.setdefault(normalise_answer(r["question"]), Counter())[a] += 1
        self.by_type = {t: _top(c) for t, c in by_type.items()}
        self.by_question = {q: _top(c) for q, c in by_q.items()}

    def predict(self, name: str, rec: dict) -> str:
        if name == "majority_global":
            return self.global_
        t = self.by_type.get(rec["type"], self.global_)
        if name == "majority_per_type":
            return t
        if name == "question_only":
            return self.by_question.get(normalise_answer(rec["question"]), t)
        raise KeyError(name)

    names = ("majority_global", "majority_per_type", "question_only")


def _top(c: Counter) -> str:
    """Most common; ties broken alphabetically so the result is deterministic."""
    return min(c, key=lambda a: (-c[a], a))
