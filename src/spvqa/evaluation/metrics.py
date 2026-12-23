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


_INT = re.compile(r"-?\d+")


def where_clauses_of(answer: str) -> list[str]:
    """Clauses of a 'where' answer ('To the left of the bowl and above the plate.'), normalised, in order."""
    t = normalise_answer(answer)
    return [c for c in t.split(" and ") if c] if t else []


def items_of(answer: str) -> list[str]:
    """Items of a 'what is there' answer ('A cup, 2 bowls.'), normalised, in order."""
    t = normalise_answer(answer)
    return [c.strip() for c in t.split(",") if c.strip()] if t else []


def _overlap_f1(pred: Counter, gold: Counter) -> float:
    n_p, n_g = sum(pred.values()), sum(gold.values())
    if not n_p and not n_g:
        return 1.0
    hit = sum((pred & gold).values())
    if not hit:
        return 0.0
    p, r = hit / n_p, hit / n_g
    return 2 * p * r / (p + r)


def _bag(kind: str, text: str) -> Counter:
    """where -> set of clauses (duplicates collapse); what_is_there -> multiset of items."""
    if kind == "where":
        return Counter(set(where_clauses_of(text)))
    return Counter(items_of(text))


def set_match(kind: str, pred: str, gold: str) -> bool:
    """Order-insensitive equality: clause sets for 'where', item multisets for 'what_is_there'."""
    return _bag(kind, pred) == _bag(kind, gold)


def set_f1(kind: str, pred: str, gold: str) -> float:
    """Clause-set F1 for 'where', item F1 for 'what_is_there'. Both empty counts as 1.0."""
    return _overlap_f1(_bag(kind, pred), _bag(kind, gold))


def count_error(pred: str, gold: str) -> int | None:
    """|pred - gold| for count answers ('3.'); None when the prediction has no integer."""
    p, g = _INT.search(str(pred)), _INT.search(str(gold))
    if p is None or g is None:
        return None
    return abs(int(p.group()) - int(g.group()))


def extra_metrics(records: list[dict], preds: list[str]) -> dict[str, Any]:
    """ADDITIONAL metrics, never a replacement for EM (see score): per type 'where' / 'what_is_there' the strict
    EM, the order-insensitive set-EM and the mean F1; per count type the mean absolute error and the number of
    predictions without a number (left out of the MAE)."""
    acc: dict[str, dict[str, float]] = {}
    for rec, pred in zip(records, preds, strict=True):
        t = rec["type"]
        cell = acc.setdefault(t, {"n": 0, "em": 0, "set_em": 0, "f1": 0.0, "abs_err": 0, "n_num": 0})
        cell["n"] += 1
        if t in ("where", "what_is_there"):
            cell["em"] += is_match(pred, rec["answer"])
            cell["set_em"] += set_match(t, pred, rec["answer"])
            cell["f1"] += set_f1(t, pred, rec["answer"])
        elif t in ("count_class", "count_total"):
            err = count_error(pred, rec["answer"])
            if err is not None:
                cell["abs_err"] += err
                cell["n_num"] += 1
    out: dict[str, Any] = {}
    for t, c in sorted(acc.items()):
        if t in ("where", "what_is_there"):
            out[t] = {"n": c["n"], "em": c["em"] / c["n"], "set_em": c["set_em"] / c["n"], "f1": c["f1"] / c["n"]}
        elif t in ("count_class", "count_total"):
            out[t] = {
                "n": c["n"],
                "mae": c["abs_err"] / c["n_num"] if c["n_num"] else None,
                "n_unparsable": c["n"] - c["n_num"],
            }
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
