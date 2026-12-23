"""Text-only and class-pair prior baselines per relation on val, against the model on the same rows (R0).

question-only: the most common train answer to the exact same question (metrics.Baselines), no image.
class-pair prior: relation counts per (class A, relation, class B) over the train meta relations, no image. For
what_relation and where it is also GIVEN information the model has to find itself (the gold object list of the
image, or the gold anchor), so it is not a like-for-like competitor there. All of it is agreement with rule labels."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ..data.qa import _cap
from ..data.qa_parse import parse
from ..data.relations import INVERSE, PHRASE, RELATIONS
from ..data.text import display_name, with_article
from .metrics import Baselines, score, where_clauses_of


class PairPrior:
    def __init__(self) -> None:
        self.pair: Counter = Counter()  # (subject class, relation, object class)
        self.subj: Counter = Counter()
        self.obj: Counter = Counter()

    def add_scene(self, meta: dict[str, Any]) -> None:
        name = {o["uid"]: display_name(o["label"]) for o in meta["objects"]}
        for s, rel, o in meta["relations"]:
            self.pair[(name[s], rel, name[o])] += 1
            self.subj[(name[s], rel)] += 1
            self.obj[(rel, name[o])] += 1

    def seen(self, a: str, rel: str, b: str) -> bool:
        return bool(self.pair[(a, rel, b)] + self.pair[(a, INVERSE[rel], b)])

    def yes_no(self, a: str, rel: str, b: str) -> str:
        """Yes if train scenes show 'A rel B' at least as often as the inverse; unseen or tied pairs back off to
        the two class marginals, then to 'Yes.'."""
        inv = INVERSE[rel]
        d = self.pair[(a, rel, b)] - self.pair[(a, inv, b)]
        if d == 0:
            d = self.subj[(a, rel)] + self.obj[(rel, b)] - self.subj[(a, inv)] - self.obj[(inv, b)]
        return "No." if d < 0 else "Yes."

    def share(self, a: str, rel: str, b: str) -> float:
        total = sum(self.pair[(a, r, b)] for r in RELATIONS)
        return self.pair[(a, rel, b)] / total if total else 0.0

    def best_subject(self, rel: str, b: str, names: list[str]) -> str | None:
        """Among the image's other object classes, the one most often `rel` of b."""
        pool = sorted(n for n in set(names) if n != b)
        if not pool:
            return None
        return max(pool, key=lambda a: (self.share(a, rel, b), self.pair[(a, rel, b)], self.subj[(a, rel)]))

    def top_relation(self, a: str, b: str) -> str:
        return max(RELATIONS, key=lambda r: (self.pair[(a, r, b)], self.subj[(a, r)] + self.obj[(r, b)]))


def _clauses_by_relation(answer: str) -> list[tuple[str, str]]:
    """(relation, clause) for each clause of a 'where' answer."""
    out = []
    for clause in where_clauses_of(answer):
        rel = next((r for r, p in PHRASE.items() if clause.startswith(f"{p} the ")), None)
        if rel:
            out.append((rel, clause))
    return out


def where_recall(rows: list[dict], model: list[str], qonly: list[str], prior: PairPrior) -> dict[str, Any]:
    """Per relation, the share of gold 'where' clauses that are reproduced. The prior column is given the gold
    anchor and names its most frequent relation for the pair: it can only hit one clause per pair."""
    cells: dict[str, Counter] = defaultdict(Counter)
    for row, m, q in zip(rows, model, qonly, strict=True):
        if row["type"] != "where":
            continue
        a = parse(row["question"]).subject
        said_m, said_q = set(where_clauses_of(m)), set(where_clauses_of(q))
        for rel, clause in _clauses_by_relation(row["answer"]):
            anchor = clause.removeprefix(f"{PHRASE[rel]} the ")
            c = cells[rel]
            c["n"] += 1
            c["model"] += clause in said_m
            c["question_only"] += clause in said_q
            c["prior_given_anchor"] += prior.top_relation(a, anchor) == rel
    return {
        rel: {"n": c["n"], **{k: c[k] / c["n"] for k in ("model", "question_only", "prior_given_anchor")}}
        for rel, c in sorted(cells.items())
    }


def left_right_clauses(rows: list[dict], preds: list[str]) -> dict[str, int]:
    """How many left/right clauses the gold 'where' answers hold, and how many the model wrote in them."""
    out = {"answers": 0, "gold": 0, "predicted": 0}
    for row, pred in zip(rows, preds, strict=True):
        if row["type"] != "where":
            continue
        out["answers"] += 1
        for key, text in (("gold", row["answer"]), ("predicted", pred)):
            out[key] += sum(rel in ("left", "right") for rel, _ in _clauses_by_relation(text))
    return out


def _per_relation(rows: list[dict], preds: dict[str, list[str]], qtype: str, n_boot: int) -> dict[str, Any]:
    idx = [i for i, r in enumerate(rows) if r["type"] == qtype]
    scored = {k: score([rows[i] for i in idx], [p[i] for i in idx], n_boot=n_boot) for k, p in preds.items()}
    out: dict[str, Any] = {}
    for key, entry in scored["model"]["per_relation"].items():
        rel = key.split(":", 1)[1]
        out[rel] = {"n": entry["n"]}
        for name, s in scored.items():
            out[rel][name] = s["per_relation"][key]["em"]
            out[rel][f"{name}_ci95"] = s["per_relation"][key]["ci95"]
    return out


def baseline_report(
    *,
    val_rows: list[dict],
    model_preds: list[str],
    train_qa: list[dict],
    prior: PairPrior,
    val_dir: Path,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Model, question-only and class-pair prior on the same val rows, per relation."""
    base = Baselines(train_qa)
    qonly = [base.predict("question_only", r) for r in val_rows]
    prior_preds: list[str] = []
    unseen: Counter = Counter()
    names: dict[str, list[str]] = {}
    for row, fallback in zip(val_rows, qonly, strict=True):
        p, sid = parse(row["question"]), str(row["image_id"])
        if row["type"] == "yes_no":
            prior_preds.append(prior.yes_no(p.subject, p.rel, p.obj))
            unseen[p.rel] += not prior.seen(p.subject, p.rel, p.obj)
        elif row["type"] == "what_relation":
            if sid not in names:
                meta = json.loads((Path(val_dir) / "meta" / f"{sid}.json").read_text(encoding="utf-8"))
                names[sid] = [display_name(o["label"]) for o in meta["objects"]]
            best = prior.best_subject(p.rel, p.obj, names[sid])
            prior_preds.append(_cap(with_article(best)) + "." if best else fallback)
        else:
            prior_preds.append(fallback)
    preds = {"model": model_preds, "question_only": qonly, "prior": prior_preds}
    return {
        "yes_no": _per_relation(val_rows, preds, "yes_no", n_boot),
        "what_relation": _per_relation(val_rows, preds, "what_relation", n_boot),
        "where_clause_recall": where_recall(val_rows, model_preds, qonly, prior),
        "where_left_right": left_right_clauses(val_rows, model_preds),
        "yes_no_unseen_pairs": dict(unseen),
    }
