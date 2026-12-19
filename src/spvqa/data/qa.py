"""Question/answer pairs from a Scene, deterministic given the per-image seed.

Templates carried over from the original notebook (capitalised, answers end with a full stop):
  What is there?                     'A cup, 2 bowls.'
  How many <plural> are there?       '2.'
  How many objects are there?        '3.'
  What is <relation> the <class2>?   'A cup.'
  Where is the <class1>?             'To the left of the bowl and above the plate.'
Deliberate extension (the original data had none): yes/no questions
  Is the <A> <relation> the <B>?     'Yes.' / 'No.'   with as many 'No' as 'Yes' per image.

Fixes of known ground-truth issues:
  * Ambiguity: a question that names a class is only asked when exactly one object of that class was detected
    (including dropped and low-score detections). 'Where is the X?' gets ONE answer that lists all rule-derived
    relations to uniquely named anchors (at most max_where_clauses, canonical order); it never gets two answers.
  * Counts: 'What is there?' and the counting questions are only asked when no detected object was dropped
    (scene.complete), because otherwise the numbers would be lower bounds.
  * 'What is <relation> the X?' is only asked when the scene is complete: a dropped object could satisfy the
    relation too, which would make the single answer ambiguous. 'Where' and yes/no keep being asked in incomplete
    scenes but carry complete=False, so they can be filtered.
  * Every record carries language='en' (synthetic English labels), rule_version and complete.
  * 'No' answers: only the opposite relation of a relation the rules found (left vs right, above vs below,
    behind vs in front) is used. A relation merely not found is not treated as false.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass
from typing import Any

from .relations import INVERSE, PHRASE, RELATIONS, RULES_VERSION, Scene
from .text import display_name, plural, with_article


@dataclass(frozen=True)
class QAConfig:
    max_where_clauses: int = 3
    max_yesno_pairs: int = 2  # up to this many 'Yes' and as many 'No' per image
    require_relations: bool = True  # like the original: images without any caption sentence give no QA
    counts_need_complete: bool = True

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None) -> QAConfig:
        cfg = cfg or {}
        return cls(**{k: cfg[k] for k in cls.__dataclass_fields__ if k in cfg})


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def scene_names(scene: Scene) -> tuple[dict[int, str], dict[int, str]]:
    """(display name of every used object, the subset whose class was seen exactly once among ALL detections,
    dropped ones included). Shared by build_qa and the rule answerer (qa_answer)."""
    name = {o.uid: display_name(o.label) for o in scene.used}
    seen_total = Counter(list(name.values()) + [display_name(lab) for _, lab, _ in scene.dropped])
    return name, {uid: n for uid, n in name.items() if seen_total[n] == 1}


def where_clauses(scene: Scene, uid: int, name: dict[int, str], unique: dict[int, str]) -> list[str]:
    """Relation clauses of 'Where is the <uid>?' ('to the left of the bowl', ...) in canonical order, uncapped."""
    return [
        f"{PHRASE[r.rel]} the {name[r.obj]}"
        for r in scene.relations
        if r.subj == uid and r.obj in unique and r.obj != uid
    ]


def where_answer(clauses: list[str], max_clauses: int) -> str:
    return _cap(" and ".join(clauses[:max_clauses])) + "."


def build_qa(scene: Scene, image_id: str, seed: int, cfg: QAConfig | None = None) -> list[dict]:
    cfg = cfg or QAConfig()
    if not scene.used or (cfg.require_relations and not (scene.relations or scene.solo)):
        return []
    rng = random.Random(seed)
    name, unique = scene_names(scene)
    used_counts = Counter(name.values())
    qa: list[tuple[str, str, str]] = []  # (type, question, answer)

    if scene.complete or not cfg.counts_need_complete:
        items = [with_article(n) if c == 1 else f"{c} {plural(n)}" for n, c in used_counts.items()]
        qa.append(("what_is_there", "What is there?", _cap(", ".join(items)) + "."))
        for n, c in used_counts.items():
            qa.append(("count_class", f"How many {plural(n)} are there?", f"{c}."))
        qa.append(("count_total", "How many objects are there?", f"{scene.n_used}."))

    by_obj: dict[tuple[str, int], list[int]] = {}
    for r in scene.relations:
        by_obj.setdefault((r.rel, r.obj), []).append(r.subj)
    for (rel, obj), subjects in sorted(by_obj.items(), key=lambda kv: (kv[0][1], RELATIONS.index(kv[0][0]))):
        if scene.complete and obj in unique and len(subjects) == 1 and name[subjects[0]] != name[obj]:
            qa.append(
                (
                    "what_relation",
                    f"What is {PHRASE[rel]} the {name[obj]}?",
                    _cap(with_article(name[subjects[0]])) + ".",
                )
            )

    for uid, n in sorted(unique.items()):
        clauses = where_clauses(scene, uid, name, unique)
        if clauses:
            qa.append(("where", f"Where is the {n}?", where_answer(clauses, cfg.max_where_clauses)))

    positives = sorted({(r.subj, r.rel, r.obj) for r in scene.relations if r.subj in unique and r.obj in unique})
    true_set = set(positives)
    negatives = sorted({cand for s, rel, o in positives for cand in ((s, INVERSE[rel], o), (o, rel, s))} - true_set)
    k = min(cfg.max_yesno_pairs, len(positives), len(negatives))
    for label, pool in (("Yes.", positives), ("No.", negatives)):
        for s, rel, o in rng.sample(pool, k):
            qa.append(("yes_no", f"Is the {name[s]} {PHRASE[rel]} the {name[o]}?", label))
    yn = [i for i, q in enumerate(qa) if q[0] == "yes_no"]
    shuffled = [qa[i] for i in yn]
    rng.shuffle(shuffled)
    for i, q in zip(yn, shuffled):
        qa[i] = q

    return [
        {
            "image_id": image_id,
            "type": t,
            "question": q,
            "answer": a,
            "n_detected": scene.n_detected,
            "n_used": scene.n_used,
            "complete": scene.complete,
            "language": "en",
            "rule_version": RULES_VERSION,
        }
        for t, q, a in qa
    ]


def emit_qa(cfg: QAConfig | None = None):
    """Returns the assemble() hook with the config bound."""

    def emit(scene: Scene, image_id: str, seed: int) -> list[dict]:
        return build_qa(scene, image_id, seed, cfg)

    return emit
