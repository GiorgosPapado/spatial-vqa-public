"""Answer a parsed template question from a Scene with the SAME rules that produced the labels (qa.build_qa).

Pure: no torch, numpy or PIL. The answer is what the rules (RULES_VERSION) say, not real-world truth.
When the rules cannot answer honestly the result is an explicit cannot_answer with a reason, never a guess:

  not_detected | ambiguous | dropped:<low_score|big_box|not_top_n> | no_relation_found | incomplete_scene |
  none_found | several_found

A relation that was not found is not treated as false (as in the labels): only the inverse relation gives 'No.'.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from .qa import QAConfig, _cap, counted_drops, scene_names, where_answer, where_clauses
from .qa_parse import ParsedQuestion
from .relations import INVERSE, Relation, RelationParams, Scene, SceneObject, Stack, contained
from .text import display_name, with_article

ANSWERABLE = ("yes_no", "where", "what_relation")


@dataclass(frozen=True)
class RuleAnswer:
    status: str  # 'answered' | 'cannot_answer'
    answer: str | None = None
    reason: str | None = None
    evidence: dict[str, Any] = field(default_factory=dict)
    complete: bool = True
    warnings: tuple[str, ...] = ()


def scene_from_meta(meta: dict[str, Any]) -> Scene:
    """Rebuild a Scene from a stored meta/<id>.json (relations.scene_to_dict) WITHOUT recomputing relations."""
    used = [
        SceneObject(o["uid"], o["label"], tuple(o["box"]), o["mask_area"], o["depth"], o["score"])
        for o in meta["objects"]
    ]
    return Scene(
        meta["width"],
        meta["height"],
        used,
        meta["n_detected"],
        meta["n_eligible"],
        [(d["uid"], d["label"], d["reason"]) for d in meta["dropped"]],
        [Relation(*r) for r in meta["relations"]],
        [Stack(s["label"], s["kind"], tuple(s["uids"])) for s in meta["stacks"]],
    )


def _obj_evidence(o: SceneObject) -> dict[str, Any]:
    return {
        "uid": o.uid,
        "label": display_name(o.label),
        "box": [round(v, 1) for v in o.box],
        "depth": None if o.depth is None else round(o.depth, 3),
    }


def _detections(scene: Scene, name: str) -> list[dict[str, Any]]:
    """Every detection with this display name: used ones with box/depth, dropped ones with the reason."""
    found = [dict(_obj_evidence(o), state="used") for o in scene.used if display_name(o.label) == name]
    found += [
        {"uid": u, "label": name, "state": f"dropped:{why}"}
        for u, lab, why in scene.dropped
        if display_name(lab) == name
    ]
    return sorted(found, key=lambda d: d["uid"])


def _resolve(
    scene: Scene, name: str, cfg: QAConfig, scores: Mapping[int, float] | None
) -> tuple[int | None, RuleAnswer | None]:
    """The uid of the unique, used object called `name`, or (None, why not)."""
    hits = _detections(scene, name)
    if any(h["state"] == "used" for h in hits):  # same uniqueness rule as the labels (qa.unique_ignore)
        counted = {d[0] for d in counted_drops(scene, cfg.unique_ignore, scores)}
        hits = [h for h in hits if h["state"] == "used" or h["uid"] in counted]
    if not hits:
        detected = sorted({display_name(o.label) for o in scene.used} | {display_name(c) for _, c, _ in scene.dropped})
        return None, _refuse(scene, "not_detected", {"name": name, "detected_classes": detected})
    if len(hits) > 1:
        return None, _refuse(scene, "ambiguous", {"name": name, "instances": hits})
    if hits[0]["state"] != "used":
        return None, _refuse(scene, hits[0]["state"], {"name": name, "instances": hits})
    return hits[0]["uid"], None


def _refuse(scene: Scene, reason: str, evidence: dict[str, Any]) -> RuleAnswer:
    return RuleAnswer("cannot_answer", None, reason, evidence, scene.complete, _warnings(scene))


def _answered(scene: Scene, answer: str, evidence: dict[str, Any]) -> RuleAnswer:
    return RuleAnswer("answered", answer, None, evidence, scene.complete, _warnings(scene))


def _warnings(scene: Scene) -> tuple[str, ...]:
    if scene.complete:
        return ()
    return (
        f"scene incomplete: {scene.n_detected - scene.n_used} of {scene.n_detected} detected objects were "
        "dropped; the answer is a rule answer for the kept objects only",
    )


def _answer_yes_no(
    scene: Scene, q: ParsedQuestion, params: RelationParams, cfg: QAConfig, scores: Mapping[int, float] | None
) -> RuleAnswer:
    a, why = _resolve(scene, q.subject or "", cfg, scores)
    if why:
        return why
    b, why = _resolve(scene, q.obj or "", cfg, scores)
    if why:
        return why
    by_uid = {o.uid: o for o in scene.used}
    oa, ob = by_uid[a], by_uid[b]  # type: ignore[index]
    evidence = {"objects": [_obj_evidence(oa), _obj_evidence(ob)]}
    if a == b:
        return _refuse(scene, "ambiguous", dict(evidence, note="the same object is named on both sides"))
    held = sorted(r.rel for r in scene.relations if r.subj == a and r.obj == b)
    dd = None if oa.depth is None or ob.depth is None else round(abs(oa.depth - ob.depth), 3)
    evidence.update(
        relations_found=held, contained=contained(oa, ob, params), depth_difference=dd, depth_close=params.depth_close
    )
    rel = q.rel or ""
    if rel in held:
        return _answered(scene, "Yes.", evidence)
    if INVERSE[rel] in held:
        return _answered(scene, "No.", evidence)
    return _refuse(scene, "no_relation_found", evidence)


def _answer_where(scene: Scene, q: ParsedQuestion, cfg: QAConfig, scores: Mapping[int, float] | None) -> RuleAnswer:
    uid, why = _resolve(scene, q.subject or "", cfg, scores)
    if why:
        return why
    name, unique = scene_names(scene, cfg.unique_ignore, scores)
    obj = next(o for o in scene.used if o.uid == uid)
    clauses = where_clauses(scene, uid, name, unique)  # type: ignore[arg-type]
    evidence: dict[str, Any] = {"objects": [_obj_evidence(obj)], "clauses": clauses}
    if not clauses:
        return _refuse(scene, "no_relation_found", evidence)
    return _answered(scene, where_answer(clauses, cfg.max_where_clauses), evidence)


def _answer_what_relation(
    scene: Scene, q: ParsedQuestion, cfg: QAConfig, scores: Mapping[int, float] | None
) -> RuleAnswer:
    anchor, why = _resolve(scene, q.obj or "", cfg, scores)
    if why:
        return why
    name = {o.uid: display_name(o.label) for o in scene.used}
    obj = next(o for o in scene.used if o.uid == anchor)
    evidence: dict[str, Any] = {"objects": [_obj_evidence(obj)]}
    if not scene.complete:
        return _refuse(scene, "incomplete_scene", evidence)
    subjects = sorted(r.subj for r in scene.relations if r.rel == q.rel and r.obj == anchor)
    by_uid = {o.uid: o for o in scene.used}
    evidence["candidates"] = [_obj_evidence(by_uid[s]) for s in subjects]
    if not subjects:
        return _refuse(scene, "none_found", evidence)
    if len(subjects) > 1:
        return _refuse(scene, "several_found", evidence)
    return _answered(scene, _cap(with_article(name[subjects[0]])) + ".", evidence)


def answer_from_scene(
    scene: Scene,
    q: ParsedQuestion,
    params: RelationParams | None = None,
    cfg: QAConfig | None = None,
    scores: Mapping[int, float] | None = None,
) -> RuleAnswer:
    """Rule answer for a yes_no / where / what_relation template question. Other question types raise ValueError.
    `scores` (dropped uid -> score) is needed only with a qa.unique_ignore score floor."""
    params, cfg = params or RelationParams(), cfg or QAConfig()
    if q.kind != "template" or q.qtype not in ANSWERABLE:
        raise ValueError(f"the rules answer only yes_no, where and what_relation templates, not {q.qtype!r}")
    if q.qtype == "yes_no":
        return _answer_yes_no(scene, q, params, cfg, scores)
    if q.qtype == "where":
        return _answer_where(scene, q, cfg, scores)
    return _answer_what_relation(scene, q, cfg, scores)
