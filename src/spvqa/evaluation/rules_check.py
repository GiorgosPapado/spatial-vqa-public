"""Rules check: how well do the inference-time rules (qa_answer) reproduce the stored labels? Val split only.

Everything here is AGREEMENT WITH RULE LABELS, not accuracy: the labels were produced by the same rules from the same
stored scenes, so parity is an implementation check (1.0 expected) and says nothing about real-world correctness.
Pure Python over the prepare-data outputs (qa.jsonl, meta/<id>.json): no torch, no models, no images."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from ..data.qa import QAConfig
from ..data.qa_answer import answer_from_scene, scene_from_meta
from ..data.qa_parse import ParsedQuestion, parse
from ..data.relabel import drop_scores
from ..data.relations import RULES_VERSION, RelationParams, relations_of
from ..data.text import display_name
from .flip_diag import check_val_only
from .hybrid import choose_route

NOTE = "agreement with rule labels, not accuracy"
COVERAGE_KEYS = ("answered", "no_relation_found", "ambiguous", "dropped", "not_detected")
MAX_MISMATCHES = 20


def _norm(text: str) -> str:
    return text.strip().lower().rstrip(".")


def _load_scene(meta_dir: Path, image_id: str, cache: dict[str, Any]) -> Any:
    if image_id not in cache:
        path = meta_dir / f"{image_id}.json"
        cache[image_id] = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    return cache[image_id]


def _coverage_bucket(reason: str | None, status: str) -> str:
    if status == "answered":
        return "answered"
    if reason and reason.startswith("dropped"):
        return "dropped"
    return reason if reason in COVERAGE_KEYS else "other"


def _manifest_warnings(data_dir: Path, pipeline_sha: str) -> list[str]:
    path = data_dir / "prepare_data.manifest.json"
    if not path.is_file():
        return []
    want = json.loads(path.read_text(encoding="utf-8")).get("config_sha256")
    if want == pipeline_sha:
        return []
    return [
        f"pipeline config differs from the labels manifest {path} (manifest {want}, now {pipeline_sha}); "
        "rule answers may not match how the labels were made"
    ]


def _left_right_questions(scene: Any) -> list[ParsedQuestion]:
    names = sorted({display_name(o.label) for o in scene.used} | {display_name(c) for _, c, _ in scene.dropped})
    return [
        ParsedQuestion("", "", "template", "en", "yes_no", rel, a, b, left_right=True)
        for a in names
        for b in names
        if a != b
        for rel in ("left", "right")
    ]


def rules_check(
    *,
    data_dir: Path,
    out_dir: Path,
    test_manifest: Path,
    split: str = "val",
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Writes <out_dir>/rules_check.json and returns it. Refuses anything that is not the val split."""
    from ..pipeline import pipeline_config_sha256

    cfg = cfg or {}
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    lines = (data_dir / "qa.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line]
    check_val_only(rows, split, test_manifest, "rules-check")
    params = RelationParams.from_config(cfg.get("relations"))
    qa_cfg = QAConfig.from_config(cfg.get("qa"))
    rules_route = (cfg.get("infer") or {}).get("rules_route", "leftright")

    routes: dict[str, Counter] = {}
    cache: dict[str, Any] = {}
    meta_dir = data_dir / "meta"
    n_rules = n_equal = n_missing_meta = 0
    mismatches: list[dict[str, Any]] = []
    for r in rows:
        q = parse(r["question"])
        source, _ = choose_route(q, "auto", rules_route)
        routes.setdefault(r["type"], Counter())[source] += 1
        if source != "rules":
            continue
        n_rules += 1
        meta = _load_scene(meta_dir, str(r["image_id"]), cache)
        if meta is None:
            n_missing_meta += 1
            got: str | None = None
        else:
            ra = answer_from_scene(scene_from_meta(meta), q, params, qa_cfg, drop_scores(meta))
            got = ra.answer
        if got is not None and _norm(got) == _norm(r["answer"]):
            n_equal += 1
        elif len(mismatches) < MAX_MISMATCHES:
            mismatches.append(
                {"image_id": r["image_id"], "question": r["question"], "label": r["answer"], "rules": got}
            )

    cache_ids = sorted({str(r["image_id"]) for r in rows})
    coverage: Counter = Counter()
    n_scenes = n_rounding_scenes = n_rounding_relations = n_relations = n_images_missing_meta = 0
    for image_id in cache_ids:
        meta = _load_scene(meta_dir, image_id, cache)
        if meta is None:
            n_images_missing_meta += 1
            continue
        scene = scene_from_meta(meta)
        n_scenes += 1
        for q in _left_right_questions(scene):
            ra = answer_from_scene(scene, q, params, qa_cfg, drop_scores(meta))
            coverage[_coverage_bucket(ra.reason, ra.status)] += 1
        stored = set(scene.relations)
        again = set(relations_of(scene.used, params))
        n_relations += len(stored)
        if stored != again:
            n_rounding_scenes += 1
            n_rounding_relations += len(stored ^ again)

    total = sum(coverage.values())
    pipeline_sha = pipeline_config_sha256(cfg)
    warnings = _manifest_warnings(data_dir, pipeline_sha)
    report: dict[str, Any] = {
        "note": NOTE,
        "split": split,
        "data": str(data_dir),
        "rules_version": RULES_VERSION,
        "labels_rule_versions": sorted({str(r.get("rule_version")) for r in rows}),
        "pipeline_config_sha256": pipeline_sha,
        "warnings": warnings,
        "rules_route": rules_route,
        "n_rows": len(rows),
        "n_images": len(cache_ids),
        "route_counts_by_type": {t: dict(c) for t, c in sorted(routes.items())},
        "parity": {
            "n_rule_routed": n_rules,
            "n_equal_to_label": n_equal,
            "n_missing_meta": n_missing_meta,
            "vacuous": n_rules == 0,
            "parity": (n_equal / n_rules) if n_rules else None,
            "mismatches": mismatches,
        },
        "rounding_sensitivity": {
            "n_images_scanned": n_scenes,
            "n_images_missing_meta": n_images_missing_meta,
            "n_scenes": n_scenes,
            "n_scenes_with_changed_relations": n_rounding_scenes,
            "n_stored_relations": n_relations,
            "n_relations_changed": n_rounding_relations,
            "meaning": "stored relations vs relations recomputed from the rounded stored boxes/depths",
        },
        "coverage_left_right_yes_no": {
            "n_questions": total,
            "counts": {k: coverage.get(k, 0) for k in (*COVERAGE_KEYS, "other")},
            "shares": {k: (coverage.get(k, 0) / total if total else None) for k in (*COVERAGE_KEYS, "other")},
            "meaning": "every left/right yes_no question over ordered pairs of different detected classes per scene",
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rules_check.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report
