"""R0 recovery diagnosis (docs/plans/reach-070-macro-em.md, 2026-12-21 update; command `diagnose-recovery`).

Read-only on the data root: annotations, the existing selection, meta of qa_train / qa_val, the shared raw records
and the val predictions. Nothing is fetched and no selection file is written. The test split is never read: only
the ids in the test manifest, to refuse them. Pure Python, no torch, nothing runs at import time."""

from __future__ import annotations

import csv
import json
import logging
import random
import statistics
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

from ..data.assemble import derive_seed
from ..data.qa import QAConfig, build_qa
from ..data.qa_answer import scene_from_meta
from ..data.raw_cache import RawCache, compare_with_meta, raw_objects
from ..data.relations import RelationParams, Scene, box_area
from ..data.subset import SubsetConfig, candidates_from_coco
from ..data.text import display_name

log = logging.getLogger(__name__)
MAX_INSTANCES_NEW = 10
SAMPLE_SIZE = 200
MIN_SCORE_BANDS = ((0.35, 0.45), (0.45, 0.6), (0.6, 1.01))
# Uniqueness floor f: a low_score detection still counts against uniqueness only if its score is >= f.
# 0.35 is the detector threshold, i.e. the current rule. DUPLICATE ignores only low_score boxes lying on the anchor.
CURRENT, FLOORS, DUPLICATE = "0.35", ("0.6", "0.5", "0.45", "0.35"), "duplicate_only"


# --- annotations: instance_count split and the add-on dry run ---
def instance_count_split(coco: dict[str, Any], sc: SubsetConfig) -> tuple[dict[str, Any], list, dict[int, str]]:
    """Split the instance_count rejects into < min and > max (histogram). Uses the selection's own filters with
    max_instances opened to max_total_instances (no image can have more qualifying instances than that)."""
    cands, stats = candidates_from_coco(coco, replace(sc, max_instances=sc.max_total_instances))
    above = Counter(c.n_qual for c in cands if c.n_qual > sc.max_instances)
    low = stats["rejects"].get("instance_count", 0)
    eligible = sum(1 for c in cands if c.n_qual <= sc.max_instances)
    out = {
        "n_images": stats["n_images"],
        "eligible": eligible,
        "instance_count_rejects": low + sum(above.values()),
        "below_min": low,
        "above_max": sum(above.values()),
        "above_hist": {str(k): above[k] for k in sorted(above)},
        "other_rejects": {k: v for k, v in stats["rejects"].items() if k != "instance_count"},
    }
    return out, cands, stats["cat_name"]


def addon_dry_run(cands: list, cat_name: dict[int, str], selected: list[dict], excluded: set[str]) -> dict[str, Any]:
    """Add-on selection at MAX_INSTANCES_NEW with D8/D16/D19: the multiset cap and the layout dedup are off for new
    images and no class cap binds (n_train unbounded), so every eligible image not already selected or excluded
    is added. Counts only: nothing is written or fetched."""
    have = {i["file_name"] for i in selected}
    eligible = [c for c in cands if c.n_qual <= MAX_INSTANCES_NEW]
    new = [c for c in eligible if c.file_name not in have]
    added = [c for c in new if c.file_name not in excluded and Path(c.file_name).stem not in excluded]
    person = {i for i, n in cat_name.items() if n == "person"}
    cls: Counter = Counter()
    for c in added:
        cls.update(cat_name[x] for x in set(c.cats))
    have_person = sum("person" in i.get("categories", []) for i in selected)
    add_person = sum(bool(person & set(c.cats)) for c in added)
    total = len(selected) + len(added)
    return {
        "eligible": len(eligible),
        "already_selected": len(eligible) - len(new),
        "excluded_near_duplicate": len(new) - len(added),
        "added": len(added),
        "added_by_n": {str(k): v for k, v in sorted(Counter(c.n_qual for c in added).items())},
        "person_share_existing": have_person / len(selected) if selected else None,
        "person_share_added": add_person / len(added) if added else None,
        "person_share_union": (have_person + add_person) / total if total else None,
        "top_classes_added": {k: v / len(added) for k, v in cls.most_common(5)},
        "added_file_names": [c.file_name for c in added],
    }


# --- meta: index, yield per instance count, handover figures ---
def read_index(data_dir: Path, test_keys: set[str]) -> list[dict[str, str]]:
    with open(Path(data_dir) / "meta_index.csv", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    hit = [r["image_id"] for r in rows if r["image_id"] in test_keys]
    if hit:
        raise PermissionError(f"diagnose-recovery refuses meta images listed in the test manifest, e.g. {hit[:3]}")
    return rows


def unique_class_counts(coco: dict[str, Any]) -> dict[str, int]:
    """file_name -> number of categories with exactly one annotation in the image (any size), capped at 2."""
    per_image: dict[int, Counter] = defaultdict(Counter)
    for a in coco["annotations"]:
        per_image[a["image_id"]][a["category_id"]] += 1
    return {im["file_name"]: min(2, sum(c == 1 for c in per_image[im["id"]].values())) for im in coco["images"]}


def yield_by_instances(selected: list[dict], index: list[dict], unique: dict[str, int]) -> dict[str, Any]:
    """Yield of the labelled selection per qualifying-instance count, and per (count, unique classes) stratum."""
    samples = {r["image_id"]: int(r["n_samples"]) for r in index}
    cells: dict[int, list[int]] = defaultdict(lambda: [0, 0, 0])
    strata: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    missing = 0
    for im in selected:
        sid = Path(im["file_name"]).stem
        if sid not in samples:
            missing += 1
            continue
        s = strata[f"{im['n_instances']}|{unique[im['file_name']]}"]
        s[0] += 1
        s[1] += samples[sid] > 0
        c = cells[im["n_instances"]]
        c[0] += 1
        c[1] += samples[sid] > 0
        c[2] += samples[sid]
    return {
        "selected_without_meta": missing,
        "per_n": {
            str(n): {"images": c[0], "with_pairs": c[1], "pairs": c[2], "yield": c[1] / c[0]}
            for n, c in sorted(cells.items())
        },
        "per_stratum": {
            k: {"images": s[0], "with_pairs": s[1], "yield": s[1] / s[0]} for k, s in sorted(strata.items())
        },
    }


def extrapolate_yield(per_stratum: dict[str, Any], added: dict[str, int]) -> dict[str, Any]:
    """ESTIMATE of labelled images among the added ones, stratified by (qualifying instances n, classes appearing
    exactly once, capped at 2), both keyed "n|k". n <= 6 uses the measured yield of the stratum. For 7..10, per k:
    high = the n = 6 yield held flat; low = the mean drop per step from n = 4 to 6 continued, floored at 0."""
    y = {k: v["yield"] for k, v in per_stratum.items()}
    seen = lo = hi = 0.0
    for key, count in added.items():
        n, k = (int(x) for x in key.split("|"))
        if n <= 6:
            if key not in y:
                raise ValueError(f"no labelled image in stratum n={n}, unique classes={k}: cannot estimate its yield")
            seen += count * y[key]
            continue
        step = max(0.0, (y[f"4|{k}"] - y[f"6|{k}"]) / 2)
        hi += count * y[f"6|{k}"]
        lo += count * max(0.0, y[f"6|{k}"] - step * (n - 6))
    return {"low": round(seen + lo), "high": round(seen + hi), "from_2_to_6": round(seen)}


def handover_figures(index: list[dict]) -> dict[str, Any]:
    empty = [r for r in index if int(r["n_samples"]) == 0]
    with_rel = [r for r in empty if int(r["n_relations"]) > 0]

    def median_extra(rows: list[dict]) -> float | None:
        extra = [int(r["n_detected"]) - int(r["n_used"]) for r in rows if r["complete"] != "1"]
        return statistics.median(extra) if extra else None

    return {
        "n_images": len(index),
        "with_pairs": len(index) - len(empty),
        "pairs": sum(int(r["n_samples"]) for r in index),
        "complete": sum(r["complete"] == "1" for r in index),
        "empty": len(empty),
        "empty_with_relations": len(with_rel),
        "empty_complete": sum(r["complete"] == "1" for r in empty),
        "empty_with_relations_complete": sum(r["complete"] == "1" for r in with_rel),
        "median_dropped_incomplete_all": median_extra(index),
        "median_dropped_incomplete_empty": median_extra(empty),
        "median_dropped_incomplete_empty_with_relations": median_extra(with_rel),
    }


# --- uniqueness floors ---
def _iom(a: tuple, b: tuple) -> float:
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    smaller = min(box_area(a), box_area(b))
    return iw * ih / smaller if iw > 0 and ih > 0 and smaller > 0 else 0.0


def relaxed_scene(scene: Scene, ignore: set[int]) -> Scene:
    """The scene with these dropped uids no longer counted against class uniqueness. n_detected is unchanged, so
    the completeness rule (what_is_there, counts, what_relation) stays exactly as it is."""
    return replace(scene, dropped=[d for d in scene.dropped if d[0] not in ignore])


def ignored_uids(scene: Scene, raw: dict[int, Any], variant: str, params: RelationParams) -> set[int]:
    """uids of low_score drops the variant ignores. `raw` maps uid -> SceneObject (scores and boxes)."""
    low = [(uid, lab) for uid, lab, why in scene.dropped if why == "low_score"]
    if variant == DUPLICATE:
        return {
            uid
            for uid, lab in low
            if any(o.label == lab and _iom(o.box, raw[uid].box) >= params.contain_iom for o in scene.used)
        }
    return {uid for uid, _ in low if raw[uid].score < float(variant)}


class Admission:
    """Accumulates, per uniqueness variant, images with pairs and pairs by type over one split."""

    def __init__(self, variants: tuple[str, ...]):
        self.images: Counter = Counter()
        self.newly: Counter = Counter()
        self.pairs: dict[str, Counter] = {v: Counter() for v in variants}

    def add(self, variant: str, qa: list[dict], had_pairs: bool) -> None:
        self.images[variant] += bool(qa)
        self.newly[variant] += bool(qa) and not had_pairs
        self.pairs[variant].update(r["type"] for r in qa)

    def result(self) -> dict[str, Any]:
        return {
            v: {
                "images_with_pairs": self.images[v],
                "newly_admitted_images": self.newly[v],
                "pairs": sum(c.values()),
                "by_type": dict(sorted(c.items())),
            }
            for v, c in self.pairs.items()
        }


class SameClass:
    """Other detections of a used object's class: by score band and by overlap with the anchor box."""

    def __init__(self, params: RelationParams):
        self.params = params
        self.images: dict[str, set[str]] = defaultdict(set)
        self.detections: Counter = Counter()
        self.anchor_classes: Counter = Counter()

    def add(self, image_id: str, scene: Scene, raw: dict[int, Any]) -> None:
        for name in sorted({display_name(o.label) for o in scene.used}):
            same = [o for o in raw.values() if display_name(o.label) == name]
            anchors = [o for o in scene.used if display_name(o.label) == name]
            confident = [o for o in same if o.score >= self.params.min_score]
            self.anchor_classes["all"] += 1
            if len(confident) > 1:
                self.anchor_classes["ambiguous_at_0.6"] += 1
                continue
            others = [o for o in same if o.uid != anchors[0].uid]
            self.anchor_classes["only_low_score_others" if others else "unique"] += 1
            for o in others:
                band = next(
                    f"[{lo}, {min(hi, 1.0)}{']' if hi > 1 else ')'}" for lo, hi in MIN_SCORE_BANDS if lo <= o.score < hi
                )
                iom = _iom(anchors[0].box, o.box)
                overlap = ">= 0.8" if iom >= self.params.contain_iom else "0.5-0.8" if iom >= 0.5 else "< 0.5"
                self.detections[f"{band}|{overlap}"] += 1
                self.images[band].add(image_id)

    def result(self) -> dict[str, Any]:
        return {
            "anchor_classes": dict(self.anchor_classes),
            "detections_band_overlap": dict(sorted(self.detections.items())),
            "images_by_band": {k: len(v) for k, v in sorted(self.images.items())},
        }


def _meta(data_dir: Path, image_id: str) -> dict[str, Any]:
    return json.loads((Path(data_dir) / "meta" / f"{image_id}.json").read_text(encoding="utf-8"))


def sample_compare(
    data_dir: Path, index: list[dict], cache: RawCache, params: RelationParams, seed: int, n: int = SAMPLE_SIZE
) -> dict[str, Any]:
    ids = sorted(r["image_id"] for r in index)
    picked = random.Random(seed).sample(ids, min(n, len(ids)))
    fields: Counter = Counter()
    bad: list[str] = []
    for sid in sorted(picked):
        diff = compare_with_meta(cache.read(sid), _meta(data_dir, sid), params)
        fields.update(diff)
        if diff:
            bad.append(sid)
    return {"n": len(picked), "seed": seed, "mismatched_images": len(bad), "fields": dict(fields), "examples": bad[:5]}


def scan_split(
    data_dir: Path, index: list[dict], cache: RawCache | None, params: RelationParams, qa_cfg: QAConfig, seed: int
) -> dict[str, Any]:
    """One pass over the labelled images of a split. Without a usable raw cache only the meta-only floor 0.6 (all
    low_score drops ignored) and the current rule are computed."""
    variants = (*FLOORS, DUPLICATE) if cache else ("0.6", CURRENT)
    adm, same = Admission(variants), SameClass(params)
    count_mismatch, full_mismatch = 0, 0
    for n, row in enumerate(index, 1):
        sid = row["image_id"]
        meta = _meta(data_dir, sid)
        scene = scene_from_meta(meta)
        had = int(row["n_samples"]) > 0
        raw: dict[int, Any] = {}
        if cache:
            rec = cache.read(sid)
            full_mismatch += bool(compare_with_meta(rec, meta, params))
            raw = {o.uid: o for o in raw_objects(rec)}
            same.add(sid, scene, raw)
        for v in variants:
            if v == CURRENT:
                ignore: set[int] = set()
            elif cache:
                ignore = ignored_uids(scene, raw, v, params)
            else:
                ignore = {uid for uid, _, why in scene.dropped if why == "low_score"}
            qa = build_qa(relaxed_scene(scene, ignore), sid, derive_seed(seed, sid), qa_cfg)
            adm.add(v, qa, had)
            if v == CURRENT:
                count_mismatch += len(qa) != int(row["n_samples"])
        if n % 5000 == 0:
            log.info("%s: %d/%d images", data_dir, n, len(index))
    out: dict[str, Any] = {"variants": adm.result(), "current_rule_count_mismatches": count_mismatch}
    if cache:
        out["raw_vs_meta_mismatched_images"] = full_mismatch
        out["same_class"] = same.result()
    return out
