"""R0 recovery diagnosis: raw-record reader, floors, annotation split, priors, and the command end to end on a
synthetic data root (pure Python, no torch, no network). Run: pytest tests/test_recovery.py"""

import json
from pathlib import Path

import pytest
import yaml

from spvqa.cli import main
from spvqa.config import ROOT, get_settings
from spvqa.data.assemble import derive_seed, write_scene
from spvqa.data.qa import build_qa
from spvqa.data.raw_cache import RawCache, RawCacheError, compare_with_meta
from spvqa.data.relations import RelationParams, SceneObject, build_scene, scene_to_dict
from spvqa.data.subset import SubsetConfig
from spvqa.evaluation.prior import PairPrior
from spvqa.evaluation.recovery import (
    addon_dry_run,
    extrapolate_yield,
    handover_figures,
    ignored_uids,
    instance_count_split,
    relaxed_scene,
    unique_class_counts,
)

P = RelationParams()
RAW_NAME = "torchvision_maskrcnn_v2_hf_zoedepth_nyu_kitti"


def _obj(uid, label, box, score=0.9):
    return SceneObject(uid, label, box, (box[2] - box[0]) * (box[3] - box[1]), 3.0, score)


# A cup right of a bowl, plus a second, low-score cup: the cup is ambiguous under the current rule.
OBJS = [
    _obj(0, "cup", (200, 0, 300, 100)),
    _obj(1, "bowl", (0, 0, 100, 100)),
    _obj(2, "cup", (400, 300, 450, 350), 0.47),
]


def _raw(image_id, objs=OBJS, sha="abc", version=1):
    return {
        "raw_version": version,
        "image_id": image_id,
        "config_sha256": sha,
        "width": 640,
        "height": 480,
        "objects": [
            {"uid": o.uid, "label": o.label, "box": list(o.box), "area": o.area, "depth": o.depth, "score": o.score}
            for o in objs
        ],
    }


def _put(directory, image_id, rec):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{image_id}.json").write_text(json.dumps(rec), encoding="utf-8")


# --- 1. raw records ---
@pytest.mark.parametrize("bad", [{"version": 2}, {"sha": "other"}])
def test_raw_cache_refuses_another_version_or_config(tmp_path, bad):
    _put(tmp_path, "a", _raw("a"))
    _put(tmp_path, "b", _raw("b", **bad))
    cache = RawCache(tmp_path)
    cache.read("a")
    with pytest.raises(RawCacheError):
        cache.read("b")


def test_compare_with_meta_names_the_field_that_differs():
    meta = json.loads(json.dumps(scene_to_dict(build_scene(OBJS, 640, 480, P))))
    assert compare_with_meta(_raw("a"), meta, P) == []
    meta["objects"][0]["score"] = 0.5
    assert compare_with_meta(_raw("a"), meta, P) == ["object.score"]


# --- 2. uniqueness floors ---
@pytest.mark.parametrize(
    "variant,ignored", [("0.35", set()), ("0.45", set()), ("0.5", {2}), ("0.6", {2}), ("duplicate_only", set())]
)
def test_floor_ignores_only_low_score_drops_below_it(variant, ignored):
    scene = build_scene(OBJS, 640, 480, P)
    assert ignored_uids(scene, {o.uid: o for o in OBJS}, variant, P) == ignored


def test_relaxed_scene_admits_questions_but_not_counts():
    scene = build_scene(OBJS, 640, 480, P)
    assert build_qa(scene, "a", 1) == []
    types = {r["type"] for r in build_qa(relaxed_scene(scene, {2}), "a", 1)}
    assert types == {"where", "yes_no"}  # the scene stays incomplete: no counts, no what_relation


def test_duplicate_box_on_the_anchor_is_ignored_by_the_overlap_variant():
    objs = OBJS[:2] + [_obj(2, "cup", (210, 10, 290, 90), 0.4)]
    scene = build_scene(objs, 640, 480, P)
    assert ignored_uids(scene, {o.uid: o for o in objs}, "duplicate_only", P) == {2}


# --- 3. annotations and yield ---
def _coco(split, counts):
    images, anns = [], []
    for i, n in enumerate(counts, 1):
        images.append({"id": i, "file_name": f"COCO_{split}2014_{i:012d}.jpg", "width": 640, "height": 480})
        anns += [
            {
                "id": i * 100 + k,
                "image_id": i,
                "category_id": 1,
                "bbox": [k * 50, 10 * i, 40, 100],
                "area": 4000,
                "iscrowd": 0,
            }
            for k in range(n)
        ]
    return {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "person"}]}


def test_instance_count_rejects_are_split_into_below_and_above():
    out, cands, _ = instance_count_split(_coco("train", [1, 2, 6, 7, 10, 12, 13]), SubsetConfig())
    assert (out["below_min"], out["above_max"], out["above_hist"]) == (1, 3, {"7": 1, "10": 1, "12": 1})
    assert out["eligible"] == 2 and out["other_rejects"] == {"too_crowded": 1}


def test_dry_run_adds_unselected_images_up_to_ten_instances():
    _, cands, names = instance_count_split(_coco("train", [2, 6, 7, 12, 3]), SubsetConfig())
    selected = [{"file_name": "COCO_train2014_000000000001.jpg", "categories": ["person"]}]
    out = addon_dry_run(cands, names, selected, {"COCO_train2014_000000000005.jpg"})
    assert (out["added"], out["added_by_n"], out["excluded_near_duplicate"]) == (2, {"6": 1, "7": 1}, 1)
    assert out["person_share_union"] == 1.0


def test_yield_estimate_is_stratified_and_a_range_above_six_instances():
    strata = {f"{n}|{k}": {"yield": y * (k + 1)} for k in (0, 1) for n, y in ((4, 0.4), (5, 0.3), (6, 0.2))}
    # k=0: 100 at 0.2 measured, 100 at n=7 between 0.1 and 0.2; k=1: 10 at 0.6 measured
    assert extrapolate_yield(strata, {"6|0": 100, "7|0": 100, "5|1": 10}) == {"low": 36, "high": 46, "from_2_to_6": 26}
    with pytest.raises(ValueError, match="stratum"):
        extrapolate_yield(strata, {"3|2": 1})


def test_unique_class_counts_are_capped_at_two():
    coco = _coco("train", [1, 2])
    coco["annotations"] += [{"image_id": 2, "category_id": c} for c in (3, 4, 5)]
    assert list(unique_class_counts(coco).values()) == [1, 2]


def test_handover_figures_on_a_small_index():
    row = dict(n_detected="10", n_used="4", n_relations="2", complete="0", n_samples="0")
    out = handover_figures([row, {**row, "n_detected": "4", "complete": "1", "n_samples": "3"}])
    assert (out["empty"], out["empty_with_relations"], out["empty_complete"]) == (1, 1, 0)
    assert out["median_dropped_incomplete_empty"] == 6


# --- 4. class-pair prior ---
def test_pair_prior_answers_from_train_relation_counts():
    prior = PairPrior()
    prior.add_scene(scene_to_dict(build_scene(OBJS[:2], 640, 480, P)))
    assert (prior.yes_no("cup", "right", "bowl"), prior.yes_no("cup", "left", "bowl")) == ("Yes.", "No.")
    assert prior.best_subject("right", "bowl", ["bowl", "cup", "fork"]) == "cup"
    assert prior.top_relation("cup", "bowl") == "right"
    assert not prior.seen("fork", "above", "cup")


# --- 5. the command ---
def _write_split(root, split, stems, objs):
    out = root / "work" / f"qa_{split}"
    rows, index = [], ["image_id,n_detected,n_eligible,n_used,n_relations,n_stacks,solo,complete,n_samples"]
    for sid in stems:
        scene = build_scene(objs, 640, 480, P)
        qa = [{**r, "split": split} for r in build_qa(scene, sid, derive_seed(42, sid))]
        write_scene(out / "meta", sid, scene, {}, "h", qa)
        index.append(
            f"{sid},{scene.n_detected},{scene.n_eligible},{scene.n_used},{len(scene.relations)},0,0,"
            f"{int(scene.complete)},{len(qa)}"
        )
        _put(root / "work" / "raw" / RAW_NAME, sid, _raw(sid, objs))
        rows += qa
    (out / "meta_index.csv").write_text("\n".join(index) + "\n", encoding="utf-8")
    (out / "qa.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return rows


@pytest.fixture
def env(tmp_path, monkeypatch, request):
    root = tmp_path / "data"
    monkeypatch.setenv("SPATIAL_DATA_ROOT", str(root))
    get_settings.cache_clear()  # settings are cached per process
    request.addfinalizer(get_settings.cache_clear)
    (root / "annotations").mkdir(parents=True)
    for split in ("train", "val"):
        (root / "annotations" / f"instances_{split}2014.json").write_text(json.dumps(_coco(split, [2, 4, 5, 6, 7])))
    stems = [f"COCO_train2014_{i:012d}" for i in range(1, 4)]
    _write_split(root, "train", stems, OBJS[:2])
    val = _write_split(root, "val", ["COCO_val2014_000000000001"], OBJS[:2])
    images = [{"file_name": f"{s}.jpg", "n_instances": n, "categories": ["cup"]} for s, n in zip(stems, (4, 5, 6))]
    (root / "work" / "subset_train.json").write_text(json.dumps({"images": images}))
    preds = tmp_path / "preds.jsonl"
    preds.write_text("".join(json.dumps({**r, "gold": r["answer"], "pred": r["answer"]}) + "\n" for r in val))
    manifest = tmp_path / "test.json"
    manifest.write_text(json.dumps({"images": [{"image_id": 9, "file_name": "COCO_val2014_000000000009.jpg"}]}))
    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    cfg["raw_cache"]["config_sha256"] = "abc"  # the synthetic records' hash
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return {"root": root, "tmp": tmp_path, "manifest": manifest, "preds": preds, "config": config}


def _run(env):
    return main(
        [
            "--config",
            str(env["config"]),
            "diagnose-recovery",
            "--test-manifest",
            str(env["manifest"]),
            "--predictions",
            str(env["preds"]),
            "--out",
            str(env["tmp"] / "out"),
        ]
    )


def _snapshot(root: Path):
    return {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_command_writes_only_the_report(env):
    before = _snapshot(env["root"])
    assert _run(env) == 0
    assert _snapshot(env["root"]) == before
    text = next((env["tmp"] / "out").glob("recovery-diagnosis-*.md")).read_text(encoding="utf-8")
    assert "MEASURED" in text and "ESTIMATE" in text and "0 differ" in text
    assert "left/right clauses in" in text.split("## 1.")[0], "the headline is generated, figure included"
    assert "No test answers or labels were read" in text and "images in the test manifests included" in text
    assert "Code commit" in text and "$SPATIAL_DATA_ROOT/work/qa_val/qa.jsonl" in text
    assert str(env["root"]) not in text and env["root"].as_posix() not in text, "no host paths in the report"


def test_a_non_empty_exclusion_list_is_matched_by_file_name(env, monkeypatch):
    seen = []
    monkeypatch.setattr(
        "spvqa.evaluation.recovery_report.addon_dry_run",
        lambda cands, names, selected, excluded: seen.append(excluded) or addon_dry_run(cands, names, selected, set()),
    )
    listed = env["root"] / "manifests" / "exclude_near_duplicates.json"
    listed.parent.mkdir()
    listed.write_text(json.dumps({"exclude": [{"split": "train", "file_name": "a.jpg"}]}))
    assert _run(env) == 0
    assert seen == [{"a.jpg"}]


def test_command_stops_when_the_cache_is_not_the_pinned_one(env):
    sid = "COCO_train2014_000000000002"
    _put(env["root"] / "work" / "raw" / RAW_NAME, sid, _raw(sid, OBJS[:2], sha="other"))
    with pytest.raises(RawCacheError, match="config_sha256"):
        _run(env)
    assert not (env["tmp"] / "out").exists()


def test_command_exits_2_and_drops_raw_numbers_on_a_mismatch(env):
    sid = "COCO_train2014_000000000002"
    _put(env["root"] / "work" / "raw" / RAW_NAME, sid, _raw(sid, [OBJS[0]]))
    assert _run(env) == 2
    text = next((env["tmp"] / "out").glob("recovery-diagnosis-*.md")).read_text(encoding="utf-8")
    assert "not used for any number" in text and "IoM" not in text.split("## 6.")[1].split("### train")[1]


def test_a_mismatch_found_only_by_the_full_pass_also_drops_raw_numbers(env, monkeypatch):
    clean = {"n": 1, "seed": 42, "mismatched_images": 0, "fields": {}, "examples": []}
    monkeypatch.setattr("spvqa.evaluation.recovery_report.sample_compare", lambda *a, **k: clean)
    sid = "COCO_train2014_000000000002"
    rec = _raw(sid, [OBJS[0]])
    _put(env["root"] / "work" / "raw" / RAW_NAME, sid, rec)
    # config_sha256 is taken from the first record the scan reads, which is untouched
    assert _run(env) == 2
    text = next((env["tmp"] / "out").glob("recovery-diagnosis-*.md")).read_text(encoding="utf-8")
    assert "full train and val pass (0 if it was not run): 1." in text and "score band" not in text


def test_command_refuses_a_test_image_in_meta(env):
    env["manifest"].write_text(json.dumps({"images": [{"image_id": 1, "file_name": "COCO_val2014_000000000001.jpg"}]}))
    with pytest.raises(PermissionError):
        _run(env)
