"""qa.unique_ignore, the relabel builder and the R1 helpers on synthetic scenes (no torch, no models)."""

import json

import pytest
from qa_scenes import COCO_LABELS, P, obj, random_scene

from spvqa.data.assemble import derive_seed, write_scene
from spvqa.data.qa import QAConfig, build_qa, check_same_label_version, emit_qa, scene_names
from spvqa.data.qa_answer import answer_from_scene, scene_from_meta
from spvqa.data.qa_parse import parse
from spvqa.data.raw_cache import RawCache
from spvqa.data.relabel import MetaSource, RawSource, drop_scores, relabel
from spvqa.data.relations import build_scene, scene_to_dict
from spvqa.evaluation.run import build_answerer
from spvqa.evaluation.uniqueness import compare_folders, evaluate_variants, named_classes, newly_admitted
from spvqa.pipeline import pipeline_config, pipeline_config_sha256
from spvqa.training.run import full_config_sha256

SHA = "a" * 64
CFG = {"seed": 42, "qa": {"unique_ignore": "none"}}


def _objects(second_cup_score=0.4):
    return [
        obj(0, "cup", (200, 0, 300, 100)),
        obj(1, "bowl", (0, 0, 100, 100)),
        obj(2, "cup", (0, 0, 10, 10), score=second_cup_score),
    ]


def _with(value):
    return {**CFG, "qa": {"unique_ignore": value}}


def _manifest(folder, cfg):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "prepare_data.manifest.json").write_text(json.dumps({"config": pipeline_config(cfg)}), encoding="utf-8")


def _raw_dir(tmp_path, scenes: dict):
    directory = tmp_path / "raw"
    directory.mkdir()
    for sid, objs in scenes.items():
        rec = {
            "raw_version": 1, "image_id": sid, "config_sha256": SHA, "width": 640, "height": 480,
            "depth_stats": {"min": 1.0, "finite": True},
            "objects": [
                {"uid": o.uid, "label": o.label, "box": list(o.box), "area": o.area, "depth": o.depth,
                 "score": o.score}
                for o in objs
            ],
        }  # fmt: skip
        (directory / f"{sid}.json").write_text(json.dumps(rec), encoding="utf-8")
    return directory


@pytest.mark.parametrize(
    ("value", "score", "unique"),
    [
        ("none", 0.4, False),
        ("low_score", 0.55, True),
        ("low_score_below_0.5", 0.55, False),
        ("low_score_below_0.5", 0.45, True),
        ("low_score_below_0.45", 0.45, False),
    ],
)
def test_uniqueness_floor(value, score, unique):
    sc = build_scene(_objects(score), 640, 480, P)
    assert (0 in scene_names(sc, value, {2: score})[1]) is unique


def test_floor_without_scores_and_unknown_values_are_refused():
    sc = build_scene(_objects(), 640, 480, P)
    with pytest.raises(ValueError, match="scores"):
        scene_names(sc, "low_score_below_0.5")
    with pytest.raises(ValueError, match="unique_ignore"):
        QAConfig(unique_ignore="not_top_n")


def test_version_is_recorded_only_when_the_rule_is_relaxed():
    sc = build_scene(_objects(), 640, 480, P)
    assert all("qa_format_version" not in r for r in build_qa(sc, "x", 1))
    records = build_qa(sc, "x", 1, QAConfig(unique_ignore="low_score"))
    assert records and all((r["qa_format_version"], r["unique_ignore"]) == ("2", "low_score") for r in records)


def test_config_hash_is_unchanged_under_none_and_differs_per_variant():
    old = {"seed": 42, "qa": {}}
    assert pipeline_config(CFG) == pipeline_config(old)
    hashes = {pipeline_config_sha256(_with(v)) for v in ("none", "low_score", "low_score_below_0.5")}
    assert len(hashes) == 3 and pipeline_config(_with("low_score"))["qa"]["format_version"] == "2"


@pytest.mark.parametrize("value", ["none", "low_score", "low_score_below_0.5"])
def test_parity_with_build_qa_on_random_scenes(value):
    cfg = QAConfig(unique_ignore=value)
    checked = 0
    for i in range(250):
        sc = random_scene(i, COCO_LABELS)
        scores = {uid: 0.4 for uid, _, why in sc.dropped if why == "low_score"}
        for rec in build_qa(sc, "img", i, cfg, scores):
            if rec["type"] not in ("yes_no", "where", "what_relation"):
                continue
            got = answer_from_scene(sc, parse(rec["question"]), P, cfg, scores)
            assert (got.status, got.answer) == ("answered", rec["answer"]), rec["question"]
            checked += 1
    assert checked >= 100


def test_relabel_from_raw_equals_relabel_from_meta_and_prepare_data_qa(tmp_path):
    scenes = {"a": _objects(), "b": _objects(0.9), "c": [obj(0, "cup", (0, 0, 50, 50))]}
    meta_dir = tmp_path / "old" / "meta"
    for sid, objs in scenes.items():
        sc = build_scene(objs, 640, 480, P)
        stats = {"min": 1.0, "finite": True}
        write_scene(meta_dir, sid, sc, stats, "h", build_qa(sc, sid, derive_seed(42, sid)))
    _manifest(tmp_path / "old", CFG)
    stats = relabel(MetaSource(tmp_path / "old", CFG), scenes, tmp_path / "m", cfg=CFG, split="val")
    assert len(stats["source_manifest_sha256"]) == 64 and len(stats["outputs_sha256"]) == 64
    source = RawSource(RawCache(_raw_dir(tmp_path, scenes), SHA), P)
    stats = relabel(source, scenes, tmp_path / "r", cfg=CFG, split="val")
    result = compare_folders(tmp_path / "m", tmp_path / "r")
    assert result["qa_jsonl_identical"] and result["meta_index_identical"] and result["meta_files_differing"] == 0
    assert stats["qa_format_version"] == "1" and stats["raw_cache_config_sha256"] == SHA
    lines = (tmp_path / "r" / "qa.jsonl").read_text(encoding="utf-8").splitlines()
    want = [
        {**r, "split": "val"}
        for sid, objs in scenes.items()
        for r in build_qa(build_scene(objs, 640, 480, P), sid, derive_seed(42, sid))
    ]
    assert [json.loads(x) for x in lines] == want


def test_relaxed_folder_admits_questions_and_stores_scores(tmp_path):
    source = RawSource(RawCache(_raw_dir(tmp_path, {"a": _objects()}), SHA), P)
    relabel(source, ["a"], tmp_path / "out", cfg=_with("low_score_below_0.5"), split="val")
    meta = json.loads((tmp_path / "out" / "meta" / "a.json").read_text(encoding="utf-8"))
    assert drop_scores(meta) == {2: 0.4}
    assert scene_to_dict(scene_from_meta(meta))["dropped"] == meta["dropped"]
    admitted = newly_admitted(tmp_path / "out")
    assert admitted and all(r["admitted"] == ["cup"] and r["type"] in ("where", "yes_no") for r in admitted)


def test_relabel_never_writes_into_a_non_empty_folder(tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "qa.jsonl").write_text("keep", encoding="utf-8")
    _manifest(tmp_path, CFG)
    with pytest.raises(FileExistsError):
        relabel(MetaSource(tmp_path, CFG), [], tmp_path / "out", cfg=CFG, split="val")
    assert (tmp_path / "out" / "qa.jsonl").read_text(encoding="utf-8") == "keep"


@pytest.mark.parametrize("key", ["relations", "detector", "depth"])
def test_meta_source_refuses_labels_made_with_other_settings(tmp_path, key):
    _manifest(tmp_path, {**CFG, key: {"x": 1}})
    with pytest.raises(ValueError, match=key):
        MetaSource(tmp_path, {**CFG, key: {"x": 2}})


def test_meta_source_needs_the_source_manifest(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        MetaSource(tmp_path, CFG)


def test_score_floors_are_refused_before_prepare_data_and_infer(tmp_path):
    with pytest.raises(ValueError, match="R1 hand check"):
        emit_qa(QAConfig(unique_ignore="low_score_below_0.5"))
    with pytest.raises(ValueError, match="R1 hand check"):
        build_answerer(tmp_path, _with("low_score_below_0.45"), tmp_path, "cpu")
    assert emit_qa(QAConfig()) is not None


def test_uniqueness_guard_checks_every_test_manifest(tmp_path):
    folder = tmp_path / "val"
    folder.mkdir()
    (folder / "qa.jsonl").write_text(json.dumps({"image_id": "b", "split": "val"}) + "\n", encoding="utf-8")
    manifests = []
    for name, image in (("one.json", "a"), ("two.json", "b")):
        manifests.append(tmp_path / name)
        body = {"images": [{"image_id": 1, "file_name": f"{image}.jpg"}]}
        manifests[-1].write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(PermissionError):
        evaluate_variants(folder, {}, CFG, manifests, tmp_path / "parity")


def test_label_versions_must_match():
    old = [{"question": "q"}]
    relaxed = [{"qa_format_version": "2", "unique_ignore": "low_score"}]
    check_same_label_version({"train": old, "val": old})
    check_same_label_version({"train": relaxed, "val": relaxed})
    for rows in ({"train": old, "val": relaxed}, {"train": old + relaxed}):
        with pytest.raises(ValueError, match="never mix"):
            check_same_label_version(rows)


def test_unique_ignore_none_does_not_change_training_provenance():
    old = {"qa": {"max_where_clauses": 3}}
    none = {"qa": {"max_where_clauses": 3, "unique_ignore": "none"}}
    relaxed = {"qa": {"max_where_clauses": 3, "unique_ignore": "low_score"}}
    hashes = [full_config_sha256(c, {"recipe": "optimized"}, 1, "m") for c in (old, none, relaxed)]
    assert hashes[0] == hashes[1] != hashes[2]


def test_named_classes_reads_the_where_anchors():
    record = {"type": "where", "question": "Where is the cup?", "answer": "Above the dining table and behind the car."}
    assert named_classes(record) == {"cup", "dining table", "car"}
