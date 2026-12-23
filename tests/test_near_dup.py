"""near-dup lists, several train folders with an exclusion list, and the report-target check of select-subset."""

import json

import pytest

pytest.importorskip("numpy")
pytest.importorskip("PIL")

from spvqa import cli  # noqa: E402
from spvqa.data.near_dup import ImageSet, find_near_duplicates, load_excluded, write_new_list  # noqa: E402


def picture(path, seed):
    import random

    from PIL import Image

    rng = random.Random(seed)
    small = Image.new("L", (8, 8))
    small.putdata([rng.randrange(256) for _ in range(64)])
    path.parent.mkdir(parents=True, exist_ok=True)
    small.resize((64, 64), Image.BILINEAR).convert("RGB").save(path, quality=90)


def image_set(tmp, name, seeds, split=None):
    images = []
    for i, seed in enumerate(seeds):
        file_name = f"{name}_{i}.jpg"
        picture(tmp / name / file_name, seed)
        images.append({"image_id": i, "file_name": file_name})
    manifest = tmp / f"{name}.json"
    manifest.write_text(json.dumps({"images": images}), encoding="utf-8")
    return ImageSet(manifest, tmp / name, split)


def test_only_the_drop_side_is_listed_and_the_list_is_bound_to_its_manifest(tmp_path):
    drop = image_set(tmp_path, "addon", [1, 2], "train")
    held = image_set(tmp_path, "test", [2, 3])
    doc = find_near_duplicates([drop], [held])
    assert [r["file_name"] for r in doc["exclude"]] == ["addon_1.jpg"]
    assert doc["exclude"][0]["duplicate_of"]["file_name"] == "test_0.jpg"
    out = tmp_path / "list.json"
    write_new_list(doc, out)
    with pytest.raises(FileExistsError):
        write_new_list(doc, out)
    assert load_excluded(out, "train", drop.manifest) == {"addon_1"}
    with pytest.raises(ValueError, match="did not check"):
        load_excluded(out, "test")
    with pytest.raises(ValueError, match="another train manifest"):
        load_excluded(out, "train", held.manifest)


def test_a_missing_image_is_refused(tmp_path):
    drop = image_set(tmp_path, "addon", [1], "train")
    held = image_set(tmp_path, "test", [2])
    (tmp_path / "test" / "test_0.jpg").unlink()
    with pytest.raises(FileNotFoundError, match="fetch them first"):
        find_near_duplicates([drop], [held])


def folder(tmp, name, ids, **extra):
    d = tmp / name
    d.mkdir()
    rows = [{"image_id": i, "type": "count", "question": "q", "answer": "1", **extra} for i in ids]
    (d / "qa.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (d / "prepare_data.manifest.json").write_text(name, encoding="utf-8")
    return d


def test_train_sources_merge_exclude_and_keep_one_folder_unchanged(tmp_path):
    pytest.importorskip("torch")
    from spvqa.training.data import data_manifest_sha256, read_train_sources

    base, add = folder(tmp_path, "base", ["b", "d"]), folder(tmp_path, "add", ["a", "c"])
    one = read_train_sources(base, tmp_path / "img")
    assert (one.images_dir, one.data_sha256, one.info) == (tmp_path / "img", data_manifest_sha256(base), None)

    listed = tmp_path / "list.json"
    listed.write_text(
        json.dumps(
            {
                "meta": {"version": "phash64-v1", "n_images": {"train": 2}},
                "exclude": [{"split": "train", "file_name": "c.jpg"}],
            }
        ),
        encoding="utf-8",
    )
    both = read_train_sources([base, add], [tmp_path / "i1", tmp_path / "i2"], [listed])
    assert [r["image_id"] for r in both.qa] == ["a", "b", "d"]
    assert both.images_dir["a"] == tmp_path / "i2" and both.images_dir["b"] == tmp_path / "i1"
    assert both.info["n_images_excluded"] == 1 and both.data_sha256 != one.data_sha256
    with pytest.raises(ValueError, match="one images folder"):
        read_train_sources([base, add], [tmp_path / "i1"])
    with pytest.raises(ValueError, match="never mix"):
        read_train_sources([base, folder(tmp_path, "v2", ["z"], qa_format_version="2")])
    with pytest.raises(ValueError, match="two train data folders"):
        read_train_sources([base, folder(tmp_path, "dup", ["b"])])


def test_select_subset_refuses_an_existing_report_before_writing(tmp_path, monkeypatch):
    from spvqa.evaluation.addon_report import report_path

    target = report_path(tmp_path)
    target.write_text("x", encoding="utf-8")
    monkeypatch.setattr("spvqa.data.addon.run_addon", lambda *a, **k: pytest.fail("wrote manifests"))
    with pytest.raises(SystemExit, match="never overwritten"):
        cli.main(["select-subset", "--exclude-manifest", "x.json", "--report-dir", str(tmp_path)])
