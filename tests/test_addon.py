import json
from pathlib import Path

import pytest

from spvqa import cli
from spvqa.data.addon import AddonPaths, ExpandConfig, run_addon
from spvqa.data.subset import SubsetConfig
from spvqa.evaluation.addon_report import write_report

CATS = [{"id": 1, "name": "person"}, {"id": 2, "name": "cup"}]


def _coco(split, id0, counts):
    """One image per entry of counts, all with the same layout prefix (so dedup/multiset would drop most)."""
    images, anns = [], []
    for k, n in enumerate(counts):
        iid = id0 + k
        images.append({"id": iid, "file_name": f"COCO_{split}2014_{iid:012d}.jpg", "width": 640, "height": 480})
        for j in range(n):
            box = [10 + 55 * j, 100, 50, 80]
            anns.append(
                {
                    "id": iid * 100 + j,
                    "image_id": iid,
                    "category_id": 1 + j % 2,
                    "bbox": box,
                    "area": 4000,
                    "iscrowd": 0,
                }
            )
    return {"images": images, "annotations": anns, "categories": CATS}


def _images(coco, *idx):
    return [
        {"image_id": i["id"], "file_name": i["file_name"], "categories": ["cup", "person"], "n_instances": 2}
        for i in (coco["images"][k] for k in idx)
    ]


def _dump(path: Path, obj) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")
    return path


@pytest.fixture
def paths(tmp_path):
    train = _coco("train", 1000, [2] * 20 + [8] * 5 + [11, 1])
    val = _coco("val", 5000, [2] * 6 + [7] * 6 + [10] * 4)
    ann = tmp_path / "annotations"
    _dump(ann / "instances_train2014.json", train)
    _dump(ann / "instances_val2014.json", val)
    subset_train = _dump(tmp_path / "work" / "subset_train.json", {"images": _images(train, 0, 1)})
    subset_val = _dump(tmp_path / "work" / "subset_val.json", {"images": _images(val, 0, 6)})
    test = _dump(tmp_path / "manifests" / "test2_val2014.json", {"images": _images(val, 1, 7)})
    near = {"exclude": [{"split": "train", "file_name": train["images"][2]["file_name"]}]}
    listed = _dump(tmp_path / "manifests" / "exclude_near_duplicates.json", near)
    return AddonPaths(ann, tmp_path / "work", subset_train, subset_val, (test,), listed, tmp_path)


def _run(paths, **kw):
    return run_addon(paths, SubsetConfig(), ExpandConfig(**{"val_slice_n": 5, "pilot_n": 3, **kw}))


def test_addon_takes_every_remaining_eligible_image_and_slice_is_busy_and_disjoint(paths):
    res = _run(paths)
    added = res["images"]["train_addon"]
    # 25 eligible at 10 (11 and 1 instances rejected), minus 2 existing and 1 near-duplicate; no caps, no dedup
    assert sorted(i["image_id"] for i in added) == [*range(1003, 1025)]
    chosen = res["images"]["val_slice"]
    assert len(chosen) == 5 and all(7 <= i["n_instances"] <= 10 for i in chosen)
    assert not {i["image_id"] for i in chosen} & {5000, 5001, 5006, 5007}
    addon = json.loads(res["written"]["addon"].read_text(encoding="utf-8"))
    assert addon["meta"]["split"] == "train" and addon["meta"]["n"] == len(addon["images"])
    pilot = json.loads(res["written"]["pilot"].read_text(encoding="utf-8"))
    assert pilot["images"] == addon["images"][:3]
    assert json.loads(res["written"]["val_slice"].read_text(encoding="utf-8"))["meta"]["split"] == "val"


def test_addon_is_seeded_and_never_overwrites(paths, tmp_path):
    first = _run(paths)["images"]
    with pytest.raises(FileExistsError):
        _run(paths)
    again = _run(AddonPaths(**{**paths.__dict__, "out_dir": tmp_path / "other"}))["images"]
    assert again == first
    assert [i["image_id"] for i in first["train_addon"]] != sorted(i["image_id"] for i in first["train_addon"])


def test_addon_refuses_a_forgotten_test_manifest_and_leaks(paths, tmp_path):
    with pytest.raises(ValueError, match="exclude-manifest"):
        _run(AddonPaths(**{**paths.__dict__, "exclude_manifests": ()}))
    leak = json.loads(paths.val_subset.read_text(encoding="utf-8"))["images"][:1]
    paths.exclude_manifests[0].write_text(json.dumps({"images": leak}), encoding="utf-8")
    with pytest.raises(AssertionError, match="val_subset"):
        _run(paths)
    assert not (tmp_path / "work" / "spvqa_addon_train_mi10.json").exists()


def test_addon_report(paths, tmp_path):
    res = _run(paths)
    text = write_report(res, paths, tmp_path / "docs").read_text(encoding="utf-8")
    assert "**added: 22**" in text and "DIFFERENT" in text and "## Disjointness" in text
    assert str(tmp_path) not in text
    with pytest.raises(FileExistsError):
        write_report(res, paths, tmp_path / "docs")


def test_cli_addon_mode_rejects_n_train():
    with pytest.raises(SystemExit, match="add-on"):
        cli.main(["select-subset", "--exclude-manifest", "x.json", "--n-train", "5"])
