"""R5 lr-relax-1: pair counting, val-only guard, seeded sheet. Synthetic scenes, no torch, no real data.
Run: python -m pytest tests/test_lr_relax.py"""

import csv
import json

import pytest

from spvqa.data.qa import QAConfig
from spvqa.data.relations import RelationParams, SceneObject, build_scene, scene_to_dict
from spvqa.evaluation.lr_relax import COMBINED, analyse, claims, load_val, write_sheet

PARAMS = RelationParams()


def _meta(*boxes, depths=(2.0, 2.0)):
    objs = [
        SceneObject(i, label, box, 100.0 - i, depth, 0.9)
        for i, (label, box, depth) in enumerate(zip(("cup", "bowl"), boxes, depths))
    ]
    return scene_to_dict(build_scene(objs, 640, 480, PARAMS))


# centre distance / widths = 25 / 100 = 0.25: between 0.2 and 0.325
NEAR = ((10, 10, 60, 60), (35, 10, 85, 60))
FAR = ((10, 10, 60, 60), (300, 10, 350, 60))  # left/right already
# same centre x: shifted at neither edge, so no threshold can admit it
STACKED = ((10, 10, 60, 60), (10, 200, 60, 250))


def _metas():
    return {
        "near": _meta(*NEAR),
        "far": _meta(*FAR),
        "stacked": _meta(*STACKED),
        "deep": _meta(*FAR, depths=(1.0, 5.5)),  # |dd| 4.5: between 3.8 and 5.0
    }


def test_each_knob_admits_only_what_it_blocks():
    result, new = analyse(_metas(), PARAMS, QAConfig(), 42)
    ids = {name: sorted(p.image_id for p in pairs) for name, pairs in new.items()}
    assert ids == {
        "overlap=0.2": ["near"],
        "contain_iom=0.9": [],
        "depth_close=5.0": ["deep"],
        COMBINED: ["deep", "near"],
    }
    combined = result["variants"][COMBINED]
    assert (combined["gained"], combined["images_gaining"], combined["images_gaining_first"]) == (2, 2, 2)
    assert result["variants"]["current"]["lr_pairs"] == 1
    assert result["recompute_differs_from_stored"] == 0
    assert PARAMS == RelationParams()


def test_load_val_refuses_images_outside_the_val_manifest(tmp_path):
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta" / "a.json").write_text("{}", encoding="utf-8")
    manifest = tmp_path / "val.json"
    manifest.write_text(json.dumps({"images": [{"file_name": "b.jpg"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="val only"):
        load_val(tmp_path, manifest)
    manifest.write_text(json.dumps({"images": [{"file_name": "a.jpg"}]}), encoding="utf-8")
    assert list(load_val(tmp_path, manifest)) == ["a"]


def test_sheet_is_seeded_unjudged_and_never_overwritten(tmp_path):
    image = pytest.importorskip("PIL.Image")
    metas = _metas()
    _, new = analyse(metas, PARAMS, QAConfig(), 42)
    rows = claims(metas, new, PARAMS, 100, 42)
    assert rows == claims(metas, new, PARAMS, 100, 42)
    for row in rows:
        left = row["box_a"][0] < row["box_b"][0]
        assert row["relation"] == ("left" if left else "right")
        assert row["claim"].startswith(f"A ({row['names'][0]}) is to the {row['relation']} of B")
        image.new("RGB", (640, 480)).save(tmp_path / f"{row['image_id']}.jpg")
    write_sheet(rows, tmp_path, tmp_path / "sheet")
    with open(tmp_path / "sheet" / "sheet.csv", newline="", encoding="utf-8") as fh:
        sheet = list(csv.DictReader(fh))
    assert len(sheet) == 2 and all(r["verdict"] == "" for r in sheet)
    assert all((tmp_path / "sheet" / r["image_file"]).is_file() for r in sheet)
    with pytest.raises(FileExistsError):
        write_sheet(rows, tmp_path, tmp_path / "sheet")
