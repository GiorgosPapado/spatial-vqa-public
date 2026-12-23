import json
import random

import pytest

from spvqa.data.subset import SubsetConfig, assert_disjoint, run_selection, select_split, select_test

CATS = [{"id": i + 1, "name": n} for i, n in enumerate(["person", "cup", "bowl", "dog", "car", "chair", "book"])]


def make_coco(split, n_images, seed, id0):
    rng = random.Random(seed)
    images, anns = [], []
    aid = id0 * 1000
    for k in range(n_images):
        iid = id0 + k
        w, h = 640, 480
        images.append({"id": iid, "file_name": f"COCO_{split}2014_{iid:012d}.jpg", "width": w, "height": h})
        n = rng.randint(2, 4)
        for _ in range(n):
            bw, bh = rng.randint(80, 200), rng.randint(80, 200)
            x, y = rng.randint(0, w - bw), rng.randint(0, h - bh)
            # person is very common, to exercise the per-class cap
            cat = 1 if rng.random() < 0.6 else rng.randint(2, 7)
            aid += 1
            anns.append({"id": aid, "image_id": iid, "category_id": cat, "bbox": [x, y, bw, bh],
                         "area": bw * bh * 0.7, "iscrowd": 0})
    return {"images": images, "annotations": anns, "categories": CATS}


def add_bad_images(coco, split, base):
    def im(i, w=640, h=480):
        d = {"id": base + i, "file_name": f"COCO_{split}2014_{base + i:012d}.jpg", "width": w, "height": h}
        coco["images"].append(d)
        return d["id"]

    def ann(iid, box, area=None, crowd=0, cat=2):
        coco["annotations"].append({"id": 10**8 + len(coco["annotations"]), "image_id": iid, "category_id": cat,
                                    "bbox": box, "area": area or box[2] * box[3] * 0.7, "iscrowd": crowd})

    tiny = im(1, 200, 150)
    ann(tiny, [0, 0, 80, 80]), ann(tiny, [100, 60, 80, 80])
    single = im(2)
    ann(single, [0, 0, 100, 100])
    crowd = im(3)
    ann(crowd, [0, 0, 100, 100]), ann(crowd, [200, 0, 100, 100]), ann(crowd, [400, 0, 100, 100], crowd=1)
    full = im(4)
    ann(full, [0, 0, 620, 470]), ann(full, [200, 0, 100, 100])
    return {tiny, single, crowd, full}


@pytest.fixture
def cfg():
    return SubsetConfig(min_side=300, class_cap_frac=0.5, max_per_multiset=50)


def test_filters_reject_bad_images(cfg):
    coco = make_coco("train", 40, 1, 1000)
    bad = add_bad_images(coco, "train", 5000)
    res = select_split(coco, "train", 1000, cfg)
    got = {i["image_id"] for i in res["images"]}
    assert not got & bad
    assert res["meta"]["filter_rejects"]["min_resolution"] == 1
    assert res["meta"]["filter_rejects"]["has_crowd_annotation"] == 1
    assert res["meta"]["filter_rejects"]["near_full_image_box"] == 1
    assert res["meta"]["filter_rejects"]["instance_count"] == 1


def test_deterministic_and_count(cfg):
    coco = make_coco("train", 120, 2, 1000)
    a = select_split(coco, "train", 30, cfg)
    b = select_split(coco, "train", 30, cfg)
    assert a["images"] == b["images"] and len(a["images"]) == 30
    assert len({i["image_id"] for i in a["images"]}) == 30
    assert all(i["reasons"] and "score" in i and i["tags"] for i in a["images"])


def test_class_cap_limits_person(cfg):
    coco = make_coco("train", 300, 4, 1000)
    small = SubsetConfig(**{**cfg.__dict__, "class_cap_frac": 0.3})
    res = select_split(coco, "train", 40, small)
    strict = [i for i in res["images"] if not i["components"].get("cap_relaxed")]
    with_person = sum("person" in i["categories"] for i in strict)
    assert with_person <= 12 and len(strict) > 0
    with_person = sum("person" in i["categories"] for i in res["images"])
    plain = select_split(coco, "train", 40, SubsetConfig(**{**cfg.__dict__, "class_cap_frac": 1.0}))
    assert with_person <= sum("person" in i["categories"] for i in plain["images"])


def test_no_duplicate_layouts(cfg):
    coco = make_coco("train", 100, 5, 1000)
    # clone image 1000 with a new id: identical categories and layout
    clone_id = 9999
    coco["images"].append({**coco["images"][0], "id": clone_id, "file_name": f"COCO_train2014_{clone_id:012d}.jpg"})
    for a in [a for a in coco["annotations"] if a["image_id"] == 1000]:
        coco["annotations"].append({**a, "id": a["id"] + 10**7, "image_id": clone_id})
    res = select_split(coco, "train", 100, cfg)
    ids = {i["image_id"] for i in res["images"]}
    assert not ({1000, clone_id} <= ids)


def test_wrong_split_name_rejected(cfg):
    with pytest.raises(ValueError):
        select_split(make_coco("val", 10, 6, 1000), "train", 5, cfg)


def test_val_and_train_disjoint_and_files_written(tmp_path, cfg):
    ann = tmp_path / "ann"
    ann.mkdir()
    (ann / "instances_train2014.json").write_text(json.dumps(make_coco("train", 80, 7, 1000)))
    (ann / "instances_val2014.json").write_text(json.dumps(make_coco("val", 40, 8, 500000)))
    cfg.n_train, cfg.n_val = 30, 10
    res = run_selection(ann, tmp_path / "out", cfg)
    train = json.loads((tmp_path / "out" / "subset_train.json").read_text())
    val = json.loads((tmp_path / "out" / "subset_val.json").read_text())
    assert len(train["images"]) == 30 and len(val["images"]) == 10
    assert all("_val2014_" in i["file_name"] for i in val["images"])
    assert not {i["image_id"] for i in train["images"]} & {i["image_id"] for i in val["images"]}
    report = (tmp_path / "out" / "subset_report.md").read_text()
    assert "Class histogram" in report and "Relation geometry" in report
    assert set(res) == {"train", "val"}


def test_assert_disjoint_detects_overlap():
    with pytest.raises(AssertionError):
        assert_disjoint([{"image_id": 1, "file_name": "a"}], [{"image_id": 1, "file_name": "b"}])


def test_assert_disjoint_names_the_pair():
    a, b, c = [{"image_id": 1, "file_name": "a"}], [{"image_id": 2, "file_name": "b"}], [{"image_id": 1, "file_name": "c"}]
    assert_disjoint(a, b)
    with pytest.raises(AssertionError, match="train/test"):
        assert_disjoint(a, b, c)
    with pytest.raises(AssertionError, match="val/test"):
        assert_disjoint([], b, [{"image_id": 9, "file_name": "b"}])


def test_select_test_is_seeded_disjoint_from_val_and_records_provenance(cfg):
    coco = make_coco("val", 120, 11, 500000)
    cfg.n_val = 20
    val = select_split(coco, "val", 20, cfg)["images"]
    m1 = select_test(coco, val, 30, 42, cfg, "abc")
    m2 = select_test(coco, val, 30, 42, cfg, "abc")
    m3 = select_test(coco, val, 30, 7, cfg, "abc")
    assert m1["images"] == m2["images"] and m1["images"] != m3["images"]
    assert len(m1["images"]) == 30 and m1["seed"] == 42 and m1["n"] == 30 and m1["annotations_sha256"] == "abc"
    assert not {i["image_id"] for i in m1["images"]} & {i["image_id"] for i in val}
    assert all("_val2014_" in i["file_name"] for i in m1["images"])
    with pytest.raises(ValueError, match="need"):
        select_test(coco, val, 10_000, 42, cfg)
    with pytest.raises(ValueError, match="val2014"):
        select_test(make_coco("train", 10, 1, 1000), val, 2, 42, cfg)


def test_select_test_excludes_earlier_manifests(cfg):
    coco = make_coco("val", 120, 11, 500000)
    val = select_split(coco, "val", 20, cfg)["images"]
    v1 = select_test(coco, val, 30, 42, cfg)
    other = select_test(coco, val, 10, 7, cfg)["images"]
    exclude = {"splits/v1.json": v1["images"], "manifests/v1.json": other}
    v2 = select_test(coco, val, 30, 42, cfg, exclude=exclude)
    taken = {i["image_id"] for i in [*val, *v1["images"], *other]}
    assert v2["n"] == 30 and not {i["image_id"] for i in v2["images"]} & taken
    assert v2["pool_size"] == v1["pool_size"] - len(taken - {i["image_id"] for i in val})
    assert v2["meta"]["split"] == "test"
