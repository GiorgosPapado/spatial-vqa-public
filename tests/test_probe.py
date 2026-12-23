"""Left/right probe: pair selection, box mapping, test refusal and an end-to-end run with a tiny fake encoder."""

import json
import random
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
Image = pytest.importorskip("PIL.Image")

from spvqa.cli import build_parser  # noqa: E402
from spvqa.data.relations import RelationParams, SceneObject, build_scene, scene_to_dict  # noqa: E402
from spvqa.evaluation import probe  # noqa: E402

W, H, GRID = 64, 48, 4


class FakeProcessor:
    """Square resize like BlipImageProcessor: the red channel of the image as GRID x GRID pixels."""

    def __call__(self, im, return_tensors):
        small = im.resize((GRID, GRID), Image.Resampling.BOX)
        data = torch.tensor(list(small.getchannel("R").tobytes()), dtype=torch.float32)
        return {"pixel_values": data.reshape(1, 1, GRID, GRID) / 255}


class FakeVision(torch.nn.Module):
    """One token per patch: (pixel, column, row, 1), after a CLS token that must not be pooled."""

    def forward(self, pixel_values):
        n = pixel_values.shape[0]
        rows, cols = torch.meshgrid(torch.arange(GRID.__float__()), torch.arange(GRID.__float__()), indexing="ij")
        pos = torch.stack([cols, rows, torch.ones_like(cols)], -1).reshape(1, GRID * GRID, 3).expand(n, -1, -1)
        tokens = torch.cat([pixel_values.reshape(n, GRID * GRID, 1), pos], -1)
        return SimpleNamespace(last_hidden_state=torch.cat([torch.full((n, 1, 4), 99.0), tokens], 1))


def _write_split(root, split, ids):
    data, images = root / f"qa_{split}", root / f"images_{split}"
    (data / "meta").mkdir(parents=True)
    images.mkdir()
    rows = []
    for n, image_id in enumerate(ids):
        rng = random.Random(f"{split}{n}")
        names = rng.sample(["cup", "dog", "chair", "book"], 2)
        xs = [2.0, 42.0]
        objs = [
            SceneObject(i + 1, name, (x, 10.0, x + 18.0, 30.0), 360.0, 2.0, 0.9)
            for i, (name, x) in enumerate(zip(names, xs))
        ]
        meta = scene_to_dict(build_scene(objs, W, H, RelationParams()))
        (data / "meta" / f"{image_id}.json").write_text(json.dumps(meta), encoding="utf-8")
        Image.new("RGB", (W, H), (rng.randrange(256), 0, 0)).save(images / f"{image_id}.jpg")
        rows.append({"image_id": image_id, "split": split})
    (data / "meta_index.csv").write_text("image_id\n" + "".join(f"{i}\n" for i in ids), encoding="utf-8")
    (data / "qa.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return probe.Split(data, images)


def _manifest(path, ids):
    images = [{"image_id": i, "file_name": f"{name}.jpg"} for i, name in enumerate(ids, 9000)]
    path.write_text(json.dumps({"images": images}), encoding="utf-8")
    return path


def _run(tmp_path, train, val, manifest, **kw):
    args = dict(
        train=train,
        val=val,
        test_manifests=[manifest],
        vision_model=FakeVision(),
        image_processor=FakeProcessor(),
        model_id="fake/model",
        revision="abc",
        out_json=tmp_path / "out" / "probe.json",
        report_md=tmp_path / "out" / "probe.md",
        device=torch.device("cpu"),
        cfg=probe.ProbeConfig(n_boot=100, batch_size=3, max_iter=50),
    )
    return probe.run_probe(**{**args, **kw})


def test_scene_pairs_need_unique_names_and_a_left_relation():
    def scene(labels, dropped_score=None):
        objs = [
            SceneObject(i + 1, lab, (x, 10.0, x + 18.0, 30.0), 360.0, 2.0, 0.9)
            for i, (lab, x) in enumerate(zip(labels, [2.0, 42.0]))
        ]
        if dropped_score is not None:
            objs.append(SceneObject(3, labels[0], (0.0, 0.0, 5.0, 5.0), 25.0, 2.0, dropped_score))
        return build_scene(objs, W, H, RelationParams())

    (pair,) = probe.scene_pairs(scene(["cup", "dog"]), "1")
    assert (pair.a, pair.b, pair.a_left) == ("cup", "dog", True)
    assert probe.scene_pairs(scene(["cup", "cup"]), "1") == []
    assert probe.scene_pairs(scene(["cup", "dog"], dropped_score=0.4), "1") == []  # a dropped cup counts too


def test_sampling_is_seeded_capped_and_balanced():
    base = [probe.Pair(str(i), "cup", "dog", (0, 0, 1, 1), (2, 0, 3, 1), W, H, True) for i in range(30)]
    got = probe.sample_pairs(base, 20, seed=1)
    assert got == probe.sample_pairs(base, 20, seed=1)
    assert len(got) == 20 and sum(p.a_left for p in got) == 10
    for p in got:
        assert (p.a_box[0] < p.b_box[0]) is p.a_left and (p.a == "cup") is p.a_left


def test_box_weights_follow_the_square_resize():
    w = probe.box_weights((32, 0, 64, 12), W, H, GRID).reshape(GRID, GRID)  # right half, top row
    assert w[0, 2] == w[0, 3] == 0.5 and w.sum() == 1
    half = probe.box_weights((0, 0, 24, 12), W, H, GRID).reshape(GRID, GRID)  # 1.5 patches wide
    assert half[0, 0].item() == pytest.approx(2 / 3)
    assert probe.box_weights((64, 48, 64, 48), W, H, GRID)[-1] == 1  # empty box at the corner


def test_cropping_or_padding_processor_is_refused():
    with pytest.raises(ValueError, match="do_center_crop"):
        probe.check_processor(SimpleNamespace(do_center_crop=True))
    size = {"height": 384, "width": 384}
    with pytest.raises(ValueError, match="pad_size"):
        probe.check_processor(SimpleNamespace(do_pad=True, size=size, pad_size={"height": 512, "width": 512}))
    probe.check_processor(SimpleNamespace(do_pad=True, size=size, pad_size=None))  # BLIP: a no-op pad


def test_run_probe_end_to_end(tmp_path):
    train = _write_split(tmp_path, "train", [f"t{i}" for i in range(80)])
    val = _write_split(tmp_path, "val", [f"v{i}" for i in range(60)])
    report = _run(tmp_path, train, val, _manifest(tmp_path / "test.json", ["x1"]))
    results = report["results"]
    assert set(results) == set(probe.FEATURE_SETS)
    # the fake tokens carry position: another image's tokens solve it too, so content adds nothing
    assert results["box_pooled"]["accuracy"] == 1.0 == results["box_pooled_other_image"]["accuracy"]
    assert report["difference"]["difference"] == 0 and report["difference"]["ci95"] == [0, 0]
    assert report["verdict"] == probe.ADDS_NOTHING
    assert results["image_mean_and_names"]["accuracy"] < 0.8  # no box information
    shuffled = results["box_pooled_shuffled_labels"]
    assert [r["seed"] for r in shuffled["runs"]] == [42, 43, 44, 45, 46]
    assert shuffled["range"][0] <= shuffled["accuracy"] <= shuffled["range"][1]
    assert results["box_pooled"]["n_features"] == 8
    assert report["n"]["val"] == {"pairs": 60, "images": 60, "a_left_true": 30}
    stored = json.loads((tmp_path / "out" / "probe.json").read_text(encoding="utf-8"))
    assert stored["revision"] == "abc" and stored["results"] == results
    text = (tmp_path / "out" / "probe.md").read_text(encoding="utf-8")
    for wording in (
        "pooled in given boxes",
        "Only rule-decidable pairs",
        "Position embeddings alone can produce a positive result",
        "does not show that the model can find the named objects",
        "box_pooled minus box_pooled_other_image",
        "5 seeds",
        "## Provenance",
    ):
        assert wording in text
    with pytest.raises(FileExistsError):
        _run(tmp_path, train, val, tmp_path / "test.json")


class ContentVision(FakeVision):
    """Tokens with image content only: no position channels."""

    def forward(self, pixel_values):
        out = super().forward(pixel_values)
        out.last_hidden_state = out.last_hidden_state[..., :1]
        return out


def _paint_rows(split, ids):
    """The two objects share a row that differs between images; left is painted darker than right."""
    for n, image_id in enumerate(ids):
        path = split.data_dir / "meta" / f"{image_id}.json"
        meta = json.loads(path.read_text(encoding="utf-8"))
        top = 12.0 * random.Random(n).randrange(4)
        image = Image.new("RGB", (W, H))
        for obj, x, red in zip(meta["objects"], (0, 48), (100, 220), strict=True):
            obj["box"] = [float(x), top, x + 16.0, top + 12]
            image.paste((red, 0, 0), (x, int(top), x + 16, int(top) + 12))
        path.write_text(json.dumps(meta), encoding="utf-8")
        image.save(split.images_dir / f"{image_id}.jpg", quality=100)


def test_content_beyond_position_gives_a_positive_paired_difference(tmp_path):
    ids = {"train": [f"t{i}" for i in range(80)], "val": [f"v{i}" for i in range(60)]}
    splits = {k: _write_split(tmp_path, k, v) for k, v in ids.items()}
    for k, v in ids.items():
        _paint_rows(splits[k], v)
    manifest = _manifest(tmp_path / "test.json", ["x1"])
    report = _run(tmp_path, splits["train"], splits["val"], manifest, vision_model=ContentVision())
    assert report["results"]["box_pooled"]["accuracy"] > 0.95
    assert report["difference"]["ci95"][0] > 0 and report["verdict"] == probe.ADDS


def test_other_image_control_uses_the_donor_tokens_at_the_same_boxes(tmp_path):
    split = _write_split(tmp_path, "val", ["v0", "v1", "v2"])
    pairs = probe.load_pairs(split.data_dir, ["v0", "v1", "v2"], 10, seed=1)
    donors = probe.donor_images(pairs, seed=1)
    assert donors == probe.donor_images(pairs, seed=1)
    assert sorted(donors.values()) == sorted(donors) and all(k != v for k, v in donors.items())
    cpu = torch.device("cpu")
    feats = probe.extract_features(pairs, split.images_dir, FakeVision(), FakeProcessor(), cpu, donors, batch_size=2)
    own = {p.image_id: i for i, p in enumerate(pairs)}
    for i, p in enumerate(pairs):
        # channel 0 is image content (flat per image here), channels 1-3 are position
        donor_row = feats.box[own[donors[p.image_id]]].reshape(2, 4)
        other, box = feats.other[i].reshape(2, 4), feats.box[i].reshape(2, 4)
        assert torch.allclose(other[:, 0], donor_row[:, 0]) and torch.allclose(other[:, 1:], box[:, 1:])
    with pytest.raises(ValueError, match="2 images"):
        probe.donor_images(pairs[:1], seed=1)


def test_verdict_is_on_the_paired_difference():
    assert probe.verdict([-0.01, 0.05]) == probe.ADDS_NOTHING
    assert probe.verdict([0.0, 0.05]) == probe.ADDS_NOTHING
    assert probe.verdict([-0.09, -0.01]) == probe.ADDS_NOTHING
    assert probe.verdict([0.01, 0.05]) == probe.ADDS


def test_zero_bootstrap_fails_before_any_extraction(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="n_boot"):
        probe.ProbeConfig(n_boot=0)
    pytest.importorskip("transformers")
    from transformers import BlipProcessor

    from spvqa.cli import main

    monkeypatch.setattr(BlipProcessor, "from_pretrained", lambda *a, **k: pytest.fail("the model was loaded"))
    base = ["probe-lr", "--train-data", "a", "--train-images", "b", "--val-data", "c", "--val-images", "d"]
    out = ["--test-manifest", "m.json", "--out", str(tmp_path / "o.json"), "--report", str(tmp_path / "r.md")]
    with pytest.raises(ValueError, match="n_boot"):
        main([*base, *out, "--bootstrap", "0", "--device", "cpu"])


@pytest.mark.parametrize("where", ["train", "val"])
def test_test_images_are_refused_before_labels_are_read(tmp_path, where):
    train = _write_split(tmp_path, "train", ["t0", "t1"])
    val = _write_split(tmp_path, "val", ["v0", "v1"])
    bad = train if where == "train" else val
    (bad.data_dir / "qa.jsonl").write_text("not json\n", encoding="utf-8")
    manifest = _manifest(tmp_path / "test.json", ["t1" if where == "train" else "v1"])
    with pytest.raises(PermissionError, match="test manifest"):
        _run(tmp_path, train, val, manifest)
    assert not (tmp_path / "out").exists()


def test_wrong_split_rows_and_missing_manifest_are_refused(tmp_path):
    test_like = _write_split(tmp_path, "test", ["a", "b"])
    manifest = _manifest(tmp_path / "test.json", ["x1"])
    for split in ("train", "val"):
        with pytest.raises(PermissionError):
            probe.checked_ids(test_like.data_dir, split, [manifest])
    with pytest.raises(ValueError, match="test manifest"):
        probe.checked_ids(test_like.data_dir, "val", [])


def test_cli_requires_a_test_manifest_and_defaults_to_auto_device():
    base = ["probe-lr", "--train-data", "a", "--train-images", "b", "--val-data", "c", "--val-images", "d"]
    base += ["--out", "o.json", "--report", "r.md"]
    with pytest.raises(SystemExit):
        build_parser().parse_args(base)
    args = build_parser().parse_args([*base, "--test-manifest", "m.json"])
    assert (args.device, args.n_train_pairs, args.n_val_pairs) == ("auto", 4000, 1000)
