"""CLI-level train with per-epoch validation (real generate + scoring on a tiny BLIP), mix cap and disjointness."""

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
PIL_Image = pytest.importorskip("PIL.Image")

from spvqa import config as cfgmod  # noqa: E402
from spvqa.cli import main  # noqa: E402
from test_train_cli import FakeProcessor, FakeTokenizer  # noqa: E402
from tiny_blip import tiny_model  # noqa: E402

CONFIG = """seed: 5
model: {name: tiny}
train:
  recipe: optimized
  epochs: 2
  lr: 1.0e-2
  precision: fp32
  qa_mix: {min_spatial_frac: 0.5}
  recipes:
    optimized: {images_per_batch: 2, q_cap: 16, a_cap: 8, freeze_vision: true}
"""
TYPES = [
    "what_relation",
    "yes_no",
    "what_is_there",
    "count_class",
    "count_total",
    "where",
    "count_class",
    "count_class",
]


class DecodingTokenizer(FakeTokenizer):
    def batch_decode(self, gen, skip_special_tokens=True):
        return [" ".join(str(int(t)) for t in row) for row in gen]


class Processor(FakeProcessor):
    tokenizer = DecodingTokenizer()

    def save_pretrained(self, path):
        return None


def make_split(root, name, ids, split=None):
    data, imgs = root / f"{name}_data", root / f"{name}_imgs"
    data.mkdir()
    imgs.mkdir()
    rows = []
    for i in ids:
        PIL_Image.new("RGB", (40, 40)).save(imgs / f"{i}.jpg")
        rows += [
            {
                "image_id": i,
                "split": split or name[:2].replace("tr", "train").replace("va", "val"),
                "type": t,
                "question": f"question {t} {k}",
                "answer": "a bowl",
            }
            for k, t in enumerate(TYPES)
        ]
    (data / "qa.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    (data / "prepare_data.manifest.json").write_text("{}", encoding="utf-8")
    return data, imgs


@pytest.fixture
def env(tmp_path, monkeypatch):
    from transformers import BlipForQuestionAnswering as blip_cls
    from transformers import BlipProcessor

    monkeypatch.setattr(blip_cls, "from_pretrained", classmethod(lambda cls, *a, **k: tiny_model()))
    monkeypatch.setattr(BlipProcessor, "from_pretrained", classmethod(lambda cls, *a, **k: Processor()))
    monkeypatch.setattr(blip_cls, "save_pretrained", lambda self, path, **k: path.mkdir(parents=True, exist_ok=True))
    monkeypatch.setenv("SPATIAL_DATA_ROOT", str(tmp_path / "root"))
    cfgmod.get_settings.cache_clear()
    cfg = tmp_path / "c.yaml"
    cfg.write_text(CONFIG, encoding="utf-8")
    yield tmp_path, cfg
    cfgmod.get_settings.cache_clear()


def args(cfg, tr, va, out, *extra):
    return [
        "--config", str(cfg), "train", "--data", str(tr[0]), "--images", str(tr[1]),
        "--val-data", str(va[0]), "--val-images", str(va[1]), "--out", str(out), *extra,
    ]  # fmt: skip


def test_train_validates_each_epoch_caps_the_mix_and_writes_best(env):
    tmp, cfg = env
    tr, va = make_split(tmp, "tr", ["a", "b", "c"]), make_split(tmp, "va", ["x", "y"])
    out = tmp / "run"
    assert main(args(cfg, tr, va, out)) == 0
    m = json.loads((out / "metrics.json").read_text())
    assert [h["epoch"] for h in m["val_history"]] == [1, 2]
    assert {"macro_em", "val_loss", "em_per_type"} <= m["val_history"][0].keys()
    assert m["best"]["metric"] == max(h["selection_metric"] for h in m["val_history"])
    mix = m["qa_mix"]
    assert mix["spatial_frac_after"] >= 0.5 and mix["before"]["count_total"] == 3
    assert m["n_qa_pairs"] == mix["n_after"] < mix["n_before"]
    assert (out / "checkpoint_best").is_dir() and (out / "checkpoint_last").is_dir()
    assert "qa_image_ids" in m["disjointness_checked"]


def test_only_the_training_loader_flips_even_at_p_one(env, monkeypatch):
    from spvqa.training import data as data_mod

    calls, real = [], data_mod._load_pixels

    def spy(proc, images_dir, image_id, flip=False):
        calls.append((image_id, flip))
        return real(proc, images_dir, image_id, flip)

    monkeypatch.setattr(data_mod, "_load_pixels", spy)
    tmp, cfg = env
    tr, va = make_split(tmp, "tr", ["a", "b", "c"]), make_split(tmp, "va", ["x", "y"])
    assert main(args(cfg, tr, va, tmp / "run", "--set", "augment={hflip_p: 1.0}")) == 0
    train_calls = [f for i, f in calls if i in "abc"]
    val_calls = [f for i, f in calls if i in "xy"]
    assert train_calls and all(train_calls)  # p=1: every training image is mirrored
    assert val_calls and not any(val_calls)  # the validator never requests a flip


def test_train_refuses_overlapping_train_and_val_images(env):
    tmp, cfg = env
    tr, va = make_split(tmp, "tr", ["a", "b"]), make_split(tmp, "va", ["b", "z"])
    with pytest.raises(AssertionError, match="share 1 image ids"):
        main(args(cfg, tr, va, tmp / "run"))


def test_train_checks_manifests_when_given(env):
    tmp, cfg = env
    tr, va = make_split(tmp, "tr", ["a", "b"]), make_split(tmp, "va", ["x", "y"])
    img = lambda i: {"image_id": i, "file_name": f"{i}.jpg"}  # noqa: E731
    sub, test = tmp / "sub.json", tmp / "test.json"
    sub.write_text(json.dumps({"images": [img("a"), img("b")]}), encoding="utf-8")
    test.write_text(json.dumps({"images": [img("a")]}), encoding="utf-8")  # a train image listed as test
    with pytest.raises(AssertionError, match="listed in the test manifest"):
        main(args(cfg, tr, va, tmp / "run", "--train-subset", str(sub), "--test-manifest", str(test)))


def test_val_cap_precision_revision_and_protocol_are_recorded(env):
    tmp, cfg = env
    tr, va = make_split(tmp, "tr", ["a", "b", "c"]), make_split(tmp, "va", ["x", "y", "z"])
    out = tmp / "run"
    assert main(args(cfg, tr, va, out, "--set", "val_max_images=2")) == 0
    m = json.loads((out / "metrics.json").read_text())
    assert m["val_max_images"] == 2 and m["val_n_images"] == 2 and m["val_n_pairs"] == 16
    assert all(h["precision"] == "fp32" for h in m["val_history"])
    assert "decoder" in m["val_protocol"] and "model_revision" in m


def test_val_image_cap_is_deterministic_and_none_means_all():
    from spvqa.training.run import cap_val_images

    qa = [{"image_id": str(i % 10)} for i in range(30)]
    assert cap_val_images(qa, None, 1) == qa and cap_val_images(qa, 10, 1) == qa
    a = cap_val_images(qa, 4, 1)
    assert a == cap_val_images(qa, 4, 1) and len({r["image_id"] for r in a}) == 4 and len(a) == 12


def test_model_revision_changes_the_config_hashes():
    from spvqa.training import run

    t = {"lr": 1.0}
    assert run.config_sha256(t, 1, "m") == run.config_sha256(t, 1, "m", None)
    assert run.config_sha256(t, 1, "m", "abc") != run.config_sha256(t, 1, "m")
    assert run.full_config_sha256({}, t, 1, "m", "abc") != run.full_config_sha256({}, t, 1, "m")
