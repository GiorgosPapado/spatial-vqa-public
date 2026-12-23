"""CLI-level train/resume test with a tiny random BLIP and a fake processor (no downloads)."""

import hashlib
import json
import zlib

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
PIL_Image = pytest.importorskip("PIL.Image")

from spvqa import config as cfgmod  # noqa: E402
from spvqa.cli import main  # noqa: E402
from tiny_blip import tiny_model  # noqa: E402

CONFIG = """seed: 5
model: {name: tiny}
relations: {min_score: 0.6}
train:
  recipe: optimized
  epochs: 1
  lr: 1.0e-2
  precision: fp32
  grad_accum: 1
  recipes:
    optimized: {images_per_batch: 1, q_cap: 16, a_cap: 8, freeze_vision: true}
"""


class FakeTokenizer:
    model_max_length = 64

    def _ids(self, text):
        return [3] + [4 + zlib.crc32(w.encode()) % 59 for w in text.split()] + [2]

    def __call__(self, texts, padding=False, truncation=False, max_length=None, return_tensors=None):
        ids = [self._ids(t)[:max_length] if truncation else self._ids(t) for t in texts]
        if return_tensors is None:
            return {"input_ids": ids}
        width = max(len(x) for x in ids)
        mask = [[1] * len(x) + [0] * (width - len(x)) for x in ids]
        return {
            "input_ids": torch.tensor([x + [0] * (width - len(x)) for x in ids]),
            "attention_mask": torch.tensor(mask),
        }


class FakeImageProcessor:
    def __call__(self, image, return_tensors=None):
        return {"pixel_values": torch.zeros(1, 3, 32, 32)}


class FakeProcessor:
    tokenizer = FakeTokenizer()
    image_processor = FakeImageProcessor()

    @classmethod
    def from_pretrained(cls, *a, **k):
        return cls()

    def save_pretrained(self, path):
        return None


def make_data(tmp_path):
    data, imgs = tmp_path / "data", tmp_path / "imgs"
    data.mkdir()
    imgs.mkdir()
    rows = []
    for i in range(3):
        PIL_Image.new("RGB", (40, 40)).save(imgs / f"im{i}.jpg")
        rows += [
            {"image_id": f"im{i}", "question": "what is left of the cup", "answer": "a bowl"},
            {"image_id": f"im{i}", "question": "is the cup near the bowl", "answer": "yes"},
        ]
    (data / "qa.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    (data / "prepare_data.manifest.json").write_text("{}", encoding="utf-8")
    return data, imgs


@pytest.fixture
def setup(tmp_path, monkeypatch):
    import transformers

    # the first from-import of these names re-resolves them on the lazy module, so do it before patching
    from transformers import BlipForQuestionAnswering as blip_cls
    from transformers import BlipProcessor  # noqa: F401

    monkeypatch.setattr(blip_cls, "from_pretrained", classmethod(lambda cls, *a, **k: tiny_model()))
    monkeypatch.setattr(BlipProcessor, "from_pretrained", classmethod(lambda cls, *a, **k: FakeProcessor()))
    monkeypatch.setenv("SPATIAL_DATA_ROOT", str(tmp_path / "root"))
    cfgmod.get_settings.cache_clear()
    cfg = tmp_path / "c.yaml"
    cfg.write_text(CONFIG, encoding="utf-8")
    data, imgs = make_data(tmp_path)
    yield tmp_path, cfg, data, imgs
    cfgmod.get_settings.cache_clear()


def train_args(cfg, data, imgs, out, *extra):
    return ["--config", str(cfg), "train", "--data", str(data), "--images", str(imgs), "--out", str(out), *extra]


def test_resume_through_the_cli_continues_and_does_not_raise(setup):
    tmp, cfg, data, imgs = setup
    out = tmp / "run"
    assert main(train_args(cfg, data, imgs, out, "--max-steps", "2")) == 0
    assert (out / "resume.pt").exists()
    assert json.loads((out / "metrics.json").read_text())["steps"] == 2
    assert main(train_args(cfg, data, imgs, out, "--resume")) == 0
    m = json.loads((out / "metrics.json").read_text())
    assert m["steps"] == 3 and m["epochs_done"] == 1
    assert m["loss_version"] == 2 and "full_config_sha256" in m and "git_commit" in m
    assert m["truncation_check"]["q_over_cap"] == 0


def test_addon_folders_need_the_list_of_exactly_that_addon_manifest(setup):
    from spvqa.data.near_dup import ADDON_AGAINST, BASE_TRAIN

    tmp, cfg, data, imgs = setup
    root = tmp / "root"
    rows = [{**json.loads(x), "split": "train"} for x in (data / "qa.jsonl").read_text(encoding="utf-8").splitlines()]
    (data / "qa.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    add = tmp / "add"
    add.mkdir()
    PIL_Image.new("RGB", (40, 40)).save(imgs / "add0.jpg")
    (add / "qa.jsonl").write_text(json.dumps({**rows[0], "image_id": "add0"}), encoding="utf-8")
    (add / "prepare_data.manifest.json").write_text("{}", encoding="utf-8")

    def manifest(name, ids):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        images = [{"image_id": i, "file_name": f"{i}.jpg"} for i in ids]
        path.write_text(json.dumps({"images": images}), encoding="utf-8")
        return path

    base = manifest(BASE_TRAIN, ["im0", "im1", "im2"])
    addon = manifest("work/addon.json", ["add0"])
    pilot = manifest("work/pilot.json", ["p0"])
    against = [
        {"sha256": hashlib.sha256(manifest(n, [f"h{i}"]).read_bytes()).hexdigest()} for i, n in enumerate(ADDON_AGAINST)
    ]

    def exclusions(name, source, compared):
        meta = {"version": "phash64-v1", "max_distance": 6, "n_images": {"train": 1}, "against": compared}
        meta["input_sha256"] = {"train": hashlib.sha256(source.read_bytes()).hexdigest()}
        (tmp / name).write_text(json.dumps({"meta": meta, "exclude": []}), encoding="utf-8")
        return ["--exclude-list", str(tmp / name)]

    args = train_args(cfg, data, imgs, tmp / "run", "--data", str(add), "--images", str(imgs), "--max-steps", "1")
    args += ["--train-subset", str(base), "--train-subset", str(addon)]
    for extra, message in (
        ([], "no --exclude-list was built from"),
        (exclusions("pilot.json", pilot, against), "no --exclude-list was built from"),
        (exclusions("short.json", addon, against[:-1]), "not compared against"),
    ):
        with pytest.raises(ValueError, match=message):
            main([*args, *extra])
    assert main([*args, *exclusions("full.json", addon, against)]) == 0
    assert len(json.loads((tmp / "run" / "metrics.json").read_text())["train_sources"]["data_manifest_sha256"]) == 2


def test_resume_refuses_a_changed_lr(setup):
    tmp, cfg, data, imgs = setup
    out = tmp / "run"
    assert main(train_args(cfg, data, imgs, out, "--max-steps", "1")) == 0
    with pytest.raises(RuntimeError, match="different config"):
        main(train_args(cfg, data, imgs, out, "--resume", "--set", "lr=0.5"))


def mirrorable_data(data, imgs):
    """Rewrites the fixture QA with the real left/right templates (the mirror raises on any other left/right text)."""
    rows = []
    for i in range(3):
        rows += [
            {"image_id": f"im{i}", "question": "Is the cup to the left of the bowl?", "answer": "Yes."},
            {"image_id": f"im{i}", "question": "Where is the cup?", "answer": "To the right of the bowl."},
        ]
    (data / "qa.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return data, imgs


def spy_pixels(monkeypatch):
    from spvqa.training import data as data_mod

    calls = []
    real = data_mod._load_pixels

    def spy(proc, images_dir, image_id, flip=False):
        calls.append((image_id, flip))
        return real(proc, images_dir, image_id, flip)

    monkeypatch.setattr(data_mod, "_load_pixels", spy)
    return calls


FLIP = ("--set", "augment={hflip_p: 0.5}", "--set", "epochs=2")


def test_flip_training_resumes_with_identical_flips_and_records_them(setup, monkeypatch):
    tmp, cfg, data, imgs = setup
    mirrorable_data(data, imgs)
    calls = spy_pixels(monkeypatch)
    assert main(train_args(cfg, data, imgs, tmp / "whole", *FLIP)) == 0
    whole, calls[:] = list(calls), []
    assert any(f for _, f in whole) and not all(f for _, f in whole)  # the flip is per image and epoch
    out = tmp / "run"
    assert main(train_args(cfg, data, imgs, out, *FLIP, "--max-steps", "4")) == 0  # stops inside epoch 2
    assert main(train_args(cfg, data, imgs, out, *FLIP, "--resume")) == 0
    assert calls == whole  # same images, same flips, same order across the resume
    m = json.loads((out / "metrics.json").read_text())
    assert m["augment"]["hflip_p"] == 0.5 and m["augment"]["mirror_version"] == 1
    # the resumed process only loaded the rest of epoch 1 (index 1), so only that epoch is counted in this metrics.json
    assert set(m["augment"]["flips_per_epoch"]) == {"1"} and m["epochs_done"] == 2
    assert "train_mirrored" in m["truncation_check"]


def test_changing_the_flip_probability_refuses_the_resume(setup):
    tmp, cfg, data, imgs = setup
    mirrorable_data(data, imgs)
    out = tmp / "run"
    assert main(train_args(cfg, data, imgs, out, "--set", "augment={hflip_p: 0.5}", "--max-steps", "1")) == 0
    with pytest.raises(RuntimeError, match="different config"):
        main(train_args(cfg, data, imgs, out, "--set", "augment={hflip_p: 0.25}", "--resume"))


def test_flip_probability_out_of_range_is_refused_before_loading_the_model(setup):
    tmp, cfg, data, imgs = setup
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        main(train_args(cfg, data, imgs, tmp / "run", "--set", "augment={hflip_p: 1.5}"))


def test_loss_version_is_part_of_the_resume_hash(monkeypatch):
    from spvqa.training import loss, run

    tcfg = {"lr": 1e-2, "epochs": 1}
    v2 = run.config_sha256(tcfg, 1, "m")
    monkeypatch.setattr(loss, "LOSS_VERSION", loss.LOSS_VERSION - 1)
    assert run.config_sha256(tcfg, 1, "m") != v2


def test_only_one_of_val_data_and_val_images_is_refused(setup):
    tmp, cfg, data, imgs = setup
    with pytest.raises(ValueError, match="both --val-data and --val-images"):
        main(train_args(cfg, data, imgs, tmp / "run", "--val-data", str(data)))
    with pytest.raises(ValueError, match="both --val-data and --val-images"):
        main(train_args(cfg, data, imgs, tmp / "run", "--val-images", str(imgs)))


def test_git_helpers_report_dirty_state_and_none_outside_git(tmp_path):
    import subprocess

    from spvqa.training import run

    assert run.git_commit(tmp_path) is None and run.git_dirty(tmp_path) is None
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(tmp_path)]
    subprocess.run([*git, "init", "-q"], check=True)
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    subprocess.run([*git, "add", "a.txt"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "x"], check=True)
    assert len(run.git_commit(tmp_path)) == 40 and run.git_dirty(tmp_path) is False
    (tmp_path / "a.txt").write_text("b", encoding="utf-8")
    assert run.git_dirty(tmp_path) is True


def test_val_over_the_token_cap_is_refused(setup):
    tmp, cfg, data, imgs = setup
    long_q = " ".join(["w"] * 40)
    val = tmp / "val"
    val.mkdir()
    (val / "qa.jsonl").write_text(
        json.dumps({"image_id": "im0", "question": long_q, "answer": "yes"}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="val"):
        main(train_args(cfg, data, imgs, tmp / "run", "--val-data", str(val), "--val-images", str(imgs)))
