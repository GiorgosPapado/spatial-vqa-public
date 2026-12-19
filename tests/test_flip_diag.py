"""flip-diag: schema of flip_diag.json on a tiny random BLIP, and the val-only guards. CPU, no downloads.
Run: python -m pytest tests/test_flip_diag.py"""

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
PIL_Image = pytest.importorskip("PIL.Image")

from spvqa.cli import main  # noqa: E402
from test_train_cli import FakeProcessor, FakeTokenizer  # noqa: E402
from tiny_blip import tiny_model  # noqa: E402

REL = ["to the left of", "to the right of", "above", "below", "in front of", "behind"]


class DecTokenizer(FakeTokenizer):
    def batch_decode(self, gen, skip_special_tokens=True):
        return ["yes" if row.sum().item() % 2 else "no" for row in gen]


class Proc(FakeProcessor):
    tokenizer = DecTokenizer()


@pytest.fixture
def env(tmp_path, monkeypatch):
    from transformers import BlipForQuestionAnswering, BlipProcessor

    monkeypatch.setattr(BlipForQuestionAnswering, "from_pretrained", classmethod(lambda cls, *a, **k: tiny_model()))
    monkeypatch.setattr(BlipProcessor, "from_pretrained", classmethod(lambda cls, *a, **k: Proc()))
    imgs, data, ck = tmp_path / "imgs", tmp_path / "val", tmp_path / "ck"
    for d in (imgs, data, ck):
        d.mkdir()
    rows = []
    for i in range(4):
        PIL_Image.new("RGB", (40, 40)).save(imgs / f"v{i}.jpg")
        for rel in REL:
            for ans in ("Yes.", "No."):
                rows.append(
                    {
                        "image_id": f"v{i}",
                        "type": "yes_no",
                        "split": "val",
                        "answer": ans,
                        "question": f"Is the cup {rel} the bowl?",
                    }
                )
        rows.append(
            {
                "image_id": f"v{i}",
                "type": "count_total",
                "question": "How many objects are there?",
                "answer": "2.",
                "split": "val",
            }
        )
    (data / "qa.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    manifest = tmp_path / "test_manifest.json"
    manifest.write_text(json.dumps({"images": [{"image_id": 9, "file_name": "t9.jpg"}]}), encoding="utf-8")
    return {"tmp": tmp_path, "imgs": imgs, "data": data, "ck": ck, "manifest": manifest}


def args(env, out, *extra):
    if "--test-manifest" not in extra:
        extra = (*extra, "--test-manifest", str(env["manifest"]))
    return [
        "flip-diag",
        "--checkpoint",
        str(env["ck"]),
        "--data",
        str(env["data"]),
        "--images",
        str(env["imgs"]),
        "--out",
        str(out),
        "--device",
        "cpu",
        "--n-per-relation",
        "3",
        *extra,
    ]


def test_flip_diag_writes_the_schema(env, capsys):
    out = env["tmp"] / "diag"
    assert main(args(env, out)) == 0
    rep = json.loads((out / "flip_diag.json").read_text(encoding="utf-8"))
    assert {k: rep[k] for k in ("split", "seed", "n_per_relation")} == {"split": "val", "seed": 42, "n_per_relation": 3}
    assert rep["checkpoint"] == str(env["ck"])
    assert list(rep["relations"]) == REL
    keys = {
        "n",
        "acc_original",
        "acc_flipped_vs_expected",
        "answer_changed_on_flip",
        "expected_change",
        "frac_yes_original",
        "frac_yes_flipped",
    }
    for rel, s in rep["relations"].items():
        assert set(s) == keys and s["n"] == 3, rel
        assert all(0.0 <= v <= 1.0 for k, v in s.items() if k != "n")
        assert s["expected_change"] == (1.0 if "left" in rel or "right" in rel else 0.0)
    assert not list(out.glob("flipped_*")), "temporary mirrored images must be removed"
    assert "to the left of" in capsys.readouterr().out


def test_flip_diag_is_seeded(env):
    a, b = env["tmp"] / "a", env["tmp"] / "b"
    assert main(args(env, a)) == 0 and main(args(env, b)) == 0
    assert (a / "flip_diag.json").read_text(encoding="utf-8") == (b / "flip_diag.json").read_text(encoding="utf-8")


def test_test_split_is_refused(env):
    out = env["tmp"] / "diag"
    with pytest.raises(PermissionError, match="val split only"):
        main(args(env, out, "--split", "test"))
    assert not (out / "flip_diag.json").exists()


def test_rows_labelled_test_are_refused(env):
    qa = env["data"] / "qa.jsonl"
    qa.write_text(qa.read_text(encoding="utf-8").replace('"val"', '"test"'), encoding="utf-8")
    with pytest.raises(PermissionError, match="val only"):
        main(args(env, env["tmp"] / "diag"))


def test_rows_without_a_split_field_are_refused(env):
    qa = env["data"] / "qa.jsonl"
    rows = [json.loads(line) for line in qa.read_text(encoding="utf-8").splitlines()]
    rows[0].pop("split")
    rows[1]["split"] = None
    qa.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    out = env["tmp"] / "diag"
    with pytest.raises(PermissionError, match="not 'val'"):
        main(args(env, out))
    assert not (out / "flip_diag.json").exists()


def test_test_manifest_is_required(env):
    argv = args(env, env["tmp"] / "diag")
    i = argv.index("--test-manifest")
    with pytest.raises(SystemExit):
        main(argv[:i] + argv[i + 2 :])


def test_images_in_a_test_manifest_are_refused(env):
    manifest = env["tmp"] / "test_manifest.json"
    manifest.write_text(json.dumps({"images": [{"image_id": 1, "file_name": "v2.jpg"}]}), encoding="utf-8")
    with pytest.raises(PermissionError, match="test manifest"):
        main(args(env, env["tmp"] / "diag", "--test-manifest", str(manifest)))
