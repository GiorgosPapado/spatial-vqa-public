"""Row-level split enforcement and the test-scored guard (review fixes). Reuses the tiny-BLIP evaluate fixture."""

import json
import zlib

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from spvqa.cli import main  # noqa: E402
from spvqa.evaluation.run import check_disjoint  # noqa: E402
from test_evaluation import env, ev_args  # noqa: E402, F401


def rows(ids, split="val"):
    return [{"image_id": i, "split": split, "type": "yes_no", "question": "q", "answer": "a"} for i in ids]


def manifest(path, names):
    path.write_text(json.dumps({"images": [{"image_id": zlib.crc32(i.encode()), "file_name": f"{i}.jpg"} for i in names]}))
    return path


def test_val_rows_listed_in_the_test_manifest_fail_even_when_manifests_are_disjoint(tmp_path):
    ms = {"val": manifest(tmp_path / "v.json", ["v0", "v1"]), "test": manifest(tmp_path / "t.json", ["x0"])}
    ok = check_disjoint({"train": rows(["t0"], "train"), "val": rows(["v0"])}, ms)
    assert "rows:val" in ok
    with pytest.raises(AssertionError, match="listed in the test manifest"):
        check_disjoint({"val": rows(["v0", "x0"])}, ms)


def test_rows_outside_their_own_manifest_and_missing_split_labels_fail(tmp_path):
    ms = {"val": manifest(tmp_path / "v.json", ["v0"])}
    with pytest.raises(AssertionError, match="not in the val manifest"):
        check_disjoint({"val": rows(["v0", "zz"])}, ms)
    unlabeled = [{k: v for k, v in r.items() if k != "split"} for r in rows(["v0"])]
    with pytest.raises(ValueError, match="needs split"):
        check_disjoint({"val": unlabeled}, ms)
    assert check_disjoint({"val": unlabeled}, {}) == ["qa_image_ids"]  # no manifests: nothing to label against


def test_train_rows_in_the_val_manifest_fail(tmp_path):
    ms = {"train": manifest(tmp_path / "a.json", ["t0"]), "val": manifest(tmp_path / "v.json", ["v0"])}
    with pytest.raises(AssertionError, match="train qa rows contain 1 images listed in the val manifest"):
        check_disjoint({"train": rows(["t0", "v0"], "train")}, ms)


def test_evaluate_fails_on_val_qa_rows_that_are_test_images(env):  # noqa: F811
    path = env["val"] / "qa.jsonl"
    extra = rows(["x0"])
    path.write_text(path.read_text(encoding="utf-8") + "\n" + "\n".join(json.dumps(r) for r in extra), encoding="utf-8")
    with pytest.raises(AssertionError, match="test manifest|not in the val manifest"):
        main(ev_args(env, "val", env["tmp"] / "run"))


def test_test_split_requires_the_test_manifest(env):  # noqa: F811
    args = ev_args(env, "test", env["tmp"] / "run", "--split", "test", "--allow-test")
    i = args.index("--test-manifest")
    del args[i : i + 2]
    with pytest.raises(ValueError, match="requires --test-manifest"):
        main(args)


def test_limit_with_test_split_is_refused_and_consumes_nothing(env):  # noqa: F811
    with pytest.raises(ValueError, match="--limit"):
        main(ev_args(env, "test", env["tmp"] / "run", "--split", "test", "--allow-test", "--limit", "2"))
    assert not list(env["tmp"].glob("test_scored_*.json"))
    assert main(ev_args(env, "test", env["tmp"] / "run", "--split", "test", "--allow-test")) == 0


def test_a_new_out_dir_does_not_reset_the_test_marker(env):  # noqa: F811
    assert main(ev_args(env, "test", env["tmp"] / "run1", "--split", "test", "--allow-test")) == 0
    with pytest.raises(PermissionError, match="already scored"):
        main(ev_args(env, "test", env["tmp"] / "run2", "--split", "test", "--allow-test"))


def test_generate_refuses_a_question_longer_than_q_cap(env):  # noqa: F811
    from pathlib import Path

    from spvqa.evaluation.generate import generate_answers
    from test_evaluation import Proc

    with pytest.raises(ValueError, match="exceed q_cap=3"):
        generate_answers(None, Proc(), [(Path("x.jpg"), "one two three four")], "cpu", q_cap=3)
