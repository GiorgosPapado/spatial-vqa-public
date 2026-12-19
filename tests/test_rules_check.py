"""rules-check: parity of the inference rules with the stored labels, coverage, and the val-only guards.
Pure Python over synthetic scenes (no torch, no models). Run: python -m pytest tests/test_rules_check.py"""

import json
import sys

import pytest

from qa_scenes import fixed_scenes, random_scene
from spvqa.cli import main
from spvqa.data.qa import build_qa
from spvqa.data.relations import RULES_VERSION, scene_to_dict
from spvqa.evaluation.rules_check import COVERAGE_KEYS, NOTE, rules_check


@pytest.fixture
def env(tmp_path):
    data = tmp_path / "val"
    (data / "meta").mkdir(parents=True)
    scenes = fixed_scenes() + [random_scene(s, labels=("cup", "bowl", "knife", "person")) for s in range(40)]
    rows = []
    for i, scene in enumerate(scenes):
        image_id = f"v{i}"
        meta = scene_to_dict(scene)
        meta["image_id"] = image_id
        (data / "meta" / f"{image_id}.json").write_text(json.dumps(meta), encoding="utf-8")
        rows += [dict(r, split="val") for r in build_qa(scene, image_id, 42)]
    (data / "qa.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    manifest = tmp_path / "test_manifest.json"
    manifest.write_text(json.dumps({"images": [{"image_id": 9, "file_name": "t9.jpg"}]}), encoding="utf-8")
    return {"tmp": tmp_path, "data": data, "manifest": manifest, "rows": rows}


def run(env, out, **kw):
    return rules_check(data_dir=env["data"], out_dir=out, test_manifest=env["manifest"], **kw)


def test_fixture_parity_is_one_and_the_report_has_its_keys(env):
    out = env["tmp"] / "rc"
    rep = run(env, out)
    assert rep["note"] == NOTE == "agreement with rule labels, not accuracy"
    assert rep["rules_version"] == RULES_VERSION and rep["split"] == "val"
    assert len(rep["pipeline_config_sha256"]) == 64
    assert rep["parity"]["n_rule_routed"] > 0, "the fixture must contain rule-routed rows"
    assert rep["parity"]["parity"] == 1.0 and rep["parity"]["mismatches"] == []
    assert set(rep) >= {"route_counts_by_type", "rounding_sensitivity", "coverage_left_right_yes_no", "parity"}
    by_type = rep["route_counts_by_type"]
    assert by_type["where"].get("rules", 0) > 0 and by_type["count_total"] == {"model": by_type["count_total"]["model"]}
    cov = rep["coverage_left_right_yes_no"]
    assert cov["n_questions"] == sum(cov["counts"].values()) > 0
    assert set(cov["shares"]) == set(COVERAGE_KEYS) | {"other"}
    assert cov["counts"]["other"] == 0 and cov["shares"]["other"] == 0
    assert abs(sum(cov["shares"].values()) - 1.0) < 1e-9
    assert rep["rounding_sensitivity"]["n_scenes"] == rep["n_images"] > 0  # images without qa rows are not scanned
    assert rep["rounding_sensitivity"]["n_images_scanned"] == rep["n_images"]
    assert rep["rounding_sensitivity"]["n_images_missing_meta"] == 0
    assert rep["parity"]["vacuous"] is False and rep["warnings"] == []
    assert json.loads((out / "rules_check.json").read_text(encoding="utf-8")) == rep


def test_a_wrong_answer_lowers_parity(env):
    qa = env["data"] / "qa.jsonl"
    rows = [json.loads(line) for line in qa.read_text(encoding="utf-8").splitlines()]
    target = next(
        r for r in rows if r["type"] == "yes_no" and ("left of" in r["question"] or "right of" in r["question"])
    )
    target["answer"] = "No." if target["answer"] == "Yes." else "Yes."
    qa.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    rep = run(env, env["tmp"] / "rc")
    assert rep["parity"]["parity"] < 1.0
    assert rep["parity"]["mismatches"][0]["question"] == target["question"]


def test_a_missing_meta_file_counts_against_parity(env):
    (env["data"] / "meta" / "v0.json").unlink()
    rep = run(env, env["tmp"] / "rc")
    assert rep["parity"]["n_missing_meta"] > 0
    assert rep["parity"]["parity"] < 1.0
    rs = rep["rounding_sensitivity"]
    assert rs["n_images_missing_meta"] == 1 and rs["n_images_scanned"] == rep["n_images"] - 1


def argv_for(env, out):
    return ["rules-check", "--data", str(env["data"]), "--out", str(out), "--test-manifest", str(env["manifest"])]


def test_cli_exits_nonzero_when_a_meta_file_is_missing(env, capsys):
    (env["data"] / "meta" / "v0.json").unlink()
    assert main(argv_for(env, env["tmp"] / "rc")) == 2
    assert "no meta file" in capsys.readouterr().err


def test_rules_route_off_is_vacuous(env):
    rep = run(env, env["tmp"] / "rc", cfg={"infer": {"rules_route": "off"}})
    assert rep["parity"]["n_rule_routed"] == 0 and rep["parity"]["vacuous"] is True
    assert rep["parity"]["parity"] is None


def test_cli_exits_nonzero_on_empty_qa(env, capsys):
    (env["data"] / "qa.jsonl").write_text("", encoding="utf-8")
    assert main(argv_for(env, env["tmp"] / "rc")) == 2
    captured = capsys.readouterr()
    assert "vacuous" in captured.err
    assert json.loads(captured.out.strip().splitlines()[-1])["parity"]["vacuous"] is True
    assert json.loads((env["tmp"] / "rc" / "rules_check.json").read_text(encoding="utf-8"))["parity"]["vacuous"]


def test_manifest_config_hash_mismatch_warns(env, capsys):
    manifest = env["data"] / "prepare_data.manifest.json"
    manifest.write_text(json.dumps({"config_sha256": "0" * 64}), encoding="utf-8")
    rep = run(env, env["tmp"] / "rc")
    assert len(rep["warnings"]) == 1 and "differs from the labels manifest" in rep["warnings"][0]
    assert main(argv_for(env, env["tmp"] / "rc2")) == 0  # a warning does not fail the run
    assert "differs from the labels manifest" in capsys.readouterr().err
    manifest.write_text(json.dumps({"config_sha256": rep["pipeline_config_sha256"]}), encoding="utf-8")
    assert run(env, env["tmp"] / "rc3")["warnings"] == []


def test_messages_name_the_command(env):
    with pytest.raises(PermissionError, match="rules-check runs on the val split only"):
        run(env, env["tmp"] / "rc", split="test")
    qa = env["data"] / "qa.jsonl"
    qa.write_text(qa.read_text(encoding="utf-8").replace('"val"', '"test"'), encoding="utf-8")
    with pytest.raises(PermissionError, match="rules-check refuses qa rows"):
        run(env, env["tmp"] / "rc")


def test_a_row_without_a_split_key_is_refused(env):
    qa = env["data"] / "qa.jsonl"
    rows = [json.loads(line) for line in qa.read_text(encoding="utf-8").splitlines()]
    del rows[0]["split"]
    qa.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    with pytest.raises(PermissionError, match="rules-check refuses qa rows.*None"):
        run(env, env["tmp"] / "rc")


def test_images_in_test_manifest_message_names_the_command(env):
    env["manifest"].write_text(json.dumps({"images": [{"image_id": 1, "file_name": "v2.jpg"}]}), encoding="utf-8")
    with pytest.raises(PermissionError, match="rules-check refuses 1 images"):
        run(env, env["tmp"] / "rc")


def test_test_split_is_refused(env):
    out = env["tmp"] / "rc"
    with pytest.raises(PermissionError, match="val split only"):
        run(env, out, split="test")
    assert not (out / "rules_check.json").exists()


def test_rows_labelled_test_are_refused(env):
    qa = env["data"] / "qa.jsonl"
    qa.write_text(qa.read_text(encoding="utf-8").replace('"val"', '"test"'), encoding="utf-8")
    with pytest.raises(PermissionError, match="val only"):
        run(env, env["tmp"] / "rc")


def test_images_in_a_test_manifest_are_refused(env):
    env["manifest"].write_text(json.dumps({"images": [{"image_id": 1, "file_name": "v2.jpg"}]}), encoding="utf-8")
    out = env["tmp"] / "rc"
    with pytest.raises(PermissionError, match="test manifest"):
        run(env, out)
    assert not (out / "rules_check.json").exists()


def test_cli_prints_a_summary_and_exits_zero_on_full_parity(env, capsys):
    out = env["tmp"] / "rc"
    argv = ["rules-check", "--data", str(env["data"]), "--out", str(out), "--test-manifest", str(env["manifest"])]
    assert main(argv) == 0
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["note"] == NOTE and summary["parity"]["parity"] == 1.0
    assert (out / "rules_check.json").is_file()


def test_no_torch_in_a_fresh_interpreter():
    import subprocess

    code = "import sys, spvqa.evaluation.rules_check; sys.exit(1 if 'torch' in sys.modules else 0)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
