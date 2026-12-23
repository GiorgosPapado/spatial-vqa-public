"""analyse: val-only headroom report (order-only errors, left/right share, yield, hybrid split) and its guards.
Pure Python over synthetic scenes, no torch, no model. Run: python -m pytest tests/test_analysis.py"""

import csv
import json
import subprocess
import sys

import pytest

from qa_scenes import fixed_scenes, random_scene
from spvqa.cli import main
from spvqa.data.qa import build_qa
from spvqa.evaluation.analysis import NOTE, analyse, write_report


def _scramble(row):
    """Same content, other order: reverse where clauses / what_is_there items."""
    a = row["answer"].rstrip(".")
    sep = " and " if row["type"] == "where" else ", "
    parts = a.split(sep)
    return sep.join(reversed(parts)).capitalize() + "." if len(parts) > 1 else row["answer"]


@pytest.fixture
def env(tmp_path):
    data = tmp_path / "val"
    data.mkdir()
    scenes = fixed_scenes() + [random_scene(s, labels=("cup", "bowl", "knife", "person")) for s in range(40)]
    rows, index = [], []
    for i, scene in enumerate(scenes):
        image_id = f"v{i}"
        qa = [dict(r, split="val") for r in build_qa(scene, image_id, 42)]
        rows += qa
        index.append(
            [
                image_id,
                scene.n_detected,
                scene.n_eligible,
                scene.n_used,
                len(scene.relations),
                0,
                int(scene.solo),
                int(scene.complete),
                len(qa),
            ]
        )
    (data / "qa.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    with (data / "meta_index.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow("image_id,n_detected,n_eligible,n_used,n_relations,n_stacks,solo,complete,n_samples".split(","))
        w.writerows(index)
    preds = [_scramble(r) if r["type"] in ("where", "what_is_there") else r["answer"] for r in rows]
    pred_file = tmp_path / "predictions_val.jsonl"
    pred_file.write_text(
        "\n".join(
            json.dumps(
                {
                    "image_id": r["image_id"],
                    "type": r["type"],
                    "question": r["question"],
                    "gold": r["answer"],
                    "pred": p,
                }
            )
            for r, p in zip(rows, preds)
        ),
        encoding="utf-8",
    )
    manifest = tmp_path / "test_manifest.json"
    manifest.write_text(json.dumps({"images": [{"image_id": 9, "file_name": "t9.jpg"}]}), encoding="utf-8")
    return {"tmp": tmp_path, "data": data, "preds": pred_file, "manifest": manifest, "rows": rows}


def run(env, **kw):
    return analyse(data_dir=env["data"], predictions=env["preds"], test_manifest=env["manifest"], n_boot=20, **kw)


def test_report_values_on_the_fixture(env):
    rep = run(env)
    assert rep["note"] == NOTE and rep["n_rows"] == len(env["rows"])
    multi = [r for r in env["rows"] if r["type"] in ("where", "what_is_there") and _scramble(r) != r["answer"]]
    o = rep["order_only"]
    assert o["n_order_only"] == len(multi) > 0, "every scrambled multi-part answer is an order-only error"
    n_rows = sum(r["type"] in ("where", "what_is_there") for r in env["rows"])
    assert o["n_rows"] == n_rows and o["share_of_rows"] == pytest.approx(len(multi) / n_rows)
    assert o["gate_passes"] is (o["share_of_rows"] >= 0.05)
    assert rep["em"]["per_type"]["yes_no"]["em"] == 1.0 and rep["em"]["per_type"]["where"]["em"] < 1.0
    assert rep["additional_metrics"]["where"]["set_em"] == 1.0 and rep["additional_metrics"]["where"]["f1"] == 1.0
    lr = rep["where_left_right"]
    n_lr = sum(r["type"] == "where" and ("left of" in r["answer"] or "right of" in r["answer"]) for r in env["rows"])
    assert lr["with_left_right"]["n"] == n_lr
    assert rep["hybrid"]["per_type"]["where"]["rules"]["n"] > 0
    assert rep["hybrid"]["n_rule_routed"] > 0
    y = rep["yield"]
    assert y["n_images"] == 46 and sum(c["n"] for c in y["categories"].values()) == 46
    assert sum(c["with_pairs"] for c in y["categories"].values()) == rep["n_images"]


def test_report_is_written_with_measured_wording(env):
    path = write_report(run(env), env["tmp"] / "out", today="2030-01-02")
    assert path.name == "headroom-val-2030-01-02.md"
    text = path.read_text(encoding="utf-8")
    assert "agreement with rule labels, not accuracy" in text and "by construction" in text
    assert "Exact match stays the headline" in text and "Gate (>= 0.05)" in text
    assert "| MAE | n_unparsable |" in text
    assert "Code commit" in text and "`predictions_val.jsonl` | `" in text
    assert str(env["tmp"]) not in text and env["tmp"].as_posix() not in text, "no host paths in the report"


def test_test_split_is_refused(env):
    with pytest.raises(PermissionError, match="analyse runs on the val split only"):
        run(env, split="test")


def test_rows_not_labelled_val_are_refused(env):
    qa = env["data"] / "qa.jsonl"
    qa.write_text(qa.read_text(encoding="utf-8").replace('"val"', '"test"'), encoding="utf-8")
    with pytest.raises(PermissionError, match="analyse refuses qa rows"):
        run(env)


def test_images_in_the_test_manifest_are_refused(env):
    env["manifest"].write_text(json.dumps({"images": [{"image_id": 1, "file_name": "v2.jpg"}]}), encoding="utf-8")
    with pytest.raises(PermissionError, match="analyse refuses 1 images"):
        run(env)


def test_meta_index_images_in_the_test_manifest_are_refused(env):
    with_rows = {r["image_id"] for r in env["rows"]}
    no_rows = next(i for i in (f"v{k}" for k in range(46)) if i not in with_rows)  # only meta_index lists it
    env["manifest"].write_text(
        json.dumps({"images": [{"image_id": 1, "file_name": f"{no_rows}.jpg"}]}), encoding="utf-8"
    )
    with pytest.raises(PermissionError, match="meta images"):
        run(env)


def test_predictions_from_another_label_set_fail_loudly(env):
    lines = env["preds"].read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    first["gold"] = "Something else."
    env["preds"].write_text("\n".join([json.dumps(first), *lines[1:]]), encoding="utf-8")
    with pytest.raises(ValueError, match="gold differs"):
        run(env)
    env["preds"].write_text("\n".join(lines[1:]), encoding="utf-8")
    with pytest.raises(ValueError, match="no prediction"):
        run(env)


def test_cli_writes_the_report_and_prints_the_gate(env, capsys):
    out = env["tmp"] / "docs"
    argv = [
        "analyse",
        "--data",
        str(env["data"]),
        "--predictions",
        str(env["preds"]),
        "--test-manifest",
        str(env["manifest"]),
        "--out",
        str(out),
    ]
    assert main(argv) == 0
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["note"] == NOTE and "gate_passes" in summary["order_only"]
    assert len(list(out.glob("headroom-val-*.md"))) == 1


def test_no_torch_in_a_fresh_interpreter():
    code = "import sys, spvqa.evaluation.analysis; sys.exit(1 if 'torch' in sys.modules else 0)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
