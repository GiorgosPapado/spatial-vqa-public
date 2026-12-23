"""scripts/aggregate_seeds.py on synthetic evaluate outputs (tmp folders only)."""

import importlib.util
import json
from pathlib import Path

import pytest

from spvqa.evaluation import metrics

_spec = importlib.util.spec_from_file_location(
    "aggregate_seeds", Path(__file__).parents[1] / "scripts" / "aggregate_seeds.py"
)
agg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(agg)

QUESTIONS = [
    ("yes_no", "Is the cup to the left of the bowl?", "yes."),
    ("yes_no", "Is the cup above the bowl?", "no."),
    ("what_relation", "What is to the right of the cup?", "a bowl."),
    ("what_relation", "What is above the cup?", "a bowl."),
    ("where", "Where is the cup?", "above the bowl and behind the fork."),
    ("what_is_there", "What is there?", "a cup, a bowl."),
    ("count_total", "How many objects are there?", "3."),
]
ROWS = [
    {"image_id": f"img{i}", "type": t, "question": q, "answer": a, "complete": True}
    for i in range(6)
    for t, q, a in QUESTIONS
]


def _preds(k):
    """Seed k is wrong on every (k + 2)-th row; one count answer of seed 0 has no number."""
    preds = ["zzz" if i % (k + 2) == 0 else r["answer"] for i, r in enumerate(ROWS)]
    if k == 0:
        preds[6] = "many"
    return preds


def _write(root, k, rows=ROWS, preds=None, split="val"):
    preds = preds or _preds(k)
    folder = root / f"run{k}-checkpoint_best"
    folder.mkdir(parents=True)
    result = {
        "split": split,
        "checkpoint": f"runs/run{k}/checkpoint_best",
        "n_pairs": len(rows),
        "model": metrics.score_by_completeness(rows, preds, 200, 42),
    }
    (folder / "eval.json").write_text(json.dumps(result), encoding="utf-8")
    lines = [
        json.dumps(
            {"image_id": r["image_id"], "type": r["type"], "question": r["question"], "gold": r["answer"], "pred": p}
        )
        for r, p in zip(rows, preds)
    ]
    (folder / f"predictions_{split}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return folder


def test_primary_is_the_mean_of_the_seeds_and_secondaries_are_means(tmp_path):
    folders = [_write(tmp_path, k) for k in range(3)]
    out = agg.aggregate(folders, "val", n_boot=200)
    scores = [metrics.score(ROWS, _preds(k), n_boot=0) for k in range(3)]
    extras = [metrics.extra_metrics(ROWS, _preds(k)) for k in range(3)]
    macros = [s["macro"]["em"] for s in scores]
    assert [s["macro_em"] for s in out["primary"]["per_seed"]] == pytest.approx(macros)
    assert out["primary"]["macro_em_mean"] == pytest.approx(sum(macros) / 3)
    lo, hi = out["primary"]["ci95"]
    assert lo <= out["primary"]["macro_em_mean"] <= hi
    mean = out["mean_over_seeds"]
    assert mean["micro"] == pytest.approx(sum(s["micro"]["em"] for s in scores) / 3)
    assert mean["per_relation"]["yes_no:left"]["em"] == pytest.approx(
        sum(s["per_relation"]["yes_no:left"]["em"] for s in scores) / 3
    )
    assert mean["clause_f1"] == pytest.approx(sum(e["where"]["f1"] for e in extras) / 3)
    assert mean["item_f1"] == pytest.approx(sum(e["what_is_there"]["f1"] for e in extras) / 3)
    assert mean["count"]["count_total"]["n_unparsable_per_seed"] == [e["count_total"]["n_unparsable"] for e in extras]


def test_wording_b_counts_left_right_and_where_and_scores_the_rest(tmp_path):
    folders = [_write(tmp_path, k) for k in range(2)]
    b = agg.aggregate(folders, "val", n_boot=0)["wording_b"]
    assert (b["N"], b["K"], b["n_remaining"]) == (42, 18, 24)  # per image: yes_no left, what_relation right, where
    assert b["P"] == pytest.approx(18 / 42)
    rest = [i for i, r in enumerate(ROWS) if i % 7 not in (0, 2, 4)]
    scores = [metrics.score([ROWS[i] for i in rest], [_preds(k)[i] for i in rest], n_boot=0) for k in range(2)]
    assert b["Z_macro"] == pytest.approx(sum(s["macro"]["em"] for s in scores) / 2)
    assert b["Z_micro"] == pytest.approx(sum(s["micro"]["em"] for s in scores) / 2)
    assert "where" not in b["Z_types"]


def test_ci_of_one_seed_equals_the_one_of_evaluate_and_identical_seeds_do_not_narrow_it(tmp_path):
    one = _write(tmp_path, 1)
    written = json.loads((one / "eval.json").read_text(encoding="utf-8"))["model"]["all"]["macro"]["ci95"]
    assert agg.aggregate([one], "val", n_boot=200)["primary"]["ci95"] == written
    twin = _write(tmp_path, 2, preds=_preds(1))  # images are resampled once per draw, not once per seed
    assert agg.aggregate([one, twin], "val", n_boot=200)["primary"]["ci95"] == pytest.approx(written)


@pytest.mark.parametrize("rows", [ROWS[:-1], ROWS[:-1] + [{**ROWS[-1], "answer": "4."}]])
def test_different_row_sets_fail(tmp_path, rows):
    folders = [_write(tmp_path, 0), _write(tmp_path, 1, rows=rows, preds=_preds(1)[: len(rows)])]
    with pytest.raises(ValueError, match="same row set"):
        agg.aggregate(folders, "val")


def test_macro_that_differs_from_eval_json_fails(tmp_path):
    folder = _write(tmp_path, 0)
    path = folder / "eval.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    result["model"]["all"]["macro"]["em"] += 0.001
    path.write_text(json.dumps(result), encoding="utf-8")
    with pytest.raises(ValueError, match="recomputed macro"):
        agg.aggregate([folder], "val")


def test_cli_writes_and_prints_aggregates_only(tmp_path, capsys):
    folders = [str(_write(tmp_path, k)) for k in range(3)]
    agg.main([*folders, "--split", "val", "--n-boot", "50"])
    text = (tmp_path / "aggregate_val.json").read_text(encoding="utf-8") + capsys.readouterr().out
    for row in ROWS:
        assert row["question"] not in text and row["answer"] not in text and row["image_id"] not in text
    assert "zzz" not in text
