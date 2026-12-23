"""Additional metrics (clause/item F1, set-EM, count MAE) and the guarantee that exact-match output is unchanged.
Pure Python, no torch, no data. Run: python -m pytest tests/test_metrics_extra.py

The golden file tests/golden/score_em.json pins the CURRENT score() output on a fixture (a recorded behaviour, not a
correctness proof); it is regenerated only on purpose, never by a test."""

import json
from pathlib import Path

import pytest

from spvqa.evaluation.metrics import (
    count_error,
    extra_metrics,
    items_of,
    score,
    set_f1,
    set_match,
    where_clauses_of,
)

GOLDEN = Path(__file__).parent / "golden" / "score_em.json"

ROWS = [
    ("a", "what_is_there", "What is there?", "A cup, 2 bowls.", "2 bowls, a cup."),
    ("a", "count_class", "How many cups are there?", "1.", "1."),
    ("a", "count_total", "How many objects are there?", "3.", "5."),
    (
        "a",
        "where",
        "Where is the cup?",
        "To the left of the bowl and above the plate.",
        "Above the plate and to the left of the bowl.",
    ),
    ("b", "where", "Where is the bowl?", "Below the cup.", "Above the cup."),
    ("b", "yes_no", "Is the cup above the bowl?", "Yes.", "yes"),
    ("b", "what_relation", "What is below the cup?", "A bowl.", "A plate."),
    ("b", "what_is_there", "What is there?", "A cup.", "A cup."),
]


def fixture():
    recs = [{"image_id": i, "type": t, "question": q, "answer": a} for i, t, q, a, _ in ROWS]
    return recs, [p for *_, p in ROWS]


def test_known_answers_for_clauses_and_items():
    assert where_clauses_of("To the left of the bowl and above the plate.") == [
        "to the left of the bowl",
        "above the plate",
    ]
    assert items_of("A cup, 2 bowls.") == ["a cup", "2 bowls"]
    assert where_clauses_of("") == [] and items_of(" . ") == []
    assert set_match(
        "where", "Above the plate and to the left of the bowl.", "To the left of the bowl and above the plate."
    )
    assert set_match("what_is_there", "2 bowls, a cup.", "A cup, 2 bowls.")
    assert not set_match("what_is_there", "a cup, a cup.", "A cup.")  # multiset: duplicates count
    assert set_match("where", "Above the cup and above the cup.", "Above the cup.")  # set: duplicates collapse


@pytest.mark.parametrize(
    ("kind", "pred", "gold", "want"),
    [
        ("where", "Above the cup.", "Above the cup.", 1.0),
        ("where", "Above the cup.", "Below the cup.", 0.0),
        ("where", "Above the cup and below the bowl.", "Above the cup.", pytest.approx(2 / 3)),  # p=1/2, r=1
        ("what_is_there", "A cup, a bowl, a fork.", "A cup, 2 bowls, a fork.", pytest.approx(2 / 3)),
        ("what_is_there", "", "A cup.", 0.0),
        ("what_is_there", "", "", 1.0),
    ],
)
def test_f1_known_answers(kind, pred, gold, want):
    assert set_f1(kind, pred, gold) == want


def test_count_error():
    assert count_error("3.", "5.") == 2 and count_error("2 cups", "2.") == 0
    assert count_error("many", "2.") is None


def test_extra_metrics_known_answers():
    recs, preds = fixture()
    m = extra_metrics(recs, preds)
    assert set(m) == {"what_is_there", "count_class", "count_total", "where"}
    assert m["what_is_there"] == {"n": 2, "em": 0.5, "set_em": 1.0, "f1": 1.0}
    w = m["where"]
    assert (w["n"], w["em"], w["set_em"]) == (2, 0.0, 0.5) and w["f1"] == pytest.approx(0.5)
    assert m["count_total"] == {"n": 1, "mae": 2.0, "n_unparsable": 0}
    assert m["count_class"]["mae"] == 0.0


def test_unparsable_count_is_reported_not_averaged():
    recs = [{"image_id": "a", "type": "count_total", "question": "q", "answer": "3."}] * 2
    assert extra_metrics(recs, ["x", "5."])["count_total"] == {"n": 2, "mae": 2.0, "n_unparsable": 1}


def test_exact_match_output_is_byte_identical_to_the_golden():
    recs, preds = fixture()
    got = json.dumps(score(recs, preds, n_boot=50, seed=1), indent=1, sort_keys=True)
    assert got == GOLDEN.read_text(encoding="utf-8").rstrip("\n"), (
        "score() output drifted from tests/golden/score_em.json"
    )
