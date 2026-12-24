"""The README chart reads its numbers from the committed reports, and the README states the same ones."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("plot_results", ROOT / "scripts" / "plot_results.py")
plot = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(plot)


def test_numbers_are_read_from_the_reports_and_match_the_readme():
    test = plot.read_test(plot.RESULTS.read_text(encoding="utf-8"))
    assert test == {"model": 0.525, "ci": (0.508, 0.541), "majority": 0.295, "question_only": 0.318}
    val = plot.read_val(plot.DIAGNOSIS.read_text(encoding="utf-8"))
    assert val["above"] == {"model": (0.958, 0.94, 0.98), "prior": (0.765, 0.71, 0.81)}
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for number in (test["model"], *test["ci"], test["question_only"], test["majority"]):
        assert f"{number:.3f}" in readme
    for rel in plot.RELATIONS:
        name = "in front" if rel == "front" else rel
        assert f"| {name} | {val[rel]['model'][0]:.3f} | {val[rel]['prior'][0]:.3f} |" in readme


def test_a_missing_number_is_an_error():
    with pytest.raises(ValueError, match="test result"):
        plot.read_test("no numbers here")
