"""Draw the README chart from the numbers in the committed evaluation reports (nothing is typed in here).

    pip install matplotlib
    python scripts/plot_results.py

Left panel: test v2, from results-2026-12-23.md. Right panel: validation, from recovery-diagnosis-2026-12-23.md.
matplotlib is imported only when drawing, so the parsing can be tested without it.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "evaluation" / "results-2026-12-23.md"
DIAGNOSIS = ROOT / "docs" / "evaluation" / "recovery-diagnosis-2026-12-23.md"
OUT = ROOT / "docs" / "images" / "results.png"
RELATIONS = ("above", "below", "behind", "front", "left", "right")
MODEL, BASELINE, INK, MUTED = "#0072B2", "#9AA5B1", "#1F2933", "#52606D"


def _find(pattern: str, text: str, what: str) -> tuple[float, ...]:
    m = re.search(pattern, text)
    if not m:
        raise ValueError(f"cannot find {what}")
    return tuple(float(g) for g in m.groups())


def read_test(text: str) -> dict[str, Any]:
    """Test v2 macro exact match: model with its 95% CI, and the two text-only baselines."""
    model, lo, hi = _find(r"macro exact match \*\*(\d\.\d+)\*\* \[95% CI (\d\.\d+)-(\d\.\d+)\]", text, "the test result")
    majority, question = _find(r"majority per type (\d\.\d+), question only (\d\.\d+)", text, "the test baselines")
    return {"model": model, "ci": (lo, hi), "majority": majority, "question_only": question}


def read_val(text: str) -> dict[str, dict[str, tuple[float, ...]]]:
    """Validation yes/no exact match per relation as (value, low, high), for the model and the class-pair prior."""
    m = re.search(r"### yes_no.*?\n(.*?)\n### ", text, re.S)
    if not m:
        raise ValueError("cannot find the yes_no table")
    cell = r"(\d\.\d+) \((\d\.\d+)-(\d\.\d+)\)"
    out = {}
    for rel in RELATIONS:
        v = _find(rf"\| {rel} \| \d+ \| {cell} \| {cell} \| {cell} \|", m.group(1), f"the {rel} row")
        out[rel] = {"model": v[0:3], "prior": v[6:9]}
    return out


def draw(test: dict[str, Any], val: dict[str, Any], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK})
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1, 2.1]}, layout="constrained")

    values = [test["majority"], test["question_only"], test["model"]]
    a.bar(range(3), values, color=[BASELINE, BASELINE, MODEL], width=0.62)
    lo, hi = test["ci"]
    a.errorbar(2, test["model"], yerr=[[test["model"] - lo], [hi - test["model"]]], color=INK, capsize=4, lw=1.3)
    for i, v in enumerate(values):
        a.text(i, (hi if i == 2 else v) + 0.02, f"{v:.3f}", ha="center", weight="bold" if i == 2 else "normal")
    a.set_xticks(range(3), ["Most common\nanswer per type", "Question\ntext only", "Model"])
    a.set_title("Test: all question types\n(macro exact match)", loc="left", fontsize=12, weight="bold")

    w = 0.38
    for key, dx, colour, label in (("prior", -w / 2, BASELINE, "Object names only (class-pair prior)"),
                                   ("model", w / 2, MODEL, "Model")):
        for i, rel in enumerate(RELATIONS):
            v, low, high = val[rel][key]
            b.bar(i + dx, v, width=w - 0.03, color=colour, label=label if i == 0 else None)
            b.errorbar(i + dx, v, yerr=[[v - low], [high - v]], color=INK, capsize=2.5, lw=1)
            b.text(i + dx, high + 0.015, f"{v:.2f}", ha="center", fontsize=9.5)
    b.plot([-0.6, 5.5], [0.5, 0.5], color=MUTED, lw=1, ls="--", zorder=0)
    b.text(5.55, 0.5, "chance", color=MUTED, va="center", fontsize=9.5)
    b.set_xticks(range(6), ["above", "below", "behind", "in front", "left", "right"])
    b.set_xlim(-0.6, 6.1)
    b.set_title("Validation: yes/no questions by relation\n(exact match)", loc="left", fontsize=12, weight="bold")
    b.legend(frameon=False, ncols=2, loc="upper left", bbox_to_anchor=(0, 1.0), fontsize=10)

    for ax in (a, b):
        ax.set_ylim(0, 1.15)
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0)
    fig.supxlabel("Scores are agreement with rule-made labels, not real-world accuracy. Whiskers: 95% intervals.",
                  fontsize=9.5, color=MUTED)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="white", metadata={"Software": None})
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Draw the README chart from the committed evaluation reports")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    draw(read_test(RESULTS.read_text(encoding="utf-8")), read_val(DIAGNOSIS.read_text(encoding="utf-8")), args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
