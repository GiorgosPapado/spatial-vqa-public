"""Val-only headroom analysis of a model's predictions against the rule labels (command `analyse`).

Everything here is AGREEMENT WITH RULE LABELS, not accuracy: the labels are produced by rules, not by people.
Rows the rules answer in the hybrid `infer --route auto` equal the labels by construction. Exact match stays the
headline; set-EM and F1 are additional diagnostics. Pure Python (no torch, no model, no images); nothing runs at
import time. Refuses the test split and any image in the test manifest."""

from __future__ import annotations

import csv
import datetime
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ..data.qa_parse import parse
from .flip_diag import check_val_only
from .hybrid import choose_route
from .metrics import extra_metrics, is_match, normalise_answer, score, set_match
from .provenance import display_path, provenance, provenance_lines

NOTE = "agreement with rule labels, not accuracy"
ORDER_TYPES = ("where", "what_is_there")
GATE = 0.05
LEFT_RIGHT = ("to the left of", "to the right of")


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


def align_predictions(rows: list[dict], predictions: list[dict]) -> list[str]:
    """One prediction per qa row, matched on (image_id, question) and checked against the stored gold answer, so a
    predictions file from another split or label version fails loudly instead of being scored."""
    queues: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for p in predictions:
        queues[(str(p["image_id"]), p["question"])].append(p)
    preds: list[str] = []
    for r in rows:
        q = queues.get((str(r["image_id"]), r["question"]))
        if not q:
            raise ValueError(f"no prediction for image {r['image_id']!r}, question {r['question']!r}")
        p = q.pop(0)
        if normalise_answer(p["gold"]) != normalise_answer(r["answer"]):
            raise ValueError(f"prediction gold differs from the qa answer for {r['image_id']!r}: {r['question']!r}")
        preds.append(p["pred"])
    return preds


def _share(n: int, d: int) -> float | None:
    return n / d if d else None


def order_only_errors(rows: list[dict], preds: list[str]) -> dict[str, Any]:
    """Rows of where / what_is_there whose prediction equals the gold as a set (clauses) or multiset (items) but not
    as a string. The share is over all where + what_is_there rows (the P2 gate)."""
    per: dict[str, dict[str, int]] = {t: {"n": 0, "wrong": 0, "order_only": 0} for t in ORDER_TYPES}
    for r, p in zip(rows, preds, strict=True):
        t = r["type"]
        if t not in per:
            continue
        per[t]["n"] += 1
        if not is_match(p, r["answer"]):
            per[t]["wrong"] += 1
            per[t]["order_only"] += set_match(t, p, r["answer"])
    n = sum(c["n"] for c in per.values())
    k = sum(c["order_only"] for c in per.values())
    share = _share(k, n)
    for c in per.values():
        c["share_of_rows"] = _share(c["order_only"], c["n"])
        c["share_of_wrong"] = _share(c["order_only"], c["wrong"])
    return {
        "per_type": per,
        "n_rows": n,
        "n_order_only": k,
        "share_of_rows": share,
        "gate": GATE,
        "gate_passes": share is not None and share >= GATE,
    }


def left_right_in_where(rows: list[dict], preds: list[str]) -> dict[str, Any]:
    """Share of where answers (gold) with a left/right clause, and the strict EM on those versus the others."""
    cells = {"with_left_right": [0, 0], "without_left_right": [0, 0]}
    for r, p in zip(rows, preds, strict=True):
        if r["type"] != "where":
            continue
        key = "with_left_right" if any(x in normalise_answer(r["answer"]) for x in LEFT_RIGHT) else "without_left_right"
        cells[key][0] += is_match(p, r["answer"])
        cells[key][1] += 1
    n = sum(c[1] for c in cells.values())
    return {
        "n_where": n,
        "share_with_left_right": _share(cells["with_left_right"][1], n),
        **{k: {"n": c[1], "em": _share(c[0], c[1])} for k, c in cells.items()},
    }


def yield_breakdown(meta_index: Path, qa_image_ids: set[str], test_keys: set[str]) -> dict[str, Any]:
    """Labelled images by why they give (or do not give) pairs, from meta_index.csv (written with meta/<id>.json).
    Mutually exclusive: no_used, solo, no_relations, with_relations. 'with_pairs' counts images that have qa rows."""
    cats: Counter = Counter()
    with_pairs: Counter = Counter()
    complete = 0
    n = 0
    for row in csv.DictReader(Path(meta_index).open(encoding="utf-8", newline="")):
        if row["image_id"] in test_keys:
            raise PermissionError(f"analyse refuses meta images listed in the test manifest, e.g. {row['image_id']}")
        n += 1
        if int(row["n_used"]) == 0:
            cat = "no_used"
        elif row["solo"] == "1":
            cat = "solo"
        elif int(row["n_relations"]) == 0:
            cat = "no_relations"
        else:
            cat = "with_relations"
        cats[cat] += 1
        with_pairs[cat] += row["image_id"] in qa_image_ids
        complete += row["complete"] == "1"
    return {
        "n_images": n,
        "n_complete": complete,
        "categories": {
            c: {"n": cats[c], "with_pairs": with_pairs[c]}
            for c in ("no_used", "solo", "no_relations", "with_relations")
        },
    }


def hybrid_split(rows: list[dict], preds: list[str], rules_route: str) -> dict[str, Any]:
    """Per type: rows the router sends to the rules versus the model, and the model's EM on each part.
    Rule-routed rows equal the labels by construction (parity 1.0 in rules-check): no combined number is formed."""
    cells: dict[str, dict[str, list[int]]] = {}
    for r, p in zip(rows, preds, strict=True):
        source, _ = choose_route(parse(r["question"]), "auto", rules_route)
        c = cells.setdefault(r["type"], {}).setdefault(source, [0, 0])
        c[0] += is_match(p, r["answer"])
        c[1] += 1
    out: dict[str, Any] = {}
    for t, by_source in sorted(cells.items()):
        out[t] = {s: {"n": c[1], "model_em": _share(c[0], c[1])} for s, c in sorted(by_source.items())}
    n_rules = sum(v.get("rules", {}).get("n", 0) for v in out.values())
    return {"rules_route": rules_route, "n_rows": len(rows), "n_rule_routed": n_rules, "per_type": out}


def analyse(
    *,
    data_dir: Path,
    predictions: Path,
    test_manifest: Path,
    split: str = "val",
    rules_route: str = "leftright",
    n_boot: int = 1000,
    data_root: Path | None = None,
) -> dict[str, Any]:
    """The full report (a dict). Refuses the test split, non-val rows and images in the test manifest."""
    data_dir = Path(data_dir)
    rows = _read_jsonl(data_dir / "qa.jsonl")
    check_val_only(rows, split, Path(test_manifest), "analyse")
    from .run import manifest_keys

    preds = align_predictions(rows, _read_jsonl(predictions))
    ids = {str(r["image_id"]) for r in rows}
    return {
        "note": NOTE,
        "split": split,
        "data": display_path(data_dir, data_root),
        "predictions": display_path(predictions, data_root),
        "provenance": provenance(
            [data_dir / "qa.jsonl", data_dir / "meta_index.csv", Path(predictions), Path(test_manifest)],
            {"split": split, "rules_route": rules_route, "n_boot": n_boot, "bootstrap_seed": 42, "gate": GATE},
            data_root,
        ),
        "n_rows": len(rows),
        "n_images": len(ids),
        "em": score(rows, preds, n_boot=n_boot),
        "additional_metrics": extra_metrics(rows, preds),
        "order_only": order_only_errors(rows, preds),
        "where_left_right": left_right_in_where(rows, preds),
        "yield": yield_breakdown(data_dir / "meta_index.csv", ids, manifest_keys(Path(test_manifest))),
        "hybrid": hybrid_split(rows, preds, rules_route),
    }


def _f(v: float | None, nd: int = 3) -> str:
    return "n/a" if v is None else f"{v:.{nd}f}"


def _em_lines(rep: dict[str, Any]) -> list[str]:
    em = rep["em"]
    lines = [
        "## Exact match (headline; model-only, BLIP answers every question)",
        "",
        f"Macro EM {_f(em['macro']['em'])} (95% CI {_f(em['macro']['ci95'][0])}-{_f(em['macro']['ci95'][1])}), "
        f"micro {_f(em['micro']['em'])}, {em['n']} pairs, {em['n_images']} images. EM against rule labels.",
        "",
        "| Type | n | EM | 95% CI |",
        "|---|---|---|---|",
    ]
    for t, e in em["per_type"].items():
        ci = e["ci95"] or [None, None]
        lines.append(f"| {t} | {e['n']} | {_f(e['em'])} | {_f(ci[0])}-{_f(ci[1])} |")
    return lines


def _extra_lines(rep: dict[str, Any]) -> list[str]:
    lines = [
        "",
        "## Additional metrics (never replace EM)",
        "",
        "| Type | n | EM | set-EM | F1 | MAE | n_unparsable |",
        "|---|---|---|---|---|---|---|",
    ]
    for t, m in rep["additional_metrics"].items():
        lines.append(
            f"| {t} | {m['n']} | {_f(m.get('em'))} | {_f(m.get('set_em'))} | {_f(m.get('f1'))} | {_f(m.get('mae'))} "
            f"| {m.get('n_unparsable', 'n/a')} |"
        )
    lines += ["", "`n_unparsable`: count predictions without a number; they are left out of the MAE."]
    return lines


def _order_lines(rep: dict[str, Any]) -> list[str]:
    o = rep["order_only"]
    lines = [
        "",
        "## Order-only errors (P2 gate)",
        "",
        "A row is order-only when the prediction equals the gold as a set of where clauses / a multiset of items but "
        "not as a string.",
        "",
        "| Type | n | wrong (EM) | order-only | share of rows | share of wrong |",
        "|---|---|---|---|---|---|",
    ]
    for t, c in o["per_type"].items():
        lines.append(
            f"| {t} | {c['n']} | {c['wrong']} | {c['order_only']} | {_f(c['share_of_rows'])} | {_f(c['share_of_wrong'])} |"
        )
    verdict = "passes (P2 stays in the plan)" if o["gate_passes"] else "FAILS (drop or replan P2)"
    lines += [
        "",
        f"Order-only share of where + what_is_there rows: {o['n_order_only']} / {o['n_rows']} = {_f(o['share_of_rows'], 4)}. "
        f"Gate (>= {o['gate']}): {verdict}.",
    ]
    return lines


def _tail_lines(rep: dict[str, Any]) -> list[str]:
    lr, y, h = rep["where_left_right"], rep["yield"], rep["hybrid"]
    lines = [
        "",
        "## Left/right in where answers",
        "",
        f"{_f(lr['share_with_left_right'])} of {lr['n_where']} where answers contain a left/right clause. "
        f"Model EM with: {_f(lr['with_left_right']['em'])} (n={lr['with_left_right']['n']}); "
        f"without: {_f(lr['without_left_right']['em'])} (n={lr['without_left_right']['n']}).",
        "",
        "## Yield (labelled val images, from meta_index.csv)",
        "",
        f"{y['n_images']} labelled images, {y['n_complete']} complete.",
        "",
        "| Category | images | with qa pairs |",
        "|---|---|---|",
    ]
    lines += [f"| {c} | {v['n']} | {v['with_pairs']} |" for c, v in y["categories"].items()]
    lines += [
        "",
        "## Hybrid split by answer source",
        "",
        f"Router `rules_route: {h['rules_route']}`. {h['n_rule_routed']} of {h['n_rows']} val rows are answered by the "
        "labelling rules themselves: those equal the labels by construction (parity 1.0 in rules-check), which "
        "is not a measure of accuracy. No combined hybrid number is given; the model's EM on each part:",
        "",
        "| Type | rules rows | model rows | model EM on model rows | model EM on rule-routed rows |",
        "|---|---|---|---|---|",
    ]
    for t, v in h["per_type"].items():
        r, m = v.get("rules", {}), v.get("model", {})
        lines.append(f"| {t} | {r.get('n', 0)} | {m.get('n', 0)} | {_f(m.get('model_em'))} | {_f(r.get('model_em'))} |")
    return lines


def format_report(rep: dict[str, Any], today: str) -> str:
    head = [
        f"# Val headroom analysis ({today})",
        "",
        f"All numbers MEASURED on the val split ({rep['n_rows']} pairs, {rep['n_images']} images), model predictions "
        f"`{rep['predictions']}`. Everything is {NOTE}: the labels are generated by rules. Exact match stays the "
        "headline; set-EM and F1 are diagnostics. No test answers or labels were read (the test manifest ids are used "
        "only to refuse those images).",
        "",
    ]
    body = head + _em_lines(rep) + _extra_lines(rep) + _order_lines(rep) + _tail_lines(rep)
    return "\n".join(body + provenance_lines(rep["provenance"])) + "\n"


def write_report(rep: dict[str, Any], out_dir: Path, today: str | None = None) -> Path:
    today = today or datetime.date.today().isoformat()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"headroom-val-{today}.md"
    path.write_text(format_report(rep, today), encoding="utf-8")
    return path
