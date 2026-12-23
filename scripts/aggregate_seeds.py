"""Aggregate the per-checkpoint folders of one `spvqa evaluate` call (the seeds of one recipe) into one JSON.
Aggregates only: no row, question or answer is printed or stored. Definitions:
docs/evaluation/test-v2-preregistration.md ("Aggregation").

    python scripts/aggregate_seeds.py <out>/<run-a>-<ckpt> <out>/<run-b>-<ckpt> ... --split val
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from statistics import fmean
from typing import Any

from spvqa.data.qa_parse import parse
from spvqa.evaluation import metrics

SAME_IN_ALL = ("split", "n_pairs", "decoding", "exclusion", "baselines")  # eval.json keys one call shares


def load_seed(folder: Path, split: str) -> dict[str, Any]:
    """One checkpoint folder: its eval.json and its rows with predictions, in a canonical order."""
    result = json.loads((folder / "eval.json").read_text(encoding="utf-8"))
    if result.get("split") != split:
        raise ValueError(f"{folder}: eval.json is for split {result.get('split')!r}, not {split!r}")
    text = (folder / f"predictions_{split}.jsonl").read_text(encoding="utf-8")
    rows = [json.loads(line) for line in text.split("\n") if line.strip()]
    rows.sort(key=lambda r: (str(r["image_id"]), r["type"], r["question"], r["gold"]))
    if len(rows) != result["n_pairs"]:
        raise ValueError(f"{folder}: {len(rows)} predictions but eval.json has n_pairs={result['n_pairs']}")
    records = [
        {"image_id": r["image_id"], "type": r["type"], "question": r["question"], "answer": r["gold"]} for r in rows
    ]
    return {"folder": folder, "result": result, "records": records, "preds": [r["pred"] for r in rows]}


def check_one_call(seeds: list[dict[str, Any]]) -> None:
    """Fail unless every folder scored the same rows the same way, each with another checkpoint."""
    first = seeds[0]
    for s in seeds[1:]:
        if s["records"] != first["records"]:
            raise ValueError(f"{s['folder']} and {first['folder']} do not hold the same row set")
        differs = [k for k in SAME_IN_ALL if s["result"].get(k) != first["result"].get(k)]
        if differs:
            raise ValueError(f"{s['folder']} and {first['folder']} differ in eval.json {differs}")
    if len({s["result"]["checkpoint"] for s in seeds}) != len(seeds):
        raise ValueError("the same checkpoint is given more than once")


def seed_scores(seed: dict[str, Any]) -> dict[str, Any]:
    """Point estimates of one checkpoint; fails if the macro is not the one evaluate wrote."""
    full = metrics.score(seed["records"], seed["preds"], n_boot=0)
    written = seed["result"]["model"]["all"]["macro"]["em"]
    if not math.isclose(full["macro"]["em"], written, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"{seed['folder']}: recomputed macro {full['macro']['em']} != eval.json {written}")
    return {"score": full, "extra": metrics.extra_metrics(seed["records"], seed["preds"])}


def mean_macro_ci(seeds: list[dict[str, Any]], n_boot: int, seed: int, level: float = 0.95) -> list[float] | None:
    """Image bootstrap of the mean-over-seeds macro: each draw resamples images ONCE, every seed's macro is computed
    on that draw, then averaged. Same resampling and percentile rule as metrics.bootstrap_ci."""
    counts = [metrics.per_image_counts(s["records"], s["preds"]) for s in seeds]
    ids = sorted(counts[0])
    if not ids or n_boot <= 0:
        return None
    keys = sorted({k for cell in counts[0].values() for k in cell})
    rng = random.Random(seed)
    draws = []
    for _ in range(n_boot):
        picked = [ids[j] for j in rng.choices(range(len(ids)), k=len(ids))]
        draws.append(
            fmean(metrics._summary(metrics._sum_images((c[i] for i in picked), keys))["macro"] for c in counts)
        )
    draws.sort()
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    return [draws[int(lo * (len(draws) - 1))], draws[int(round(hi * (len(draws) - 1)))]]


def _mean(values: list[float | None]) -> float | None:
    """None if any seed has no value: a mean over fewer seeds is not the pre-registered number."""
    return None if any(v is None for v in values) else fmean(values)


def secondary(scores: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean over seeds of micro, per-type and per-relation EM, clause / item F1 and count MAE."""
    first = scores[0]
    out: dict[str, Any] = {"micro": _mean([s["score"]["micro"]["em"] for s in scores])}
    for group in ("per_type", "per_relation"):
        out[group] = {
            k: {"em": _mean([s["score"][group][k]["em"] for s in scores]), "n": v["n"]}
            for k, v in first["score"][group].items()
        }
    for name, kind in (("clause_f1", "where"), ("item_f1", "what_is_there")):
        out[name] = _mean([s["extra"][kind]["f1"] for s in scores]) if kind in first["extra"] else None
    out["count"] = {
        t: {
            "n": first["extra"][t]["n"],
            "mae": _mean([s["extra"][t]["mae"] for s in scores]),
            "n_unparsable": fmean(s["extra"][t]["n_unparsable"] for s in scores),
            "n_unparsable_per_seed": [s["extra"][t]["n_unparsable"] for s in scores],
        }
        for t in ("count_class", "count_total")
        if t in first["extra"]
    }
    return out


def wording_b(seeds: list[dict[str, Any]]) -> dict[str, Any]:
    """N pairs, K about left/right or 'where' (the router's test on the parsed question), P = K / N, Z = the model's
    EM on the other N - K pairs (mean over seeds; macro over the types left is the headline)."""
    records = seeds[0]["records"]
    parsed = [parse(r["question"]) for r in records]
    rest = [i for i, q in enumerate(parsed) if not (q.left_right or q.qtype == "where")]
    scores = (
        [metrics.score([records[i] for i in rest], [s["preds"][i] for i in rest], n_boot=0) for s in seeds]
        if rest
        else []
    )
    n, k = len(records), len(records) - len(rest)
    return {
        "N": n,
        "K": k,
        "P": k / n,
        "n_remaining": n - k,
        "Z_macro": fmean(s["macro"]["em"] for s in scores) if scores else None,
        "Z_micro": fmean(s["micro"]["em"] for s in scores) if scores else None,
        "Z_types": sorted(scores[0]["per_type"]) if scores else [],
    }


def aggregate(folders: list[Path], split: str, n_boot: int = 1000, seed: int = 42) -> dict[str, Any]:
    seeds = [load_seed(Path(f), split) for f in folders]
    check_one_call(seeds)
    scores = [seed_scores(s) for s in seeds]
    macros = [s["score"]["macro"]["em"] for s in scores]
    first = seeds[0]["result"]
    return {
        "split": split,
        "n_seeds": len(seeds),
        "n_pairs": len(seeds[0]["records"]),
        "n_images": scores[0]["score"]["n_images"],
        "decoding": first.get("decoding"),
        "exclusion": first.get("exclusion"),
        "primary": {
            "macro_em_mean": fmean(macros),
            "ci95": mean_macro_ci(seeds, n_boot, seed),
            "n_boot": n_boot,
            "seed": seed,
            "per_seed": [
                {
                    "folder": s["folder"].name,
                    "checkpoint": s["result"]["checkpoint"],
                    "macro_em": m,
                    "ci95": s["result"]["model"]["all"]["macro"]["ci95"],
                }
                for s, m in zip(seeds, macros)
            ],
        },
        "mean_over_seeds": secondary(scores),
        "wording_b": wording_b(seeds),
        "note": first.get("note"),
    }


def _f(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _ci(ci: list[float] | None) -> str:
    return "n/a" if ci is None else f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def table(agg: dict[str, Any]) -> str:
    p, m, b = agg["primary"], agg["mean_over_seeds"], agg["wording_b"]
    lines = [f"split {agg['split']}: {agg['n_seeds']} seeds, {agg['n_images']} images, {agg['n_pairs']} pairs"]
    lines.append(f"macro EM, mean of seeds   {_f(p['macro_em_mean'])}  95% CI {_ci(p['ci95'])}")
    lines += [f"  {s['folder']:<24}{_f(s['macro_em'])}  95% CI {_ci(s['ci95'])}" for s in p["per_seed"]]
    lines.append(f"micro EM                  {_f(m['micro'])}")
    for group in ("per_type", "per_relation"):
        lines += [f"  {k:<24}{_f(v['em'])}  n={v['n']}" for k, v in m[group].items()]
    lines.append(f"clause F1 {_f(m['clause_f1'])}  item F1 {_f(m['item_f1'])}")
    lines += [
        f"  {t:<24}MAE {_f(v['mae'])}  unparsable {v['n_unparsable']:.1f}  n={v['n']}" for t, v in m["count"].items()
    ]
    lines.append(
        f"left/right or where: K={b['K']} of N={b['N']} (P={100 * b['P']:.1f}%); "
        f"rest: Z macro {_f(b['Z_macro'])}, micro {_f(b['Z_micro'])}"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split(":")[0])
    parser.add_argument("folders", nargs="+", type=Path, help="per-checkpoint output folders of one evaluate call")
    parser.add_argument("--split", required=True, choices=("val", "test"))
    parser.add_argument("--out", type=Path, help="default: aggregate_<split>.json next to the folders")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    parents = {f.resolve().parent for f in args.folders}
    if len(parents) != 1:
        parser.error("the folders of one evaluate call share one parent folder")
    out = args.out or parents.pop() / f"aggregate_{args.split}.json"
    agg = aggregate(args.folders, args.split, args.n_boot, args.seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(agg, indent=1) + "\n", encoding="utf-8")
    print(table(agg))
    print(f"written: {out}")


if __name__ == "__main__":
    main()
