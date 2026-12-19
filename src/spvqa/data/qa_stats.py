"""Frequency tables over a prepare-data output folder (qa.jsonl, meta_index.csv): used for the 50-image gate and
again at full scale. Pure stdlib; reads files only."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

_REL = re.compile(r"(?:to the left of|to the right of|above|below|behind|in front of)")
_TOP_ANSWERS = 10
_THRESHOLDS = ("depth_diff", "min_score", "contain_iom")


def qa_stats(data_dir: Path) -> dict[str, Any]:
    records = [json.loads(line) for line in (data_dir / "qa.jsonl").read_text(encoding="utf-8").splitlines() if line]
    by_type = Counter(r["type"] for r in records)
    n = len(records)
    relations: Counter[str] = Counter()
    for r in records:
        if r["type"] in ("what_relation", "where", "yes_no"):
            text = r["question"] if r["type"] != "where" else r["answer"]
            relations.update(m.group(0) for m in _REL.finditer(text))
    answers = {t: Counter(r["answer"] for r in records if r["type"] == t).most_common(_TOP_ANSWERS) for t in by_type}
    complete = Counter(bool(r.get("complete", True)) for r in records)
    out: dict[str, Any] = {
        "n_records": n,
        "n_images_with_qa": len({r["image_id"] for r in records}),
        "by_type": dict(sorted(by_type.items())),
        "type_fraction": {t: round(c / n, 4) for t, c in sorted(by_type.items())} if n else {},
        "relations": dict(sorted(relations.items())),
        "complete_records": {"complete": complete[True], "incomplete": complete[False]},
        "rule_versions": dict(Counter(r.get("rule_version") for r in records)),
        "languages": dict(Counter(r.get("language") for r in records)),
        "top_answers": {t: [[a, c] for a, c in v] for t, v in sorted(answers.items())},
    }
    manifest = data_dir / "prepare_data.manifest.json"
    if manifest.exists():
        rel = (json.loads(manifest.read_text(encoding="utf-8")).get("config") or {}).get("relations") or {}
        out["relations_thresholds"] = {k: rel.get(k) for k in _THRESHOLDS if k in rel}
    index = data_dir / "meta_index.csv"
    if index.exists():
        with open(index, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        out["images"] = {
            "total": len(rows),
            "complete": sum(r["complete"] == "1" for r in rows),
            "incomplete": sum(r["complete"] == "0" for r in rows),
            "solo": sum(r["solo"] == "1" for r in rows),
            "without_samples": sum(r["n_samples"] == "0" for r in rows),
        }
    return out


def format_stats(s: dict[str, Any]) -> str:
    lines = [f"records: {s['n_records']} over {s['n_images_with_qa']} images"]
    if "images" in s:
        lines.append("images: " + ", ".join(f"{k}={v}" for k, v in s["images"].items()))
    lines.append("complete/incomplete records: " + ", ".join(f"{k}={v}" for k, v in s["complete_records"].items()))
    if s.get("relations_thresholds"):
        lines.append("relation thresholds: " + ", ".join(f"{k}={v}" for k, v in s["relations_thresholds"].items()))
    lines.append("question types:")
    lines += [f"  {t:<14}{c:>8}  {s['type_fraction'][t]:.1%}" for t, c in s["by_type"].items()]
    lines.append("relations in spatial questions:")
    lines += [f"  {r:<16}{c:>8}" for r, c in s["relations"].items()]
    lines.append("top answers per type:")
    for t, ans in s["top_answers"].items():
        lines.append(f"  {t}: " + "; ".join(f"{a} x{c}" for a, c in ans[:5]))
    return "\n".join(lines)
