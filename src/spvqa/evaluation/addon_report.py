"""Writes docs/evaluation/addon-selection-r3-<date>.md from the result of data.addon.run_addon. Annotation-only
numbers: nothing is labelled, so nothing here says anything about yield or label quality."""

from __future__ import annotations

import datetime
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from ..data.addon import ADDON, SLICE, TRAIN, AddonPaths
from ..data.subset import REL_TAGS, SIZE_TAGS, Candidate
from .provenance import provenance, provenance_lines

# R0 dry run, docs/evaluation/recovery-diagnosis-2026-12-23.md
R0_ADDED, R0_ADDED_2_6, R0_ADDED_7_10 = 19316, 17040, 2276


def _share(n: int, total: int) -> str:
    return f"{n} ({100 * n / total:.1f}%)" if total else "0"


def _table(title: str, first: str, keys: Iterable[Any], columns: dict[str, list[Candidate]], values: Any) -> list[str]:
    counts = {name: Counter(v for c in cands for v in values(c)) for name, cands in columns.items()}
    head = [f"{name} (n={len(c)})" for name, c in columns.items()]
    lines = ["", f"## {title}", "", f"| {first} | " + " | ".join(head) + " |", "|---" * (len(head) + 1) + "|"]
    for k in keys:
        lines.append(f"| {k} | " + " | ".join(_share(counts[n][k], len(c)) for n, c in columns.items()) + " |")
    return lines


def _columns(res: dict[str, Any]) -> dict[str, list[Candidate]]:
    """The candidates of each set, looked up in the annotations (existing entries pass the same filters)."""
    ann = res["annotations"]

    def of(images: list[dict]) -> list[Candidate]:
        return [ann[i["file_name"]] for i in images]

    before = of(res["sets"][TRAIN])
    added = of(res["images"][ADDON])
    return {
        "train before": before,
        "added": added,
        "train after": before + added,
        "val subset": of(res["sets"]["val_subset"]),
        "val slice": of(res["images"][SLICE]),
    }


def _histograms(res: dict[str, Any]) -> list[str]:
    cols, names = _columns(res), res["cat_name"]
    total = Counter(names[x] for c in cols["train after"] for x in set(c.cats))
    lines = _table("Qualifying instances per image", "n", range(2, 11), cols, lambda c: [c.n_qual])
    lines += _table(
        "Relation geometry (annotation boxes, 4 largest; multi-label)", "tag", REL_TAGS, cols, lambda c: c.tags
    )
    lines += _table("Size ratio bins (one per image)", "bin", SIZE_TAGS, cols, lambda c: c.tags)
    classes = sorted(names.values(), key=lambda k: (-total[k], k))
    lines += _table("Images containing the class", "class", classes, cols, lambda c: {names[x] for x in c.cats})
    return lines


def _summary(res: dict[str, Any]) -> list[str]:
    added = res["images"][ADDON]
    low = sum(i["n_instances"] <= 6 for i in added)
    got, want = (len(added), low, len(added) - low), (R0_ADDED, R0_ADDED_2_6, R0_ADDED_7_10)
    verdict = "identical" if got == want else f"DIFFERENT (difference {got[0] - want[0]:+d} images)"
    c = res["counts"]
    return [
        "## Counts (MEASURED, annotation-only)",
        "",
        f"- train2014 eligible at max_instances 10: {c['train_eligible']}; existing selection (fixed): "
        f"{len(res['sets'][TRAIN])}; **added: {got[0]}** ({got[1]} with 2-6 instances, {got[2]} with 7-10); "
        f"train after: {len(res['sets'][TRAIN]) + got[0]}.",
        f"- R0 dry run: {want[0]} added ({want[1]} with 2-6, {want[2]} with 7-10). This run: {verdict}.",
        f"- val slice: {len(res['images'][SLICE])} drawn from {c['val_slice_pool']} images with 7-10 instances "
        f"outside every manifest ({c['val_busy_eligible']} before the exclusions).",
        f"- file names on the near-duplicate exclusion list: {c['near_duplicate_names']}.",
        "- Selection rules for the added images: no multiset cap, no layout dedup, no class cap, no n_train. Order: "
        "hash of (seed, salt, image id), so `rank` prefixes (the pilot) are seeded random samples.",
    ]


def render(res: dict[str, Any], prov: dict[str, Any], written: dict[str, str]) -> str:
    lines = ["# R3 add-on selection", "", "No image was fetched or read. Nothing is labelled yet.", ""]
    lines += _summary(res)
    lines += ["", "## Files written (new)", "", "| file | sha256 |", "|---|---|"]
    lines += [f"| `{k}` | `{v}` |" for k, v in written.items()]
    lines += ["", "## Excluded manifests", "", "| manifest | images | sha256 |", "|---|---|---|"]
    lines += [f"| `{m['name']}` | {m['n']} | `{m['sha256']}` |" for m in res["listed"]]
    lines += ["", "## Disjointness", "", "| set | set | shared ids | shared file names | asserted |"]
    lines += ["|---|---|---|---|---|"]
    lines += [
        f"| {r['a']} | {r['b']} | {r['ids']} | {r['files']} | {'yes' if r['asserted'] else 'no (two test sets)'} |"
        for r in res["overlaps"]
    ]
    lines += _histograms(res)
    lines += [
        "",
        "## Not done",
        "",
        "- The perceptual-hash near-duplicate pass over the new images needs the image files: run it after the fetch "
        "and before any training. Only the existing exclusion list was applied.",
        "- No front/behind histogram: it needs depth, so it exists only after labelling.",
    ]
    return "\n".join(lines + provenance_lines(prov)) + "\n"


def report_path(report_dir: Path) -> Path:
    """Today's report file in report_dir."""
    return Path(report_dir) / f"addon-selection-r3-{datetime.date.today().isoformat()}.md"


def write_report(res: dict[str, Any], paths: AddonPaths, report_dir: Path) -> Path:
    """A new file only: an existing report of the same date refuses (FileExistsError)."""
    from ..lineage import file_sha256
    from .provenance import display_path

    root = paths.data_root
    ann = [paths.annotations_dir / f"instances_{s}2014.json" for s in ("train", "val")]
    prov = provenance([*ann, *res["inputs"], paths.exclusion_list], res["params"], root)
    written = {display_path(p, root): file_sha256(p) for p in res["written"].values()}
    path = report_path(report_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8", newline="\n") as fh:
        fh.write(render(res, prov, written))
    return path
