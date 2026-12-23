"""R1 report (docs/plans/reach-070-macro-em.md): uniqueness floors on relabelled val folders (command
`uniqueness-report`): counts against the current labels, rules-check parity, raw-built against meta-built files, and
the seeded hand-check sheet with one rendered image per question (D18). Val only. Nothing is judged here.
PIL is imported only when rendering; nothing runs at import time."""

from __future__ import annotations

import csv
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..data.qa import QAConfig, scene_names
from ..data.qa_answer import scene_from_meta
from ..data.qa_parse import parse
from ..data.qa_stats import qa_stats
from ..data.raw_cache import RawCache, raw_objects
from ..data.relabel import drop_scores
from ..data.text import display_name
from .flip_diag import check_val_only
from .provenance import digest_files, display_path, provenance, provenance_lines
from .rules_check import rules_check

HAND_TYPES = ("where", "yes_no")
TYPES = ("what_is_there", "count_class", "count_total", "what_relation", "where", "yes_no")
COLOURS = ((230, 25, 75), (0, 130, 200), (60, 180, 75), (245, 130, 48), (145, 30, 180))
SHEET_HEADER = (
    "n", "image_file", "image_id", "type", "question", "answer", "admitted_classes", "max_ignored_score",
    "detections", "one_object_visible", "answer_right", "verdict", "note",
)  # fmt: skip


@dataclass(frozen=True)
class Sample:
    variant: str  # label, e.g. 'floor_0.6'
    size: int


def read_qa(data_dir: Path) -> list[dict]:
    text = (Path(data_dir) / "qa.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line]


def _meta(data_dir: Path, image_id: str) -> dict[str, Any]:
    return json.loads((Path(data_dir) / "meta" / f"{image_id}.json").read_text(encoding="utf-8"))


def named_classes(record: dict) -> set[str]:
    """Class names a where / yes_no record depends on: those in the question, plus the anchors of a where answer."""
    q = parse(record["question"])
    names = {n for n in (q.subject, q.obj) if n}
    if record["type"] == "where":
        for clause in record["answer"].rstrip(".").split(" and "):
            names.add(re.split(r"\bthe ", clause)[-1])
    return names


def newly_admitted(data_dir: Path) -> list[dict]:
    """where / yes_no records that name a class which is unique only under the folder's qa.unique_ignore."""
    out = []
    cache: dict[str, tuple[set[str], dict[str, Any]]] = {}
    for r in read_qa(data_dir):
        if r["type"] not in HAND_TYPES or r.get("unique_ignore") is None:
            continue
        sid = r["image_id"]
        if sid not in cache:
            meta = _meta(data_dir, sid)
            scene, scores = scene_from_meta(meta), drop_scores(meta)
            relaxed = set(scene_names(scene, r["unique_ignore"], scores)[1].values())
            cache[sid] = (relaxed - set(scene_names(scene)[1].values()), meta)
        admitted = named_classes(r) & cache[sid][0]
        if admitted:
            out.append({**r, "admitted": sorted(admitted)})
    return out


def variant_counts(data_dir: Path, base_ids: set[str]) -> dict[str, Any]:
    stats = qa_stats(Path(data_dir))
    images = {r["image_id"] for r in read_qa(data_dir)}
    return {
        "images_with_pairs": stats["n_images_with_qa"],
        "newly_admitted_images": len(images - base_ids),
        "lost_images": len(base_ids - images),
        "pairs": stats["n_records"],
        "by_type": stats["by_type"],
    }


def compare_folders(a: Path, b: Path) -> dict[str, Any]:
    """Byte equality of qa.jsonl and meta_index.csv, and field equality of every meta file (dropped_scores, which
    only raw-built meta has, left out)."""
    a, b = Path(a), Path(b)
    names = {p.name for p in (a / "meta").iterdir()} | {p.name for p in (b / "meta").iterdir()}
    differ, fields = [], set()
    for name in sorted(names):
        pa, pb = a / "meta" / name, b / "meta" / name
        if not (pa.is_file() and pb.is_file()):
            differ.append(name)
            fields.add("missing_file")
        elif name.endswith(".json"):
            x, y = (json.loads(p.read_text(encoding="utf-8")) for p in (pa, pb))
            keys = {k for k in x.keys() | y.keys() if k != "dropped_scores" and x.get(k) != y.get(k)}
            if keys:
                differ.append(name)
                fields |= keys
        elif pa.read_bytes() != pb.read_bytes():
            differ.append(name)
            fields.add("meta_csv")
    return {
        "a": a.name,
        "b": b.name,
        "qa_jsonl_identical": (a / "qa.jsonl").read_bytes() == (b / "qa.jsonl").read_bytes(),
        "meta_index_identical": (a / "meta_index.csv").read_bytes() == (b / "meta_index.csv").read_bytes(),
        "meta_files": len(names),
        "meta_files_differing": len(differ),
        "differing_fields": sorted(fields),
        "examples": differ[:5],
    }


def _render(image_path: Path, record: dict, detections: list[tuple[str, int, float, tuple, bool]], out: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    with Image.open(image_path) as im:
        picture = im.convert("RGB")
    draw = ImageDraw.Draw(picture)
    font = ImageFont.load_default(size=14)
    classes = sorted({d[0] for d in detections})
    ordered = sorted(detections, key=lambda d: (d[4], d[1]))  # dropped first: kept boxes are drawn on top
    for cls, _, _, box, used in ordered:
        draw.rectangle(box, outline=COLOURS[classes.index(cls) % len(COLOURS)], width=3 if used else 1)
    placed: list[tuple[float, float, float, float]] = []
    for cls, uid, score, box, used in ordered:  # labels after all boxes, moved down until none covers another
        text = f"{cls} #{uid} {score:.2f}{'' if used else ' (dropped)'}"
        x, y = box[0] + 3, box[1] + 2
        x = max(0, min(x, picture.width - draw.textlength(text, font=font) - 2))
        area = draw.textbbox((x, y), text, font=font)
        while any(area[0] < p[2] and p[0] < area[2] and area[1] < p[3] and p[1] < area[3] for p in placed):
            y += 16
            area = draw.textbbox((x, y), text, font=font)
        placed.append(area)
        draw.rectangle(area, fill=COLOURS[classes.index(cls) % len(COLOURS)])
        draw.text((x, y), text, fill=(255, 255, 255), font=font)
    head = [f"Q: {record['question']}", f"A: {record['answer']}"]
    width = max(picture.width, *(int(draw.textlength(t, font=font)) + 12 for t in head))
    canvas = Image.new("RGB", (width, picture.height + 44), (255, 255, 255))
    canvas.paste(picture, (0, 44))
    pen = ImageDraw.Draw(canvas)
    for i, text in enumerate(head):
        pen.text((6, 4 + 19 * i), text, fill=(0, 0, 0), font=font)
    canvas.save(out)


def _sheet_row(n: int, record: dict, data_dir: Path, cache: RawCache, images: Path, out: Path) -> list[Any]:
    sid = record["image_id"]
    meta = _meta(data_dir, sid)
    used = {o["uid"] for o in meta["objects"]}
    wanted = named_classes(record)
    dets = [
        (display_name(o.label), o.uid, o.score, o.box, o.uid in used)
        for o in raw_objects(cache.read(sid))
        if display_name(o.label) in wanted
    ]
    ignored = [s for c, uid, s, _, u in dets if not u and c in record["admitted"] and uid in (drop_scores(meta) or {})]
    name = f"{n:03d}.png"
    _render(images / f"{sid}.jpg", record, dets, out / name)
    listed = "; ".join(f"{c}#{uid} {s:.2f}{' used' if u else ''}" for c, uid, s, _, u in sorted(dets))
    return [n, name, sid, record["type"], record["question"], record["answer"], "|".join(record["admitted"]),
            f"{max(ignored):.3f}" if ignored else "", listed, "", "", "", ""]  # fmt: skip


def hand_check(
    data_dir: Path,
    sample: Sample,
    seed: int,
    cache: RawCache,
    images: Path,
    out_dir: Path,
    records: list[dict] | None = None,
) -> dict[str, Any]:
    """Seeded simple random sample of the newly admitted questions (or of `records`, each with an `admitted` list):
    sheet.csv (verdict columns empty) + one PNG per row, in out_dir/<variant>/. An existing sheet is never
    overwritten (it may hold verdicts)."""
    records = newly_admitted(data_dir) if records is None else records
    population = sorted(records, key=lambda r: (r["image_id"], r["type"], r["question"]))
    picked = random.Random(f"{seed}:{sample.variant}").sample(population, min(sample.size, len(population)))
    out = Path(out_dir) / sample.variant
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "sheet.csv", "x", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(SHEET_HEADER)
        for n, record in enumerate(picked, 1):
            writer.writerow(_sheet_row(n, record, data_dir, cache, images, out))
    return {
        "variant": sample.variant,
        "population": len(population),
        "population_by_type": {t: sum(r["type"] == t for r in population) for t in HAND_TYPES},
        "sampled": len(picked),
        "sampled_images": len({r["image_id"] for r in picked}),
        "sheet": str(out / "sheet.csv"),
    }


def evaluate_variants(
    base: Path, variants: dict[str, Path], cfg: dict[str, Any], test_manifests: list[Path], parity_dir: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    """(counts per label set, rules-check parity per relabelled folder). Every folder must be val only: none of its
    images may be in any of the test manifests."""
    if not test_manifests:
        raise ValueError("uniqueness-report needs at least one test manifest")
    for folder in (base, *variants.values()):
        rows = read_qa(folder)
        for manifest in test_manifests:
            check_val_only(rows, "val", manifest, "uniqueness-report")
    base_ids = {r["image_id"] for r in read_qa(base)}
    counts = {"current": variant_counts(base, base_ids)}
    parity = {}
    for label, folder in variants.items():
        counts[label] = variant_counts(folder, base_ids)
        ignore = json.loads((folder / "prepare_data.manifest.json").read_text(encoding="utf-8"))["metrics"]
        qa_cfg = {**(cfg.get("qa") or {}), "unique_ignore": ignore["unique_ignore"]}
        QAConfig.from_config(qa_cfg)
        rep = rules_check(
            data_dir=folder, out_dir=parity_dir / label, test_manifest=test_manifests[0], cfg={**cfg, "qa": qa_cfg}
        )
        parity[label] = {
            "unique_ignore": ignore["unique_ignore"],
            "qa_format_version": ignore["qa_format_version"],
            "n_rule_routed": rep["parity"]["n_rule_routed"],
            "parity": rep["parity"]["parity"],
            "warnings": len(rep["warnings"]),
        }
    return counts, parity


def report_provenance(
    base: Path, variants: dict[str, Path], test_manifests: list[Path], data_root: Path, params: dict[str, Any]
) -> dict[str, Any]:
    folders = (base, *variants.values())
    files = list(test_manifests)
    digests = {}
    for folder in folders:
        files += [folder / "qa.jsonl", folder / "meta_index.csv", folder / "prepare_data.manifest.json"]
        metas = list((folder / "meta").glob("*.json"))
        digests[f"{display_path(folder, data_root)}/meta, {len(metas)} files"] = digest_files(metas)
    return provenance(files, params, data_root, digests)


def render_report(report: dict[str, Any]) -> str:
    lines = [
        f"# Class-uniqueness relaxation, R1, val ({report['date']})",
        "",
        "CPU only; val only (no train or test labels built or read). Counts of what the rules emit, **not** a "
        "statement that the new labels are correct: the hand check (D18) is prepared below and NOT judged here. "
        "Generated by `uniqueness-report`: do not edit by hand.",
        "",
        "## Label counts (MEASURED)",
        "",
        "`current` = existing qa_val (QA format 1). Floor f: a low_score detection counts against uniqueness only "
        "if its score >= f; 0.6 ignores every low_score drop, 0.35 is the current rule. Completeness rules unchanged.",
        "",
        "| labels | images with pairs | newly admitted | lost | pairs | " + " | ".join(TYPES) + " |",
        "|---" * (5 + len(TYPES)) + "|",
    ]
    for label, c in report["counts"].items():
        row = [label, c["images_with_pairs"], c["newly_admitted_images"], c["lost_images"], c["pairs"]]
        lines.append("| " + " | ".join(str(v) for v in row + [c["by_type"].get(t, 0) for t in TYPES]) + " |")
    lines += ["", "## Rules check (router parity, agreement with the labels, not accuracy)", ""]
    lines += [
        "| labels | qa.unique_ignore | QA format | rule-routed rows | parity | config warnings |",
        "|---" * 6 + "|",
    ]
    for label, p in report["parity"].items():
        lines.append(
            f"| {label} | {p['unique_ignore']} | {p['qa_format_version']} | {p['n_rule_routed']} | {p['parity']} | "
            f"{p['warnings']} |"
        )
    lines += ["", "## Builder equality (full val)", ""]
    lines += ["| a | b | qa.jsonl identical | meta_index identical | meta files differing | differing fields |"]
    lines += ["|---" * 6 + "|"]
    for e in report["equality"]:
        lines.append(
            f"| {e['a']} | {e['b']} | {e['qa_jsonl_identical']} | {e['meta_index_identical']} | "
            f"{e['meta_files_differing']} of {e['meta_files']} | {', '.join(e['differing_fields']) or 'none'} |"
        )
    lines += [
        "",
        "## Hand check (D18): prepared, not judged",
        "",
        "Criterion: exactly one such object visible AND the answer is right. Judge: the assistant (AI single judge, "
        "by eye, no inter-rater check; never ground truth). Precision with a Wilson 95% CI, bar 0.9. Population: "
        "where / yes_no records that name a class unique only under the relaxation. Simple random sample, seed "
        f"{report['seed']}; the lower-floor samples overlap the floor 0.6 population.",
        "",
        "| sample | population | where | yes_no | sampled | distinct images | sheet |",
        "|---" * 7 + "|",
    ]
    for h in report["hand_check"]:
        t = h["population_by_type"]
        lines.append(
            f"| {h['variant']} | {h['population']} | {t['where']} | {t['yes_no']} | {h['sampled']} | "
            f"{h['sampled_images']} | `{h['sheet_display']}` |"
        )
    return "\n".join(lines + provenance_lines(report["provenance"])) + "\n"
