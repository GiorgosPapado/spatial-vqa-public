"""R5, experiment lr-relax-1 (docs/plans/reach-070-macro-em.md, D3/D13/D18): how many more left/right object pairs
looser thresholds would admit, computed from stored val meta, and a seeded sheet of newly admitted pairs for the
hand check. Val only, CPU only. It writes no labels, changes no rule (the both-edges condition stays in
relations.directed_relations) and judges nothing. PIL is imported only when rendering.

    python -m spvqa.evaluation.lr_relax --data <qa_val> --val-manifest <subset_val.json> --images <val2014 dir> \
        --sheet-dir <new folder> --date YYYY-MM-DD
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from ..config import ROOT, get_settings, load_config
from ..data.assemble import derive_seed
from ..data.qa import QAConfig, build_qa, scene_names
from ..data.qa_answer import scene_from_meta
from ..data.relations import PHRASE, RelationParams, Scene, relations_of
from ..data.text import display_name
from ..lineage import file_sha256
from .provenance import digest_files, display_path, provenance, provenance_lines

EXPERIMENT = "lr-relax-1"
KNOBS = {"overlap": 0.2, "contain_iom": 0.9, "depth_close": 5.0}
COMBINED = "combined"
LR, AB = ("left", "right"), ("above", "below")
COLOURS = ((230, 25, 75), (0, 130, 200))
SHEET_HEADER = ("n", "image_file", "image_id", "claim", "names_right", "relation_right", "verdict", "note")
KEY_HEADER = (
    "n", "image_id", "uid_a", "uid_b", "relation", "box_a", "box_b", "depth_a", "depth_b", "both_names_unique",
    "admitted_by_single_knob",
)  # fmt: skip


def variants(base: RelationParams) -> dict[str, RelationParams]:
    """Current thresholds, each knob alone, then all three."""
    out = {"current": base}
    out.update({f"{k}={v}": replace(base, **{k: v}) for k, v in KNOBS.items()})
    out[COMBINED] = replace(base, **KNOBS)
    return out


def axis_pairs(relations: list, rels: tuple[str, str]) -> set[frozenset[int]]:
    """Unordered object pairs that have a relation on this axis (both directions are stored)."""
    return {frozenset((r.subj, r.obj)) for r in relations if r.rel in rels}


def load_val(data_dir: Path, val_manifest: Path) -> dict[str, dict[str, Any]]:
    """{image_id: meta}. Every meta file must belong to the val manifest, so no train or test image gets in."""
    listed = json.loads(Path(val_manifest).read_text(encoding="utf-8"))["images"]
    allowed = {Path(i["file_name"]).stem for i in listed}
    paths = sorted((Path(data_dir) / "meta").glob("*.json"))
    if not paths:
        raise ValueError(f"no meta/*.json under {data_dir}")
    if outside := [p.stem for p in paths if p.stem not in allowed]:
        raise ValueError(f"{len(outside)} meta files are not in the val manifest, e.g. {outside[:3]}: val only")
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in paths}


@dataclass(frozen=True)
class Pair:
    image_id: str
    uids: tuple[int, int]  # sorted


def analyse(
    metas: dict[str, dict[str, Any]], params: RelationParams, cfg: QAConfig, seed: int
) -> tuple[dict[str, Any], dict[str, list[Pair]]]:
    """(counts per variant, newly admitted left/right pairs per variant). A pair is new when the variant gives it a
    left/right relation and neither the recomputed current rule nor the stored meta does."""
    sets = variants(params)
    counts: dict[str, Counter] = {name: Counter() for name in sets}
    new: dict[str, list[Pair]] = {name: [] for name in sets if name != "current"}
    mismatch = 0
    for image_id, meta in sorted(metas.items()):
        scene = scene_from_meta(meta)
        recomputed = {name: relations_of(scene.used, p) for name, p in sets.items()}
        mismatch += set(recomputed["current"]) != set(scene.relations)
        base_lr = axis_pairs(recomputed["current"], LR) | axis_pairs(scene.relations, LR)
        base_ab = axis_pairs(recomputed["current"], AB) | axis_pairs(scene.relations, AB)
        _, unique = scene_names(scene, cfg.unique_ignore)
        for name, relations in recomputed.items():
            c = counts[name]
            lr = axis_pairs(relations, LR)
            gained = lr - base_lr if name != "current" else set()
            c["lr_pairs"] += len(lr)
            c["images_with_lr"] += bool(lr)
            c["gained"] += len(gained)
            c["images_gaining"] += bool(gained)
            c["images_gaining_first"] += bool(gained) and not base_lr
            c["gained_nameable"] += sum(all(u in unique for u in pair) for pair in gained)
            if name != "current":
                c["above_below_gained"] += len(axis_pairs(relations, AB) - base_ab)
                new[name] += [Pair(image_id, tuple(sorted(pair))) for pair in sorted(gained, key=sorted)]
            qa = build_qa(_with(scene, relations), image_id, derive_seed(seed, image_id), cfg)
            c["qa_images"] += bool(qa)
            c["qa_pairs"] += len(qa)
    out = {name: dict(c) for name, c in counts.items()}
    return {"n_images": len(metas), "recompute_differs_from_stored": mismatch, "variants": out}, new


def _with(scene: Scene, relations: list) -> Scene:
    return replace(scene, relations=relations)


def claims(
    metas: dict[str, dict[str, Any]], new: dict[str, list[Pair]], params: RelationParams, size: int, seed: int
) -> list[dict[str, Any]]:
    """Seeded simple random sample of the pairs newly admitted by the combined setting. Which object is the subject
    is drawn too, so the sheet holds both 'left of' and 'right of' claims."""
    population = sorted(new[COMBINED], key=lambda p: (p.image_id, p.uids))
    rng = random.Random(f"{seed}:{EXPERIMENT}")
    picked = rng.sample(population, min(size, len(population)))
    single = {name: set(pairs) for name, pairs in new.items() if name != COMBINED}
    combined = variants(params)[COMBINED]
    out = []
    for n, pair in enumerate(picked, 1):
        scene = scene_from_meta(metas[pair.image_id])
        a, b = rng.sample(pair.uids, 2)
        rel = next(r.rel for r in relations_of(scene.used, combined) if (r.subj, r.obj) == (a, b) and r.rel in LR)
        by_uid = {o.uid: o for o in scene.used}
        oa, ob = by_uid[a], by_uid[b]
        _, unique = scene_names(scene)
        names = display_name(oa.label), display_name(ob.label)
        out.append(
            {
                "n": n,
                "image_id": pair.image_id,
                "uid_a": a,
                "uid_b": b,
                "relation": rel,
                "names": names,
                "claim": f"A ({names[0]}) is {PHRASE[rel]} B ({names[1]}).",
                "box_a": oa.box,
                "box_b": ob.box,
                "depth_a": oa.depth,
                "depth_b": ob.depth,
                "both_names_unique": a in unique and b in unique,
                "admitted_by_single_knob": "|".join(k for k, pairs in single.items() if pair in pairs),
            }
        )
    return out


def render(image_path: Path, row: dict[str, Any], out: Path) -> None:
    """The image with only the two objects of the claim boxed and labelled, and the claim above it."""
    from PIL import Image, ImageDraw, ImageFont

    with Image.open(image_path) as im:
        picture = im.convert("RGB")
    draw = ImageDraw.Draw(picture)
    font = ImageFont.load_default(size=16)
    boxes = (row["box_a"], row["box_b"])
    for box, colour in zip(boxes, COLOURS):
        draw.rectangle(box, outline=colour, width=3)
    taken: list[tuple[float, float, float, float]] = []
    for letter, name, box, colour in zip("AB", row["names"], boxes, COLOURS):
        text = f"{letter}: {name}"
        x = max(0, min(box[0] + 3, picture.width - draw.textlength(text, font=font) - 2))
        y = box[1] + 3
        area = draw.textbbox((x, y), text, font=font)
        while any(area[0] < t[2] and t[0] < area[2] and area[1] < t[3] and t[1] < area[3] for t in taken):
            y += 20
            area = draw.textbbox((x, y), text, font=font)
        taken.append(area)
        draw.rectangle(area, fill=colour)
        draw.text((x, y), text, fill=(255, 255, 255), font=font)
    head = f"{row['n']:03d}  {row['claim']}"
    canvas = Image.new("RGB", (max(picture.width, int(draw.textlength(head, font=font)) + 12), picture.height + 28),
                       (255, 255, 255))  # fmt: skip
    canvas.paste(picture, (0, 28))
    ImageDraw.Draw(canvas).text((6, 5), head, fill=(0, 0, 0), font=font)
    canvas.save(out)


def write_sheet(rows: list[dict[str, Any]], images: Path, out_dir: Path) -> None:
    """sheet.csv (verdict columns empty), key.csv (the geometry, not needed for judging) and one PNG per row. The
    folder must not exist yet: a sheet may hold verdicts."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    for row in rows:
        render(Path(images) / f"{row['image_id']}.jpg", row, out_dir / f"{row['n']:03d}.png")
    with open(out_dir / "sheet.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(SHEET_HEADER)
        writer.writerows([r["n"], f"{r['n']:03d}.png", r["image_id"], r["claim"], "", "", "", ""] for r in rows)
    with open(out_dir / "key.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(KEY_HEADER)
        writer.writerows([r[k] for k in KEY_HEADER] for r in rows)


def render_report(result: dict[str, Any], rows: list[dict], sheet: str, date: str, prov: dict[str, Any]) -> str:
    n = result["n_images"]
    v = result["variants"]
    base = v["current"]
    lines = [
        f"# Left/right relaxation, R5, experiment {EXPERIMENT}, val ({date})",
        "",
        "**This is not a left/right accuracy fix.** It measures only how many more left/right labels looser "
        "thresholds would give (a data-yield lever). The model is at chance on left/right, and more or looser labels "
        "are not evidence that this changes. No training label, evaluation label or shared rule (`relations.py`) "
        "was changed. The conservative rule stays the test definition (D3).",
        "",
        f"CPU only, val only ({n} images, stored meta of `qa_val`); no test data read. Pairs are unordered object "
        "pairs among the used objects. The both-edges condition is unchanged. Counts say nothing about whether the "
        "new pairs are correct. Generated by `python -m spvqa.evaluation.lr_relax`: do not edit by hand.",
        "",
        "## Left/right pairs gained (MEASURED)",
        "",
        f"Current rule: {base['lr_pairs']} left/right pairs in {base['images_with_lr']} of {n} images.",
        "",
        "| setting | pairs gained | gain vs current | gained per image (all) | images gaining a pair | "
        "gained per gaining image | of which had no left/right pair before | gained pairs with both names unique |",
        "|---" * 8 + "|",
    ]
    for name, c in v.items():
        if name == "current":
            continue
        g, gi = c["gained"], c["images_gaining"]
        lines.append(
            f"| {name} | {g} | {100 * g / max(base['lr_pairs'], 1):.1f}% | {g / n:.3f} | {gi} | "
            f"{g / max(gi, 1):.2f} | {c['images_gaining_first']} | {c['gained_nameable']} |"
        )
    lines += [
        "",
        "Single-knob gains do not add up to the combined gain: a pair blocked by two thresholds needs both. "
        "'Both names unique' is what `where` and yes/no questions can name.",
        "",
        "## Effect if the labels were rebuilt (computed in memory, nothing written)",
        "",
        "All three thresholds are shared with above/below, so those relations grow too (last column).",
        "",
        "| setting | images with >= 1 QA pair | QA pairs | above/below pairs gained |",
        "|---" * 4 + "|",
    ]
    lines += [
        f"| {name} | {c['qa_images']} | {c['qa_pairs']} | {c.get('above_below_gained', 0)} |" for name, c in v.items()
    ]
    subjects = Counter(r["relation"] for r in rows)
    lines += [
        "",
        f"Recomputing the current rule from meta (boxes rounded to 0.1 px, depths to 0.001 m) differs from the stored "
        f"relations in {result['recompute_differs_from_stored']} images. A pair counts as gained only if neither has "
        "it.",
        "",
        "## Hand check (D18): prepared, not judged",
        "",
        f"{len(rows)} pairs, seeded simple random sample of the {v[COMBINED]['gained']} pairs gained by the combined "
        f"setting ({len({r['image_id'] for r in rows})} distinct images; {subjects['left']} 'left of' and "
        f"{subjects['right']} 'right of' claims; {sum(r['both_names_unique'] for r in rows)} with both names unique).",
        f"Sheet: `{sheet}` (one PNG per row beside it; `key.csv` holds the geometry and is not needed for judging).",
        "",
        "A row passes when both boxes hold the named object (`names_right`) and the claim is true "
        "(`relation_right`). Judge: the assistant (**AI single judge, by eye, no inter-rater check**; never ground "
        "truth). Report precision with a Wilson 95% CI; bar 0.9. No pairs of the current rule are in the sample, so "
        "it gives no comparison with the current rule's precision.",
        "",
        "Adopting any setting needs the owner's approval, a new relations version in the shared `relations.py`, and "
        "coordination with spatial-captioning.",
    ]
    return "\n".join(lines + provenance_lines(prov)) + "\n"


def run(args: argparse.Namespace) -> dict[str, Any]:
    cfg = load_config()
    data, manifest, sheet_dir = Path(args.data), Path(args.val_manifest), Path(args.sheet_dir)
    seed = int(cfg.get("seed", 42))
    params = RelationParams.from_config(cfg.get("relations"))
    stored = json.loads((data / "prepare_data.manifest.json").read_text(encoding="utf-8"))["config"]["relations"]
    if RelationParams.from_config(stored) != params:
        raise ValueError(f"{data}: the stored meta was made with other relation thresholds than the config")
    report_path = Path(args.out) / f"lr-relax-r5-{args.date}.md"
    if report_path.exists():
        raise FileExistsError(f"{report_path} exists")
    metas = load_val(data, manifest)
    result, new = analyse(metas, params, QAConfig.from_config(cfg.get("qa")), seed)
    rows = claims(metas, new, params, args.sample, seed)
    write_sheet(rows, Path(args.images), sheet_dir)

    root = get_settings().data_root
    files = [manifest, data / "prepare_data.manifest.json", data / "meta_index.csv", sheet_dir / "sheet.csv",
             sheet_dir / "key.csv", Path(__file__), ROOT / "src" / "spvqa" / "data" / "relations.py"]  # fmt: skip
    meta_files = list((data / "meta").glob("*.json"))
    digests = {
        f"{display_path(data, root)}/meta, {len(meta_files)} files": digest_files(meta_files),
        "rendered PNGs of the sheet": digest_files(sheet_dir.glob("*.png")),
    }
    used = {"experiment": EXPERIMENT, "seed": seed, "sample": args.sample, "current": asdict(params), "relaxed": KNOBS}
    prov = provenance(files, used, root, digests)
    sheet = display_path(sheet_dir / "sheet.csv", root)
    report_path.write_text(render_report(result, rows, sheet, args.date, prov), encoding="utf-8")
    return {**result, "report": str(report_path), "sheet": str(sheet_dir / "sheet.csv"), "sampled": len(rows),
            "sheet_sha256": file_sha256(sheet_dir / "sheet.csv")}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="R5 lr-relax-1: left/right yield on val and the hand-check sheet")
    ap.add_argument("--data", required=True, help="val label folder with meta/")
    ap.add_argument("--val-manifest", required=True, help="subset_val.json; other images are refused")
    ap.add_argument("--images", required=True, help="val image folder")
    ap.add_argument("--sheet-dir", required=True, help="NEW folder for sheet.csv and the rendered images")
    ap.add_argument("--date", required=True, help="date in the report name")
    ap.add_argument("--sample", type=int, default=100)
    ap.add_argument("--out", default=str(ROOT / "docs" / "evaluation"))
    print(json.dumps(run(ap.parse_args(argv)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
