"""Flip diagnostic: does the model's answer change when the image is mirrored horizontally? Val split only.

For yes/no questions the answer to `to the left of` / `to the right of` must invert on a mirrored image, and the
answer to above / below / in front of / behind must not. A model that ignores horizontal position changes its
answer on a flip far less often than expected for left/right. Heavy imports are lazy.

The mirrored copy is made with PIL and saved as JPEG in a temporary directory under `out_dir` (as the scratchpad
original did), so numbers are comparable with it; the temporary directory is removed afterwards."""

from __future__ import annotations

import json
import random
import re
import tempfile
from pathlib import Path
from typing import Any

_YES_NO = re.compile(r"^Is the .+? (to the left of|to the right of|above|below|in front of|behind) the .+\?$")
_SWAPPED = ("to the left of", "to the right of")
_INVERSE = {"yes": "no", "no": "yes"}


def _norm(text: str) -> str:
    return text.strip().lower().rstrip(".")


def check_val_only(rows: list[dict], split: str, test_manifest: Path, who: str = "flip-diag") -> None:
    """Refuse anything that is not the val split: --split test, any row whose `split` is missing or not 'val', or
    images that appear in the test manifest (always checked). `who` is the command name used in the messages.
    The diagnostic must never look at the test set."""
    if split != "val":
        raise PermissionError(f"{who} runs on the val split only, got split={split!r}; the test split is never used")
    if test_manifest is None:
        raise ValueError(f"{who} requires a test manifest (the disjointness check always runs)")
    labels = {r.get("split") for r in rows} - {"val"}
    if labels:
        raise PermissionError(
            f"{who} refuses qa rows whose split is not 'val' (found {sorted(map(str, labels))}): val only"
        )
    from .run import manifest_keys

    hit = {str(r["image_id"]) for r in rows} & manifest_keys(Path(test_manifest))
    if hit:
        raise PermissionError(f"{who} refuses {len(hit)} images listed in the test manifest, e.g. {sorted(hit)[:3]}")


def group_yes_no(rows: list[dict]) -> dict[str, list[dict]]:
    """yes/no records by the relation phrase of the question (insertion order = first appearance)."""
    by_rel: dict[str, list[dict]] = {}
    for r in rows:
        m = _YES_NO.match(r["question"]) if r["type"] == "yes_no" else None
        if m:
            by_rel.setdefault(m.group(1), []).append(r)
    return by_rel


def _mirror_images(ids: list[str], images_dir: Path, flip_dir: Path) -> None:
    from PIL import Image

    for image_id in dict.fromkeys(ids):
        target = flip_dir / f"{image_id}.jpg"
        if not target.exists():
            with Image.open(images_dir / f"{image_id}.jpg") as im:
                im.convert("RGB").transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(target)


def relation_stats(rel: str, rows: list[dict], orig: list[str], flipped: list[str]) -> dict[str, Any]:
    swap = rel in _SWAPPED
    gold = [_norm(r["answer"]) for r in rows]
    expected = [_INVERSE[g] if swap else g for g in gold]
    o, f = [_norm(x) for x in orig], [_norm(x) for x in flipped]
    n = len(rows)
    return {
        "n": n,
        "acc_original": sum(a == g for a, g in zip(o, gold, strict=True)) / n,
        "acc_flipped_vs_expected": sum(a == g for a, g in zip(f, expected, strict=True)) / n,
        "answer_changed_on_flip": sum(a != b for a, b in zip(o, f, strict=True)) / n,
        "expected_change": 1.0 if swap else 0.0,
        "frac_yes_original": sum(a == "yes" for a in o) / n,
        "frac_yes_flipped": sum(a == "yes" for a in f) / n,
    }


def flip_diag(
    *,
    checkpoint: Path,
    data_dir: Path,
    images_dir: Path,
    out_dir: Path,
    split: str = "val",
    test_manifest: Path,
    n_per_relation: int = 400,
    seed: int = 42,
    device: str | None = None,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Writes <out_dir>/flip_diag.json and returns it: run settings plus per-relation statistics under 'relations'."""
    from .generate import generate_answers, load_checkpoint, resolve_device

    # file order, not read_qa's image-sorted order: the seeded sample then matches the scratchpad diagnostic
    lines = (Path(data_dir) / "qa.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line]
    check_val_only(rows, split, test_manifest)
    by_rel = group_yes_no(rows)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = resolve_device(device)
    model, proc = load_checkpoint(Path(checkpoint), dev)
    rng = random.Random(seed)
    result: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(dir=out_dir, prefix="flipped_") as tmp:
        flip_dir = Path(tmp)
        for rel, rs in by_rel.items():
            rs = rng.sample(rs, min(n_per_relation, len(rs)))
            _mirror_images([r["image_id"] for r in rs], Path(images_dir), flip_dir)
            kw = {"batch_size": batch_size}
            orig = generate_answers(
                model, proc, [(Path(images_dir) / f"{r['image_id']}.jpg", r["question"]) for r in rs], dev, **kw
            )
            flip = generate_answers(
                model, proc, [(flip_dir / f"{r['image_id']}.jpg", r["question"]) for r in rs], dev, **kw
            )
            result[rel] = relation_stats(rel, rs, orig, flip)
    report = {
        "split": split,
        "checkpoint": str(checkpoint),
        "seed": seed,
        "n_per_relation": n_per_relation,
        "relations": result,
    }
    (out_dir / "flip_diag.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report
