"""Runs the R0 diagnosis and writes docs/evaluation/recovery-diagnosis-<date>.md (command `diagnose-recovery`).

Every number in the report is under a section or line labelled MEASURED (computed from files on disk) or ESTIMATE.
Reads only; the single file written is the report."""

from __future__ import annotations

import datetime
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..data.addon import near_duplicate_names
from ..data.qa import QAConfig
from ..data.raw_cache import RawCache
from ..data.relations import RelationParams
from ..data.subset import SubsetConfig
from .analysis import align_predictions
from .flip_diag import check_val_only
from .prior import PairPrior, baseline_report
from .provenance import digest_files, display_path, provenance, provenance_lines
from .recovery import (
    CURRENT,
    DUPLICATE,
    FLOORS,
    MAX_INSTANCES_NEW,
    SAMPLE_SIZE,
    addon_dry_run,
    extrapolate_yield,
    handover_figures,
    instance_count_split,
    read_index,
    sample_compare,
    scan_split,
    unique_class_counts,
    yield_by_instances,
)

SECONDS_PER_IMAGE = 2.8  # labelling speed measured earlier on a 50-image probe (not re-measured here)


@dataclass(frozen=True)
class Paths:
    data_root: Path
    raw_dir: Path
    predictions: Path
    test_manifest: Path


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


def _json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _annotations(root: Path, sc: SubsetConfig, raw_dir: Path) -> dict[str, Any]:
    """instance_count split for train and val, and the train add-on dry run."""
    out: dict[str, Any] = {}
    for split in ("train", "val"):
        coco = _json(root / "annotations" / f"instances_{split}2014.json")
        out[split], cands, cat_name = instance_count_split(coco, sc)
        unique = unique_class_counts(coco) if split == "train" else {}
        del coco
        if split == "train":
            selected = _json(root / "work" / "subset_train.json")["images"]
            excl = root / "manifests" / "exclude_near_duplicates.json"
            excluded = near_duplicate_names(excl) if excl.is_file() else set()
            dry = addon_dry_run(cands, cat_name, selected, excluded)
            added = dry.pop("added_file_names")
            dry["added_already_in_raw_cache"] = sum((raw_dir / f"{Path(f).stem}.json").is_file() for f in added)
            n_qual = {c.file_name: c.n_qual for c in cands}
            dry["added_by_stratum"] = dict(sorted(Counter(f"{n_qual[f]}|{unique[f]}" for f in added).items()))
            out["dry_run"], out["unique_train"] = dry, unique
    return out


def _provenance(paths: Paths, cfg: dict[str, Any], index: dict[str, list[dict]], raw_usable: bool, n_boot: int) -> dict:
    root = Path(paths.data_root)
    files = [root / "annotations" / f"instances_{s}2014.json" for s in ("train", "val")]
    files += [root / "work" / "subset_train.json", root / "manifests" / "exclude_near_duplicates.json"]
    for split in ("train", "val"):
        files += [
            root / "work" / f"qa_{split}" / n for n in ("qa.jsonl", "meta_index.csv", "prepare_data.manifest.json")
        ]
    files += [Path(paths.predictions), Path(paths.test_manifest)]
    digests = {}
    for split, rows in index.items():
        ids = [f"{r['image_id']}.json" for r in rows]
        digests[f"qa_{split} meta, {len(ids)} files"] = digest_files(
            root / "work" / f"qa_{split}" / "meta" / i for i in ids
        )
        if raw_usable:
            digests[f"raw records of {split}, {len(ids)} files"] = digest_files(Path(paths.raw_dir) / i for i in ids)
    params = {
        "seed": int(cfg.get("seed", 42)),
        "n_boot": n_boot,
        "max_instances_new": MAX_INSTANCES_NEW,
        "raw_sample_size": SAMPLE_SIZE,
        "uniqueness_variants": [*FLOORS, DUPLICATE],
        "seconds_per_image": SECONDS_PER_IMAGE,
        "raw_cache_config_sha256": cfg["raw_cache"]["config_sha256"],
        "raw_dir": display_path(paths.raw_dir, root),
        **{k: cfg.get(k) for k in ("relations", "qa", "subset")},
    }
    return provenance(files, params, root, digests)


def _train_prior(train_dir: Path, index: list[dict]) -> PairPrior:
    prior = PairPrior()
    for row in index:
        prior.add_scene(_json(train_dir / "meta" / f"{row['image_id']}.json"))
    return prior


def diagnose(paths: Paths, cfg: dict[str, Any], n_boot: int = 1000) -> dict[str, Any]:
    """The full report as a dict. Refuses val rows or meta images that belong to the test manifest."""
    from .run import manifest_keys

    root, seed = Path(paths.data_root), int(cfg.get("seed", 42))
    params = RelationParams.from_config(cfg.get("relations"))
    qa_cfg = QAConfig.from_config(cfg.get("qa"))
    sc = SubsetConfig.from_config({"seed": seed, **(cfg.get("subset") or {})})
    test_keys = manifest_keys(Path(paths.test_manifest))
    dirs = {s: root / "work" / f"qa_{s}" for s in ("train", "val")}
    index = {s: read_index(d, test_keys) for s, d in dirs.items()}
    val_rows = _jsonl(dirs["val"] / "qa.jsonl")
    check_val_only(val_rows, "val", Path(paths.test_manifest), "diagnose-recovery")
    preds = align_predictions(val_rows, _jsonl(paths.predictions))

    pinned = (cfg.get("raw_cache") or {}).get("config_sha256")
    if not pinned:
        raise ValueError("set raw_cache.config_sha256 in the config: the raw cache must be the recorded one")
    cache = RawCache(paths.raw_dir, pinned)  # a record with another hash or version raises: stop, never repair
    compare = {"train": sample_compare(dirs["train"], index["train"], cache, params, seed)}
    usable = not compare["train"]["mismatched_images"]

    def scan(with_raw: RawCache | None) -> dict[str, Any]:
        return {s: scan_split(dirs[s], index[s], with_raw, params, qa_cfg, seed) for s in dirs}

    scans = scan(cache if usable else None)
    full_mismatches = sum(s.get("raw_vs_meta_mismatched_images", 0) for s in scans.values())
    if full_mismatches:  # the sample was clean but the full pass was not: drop every raw-based number
        usable, scans = False, scan(None)

    annotations = _annotations(root, sc, Path(paths.raw_dir))
    selected = _json(root / "work" / "subset_train.json")["images"]
    yields = yield_by_instances(selected, index["train"], annotations.pop("unique_train"))
    return {
        "provenance": _provenance(paths, cfg, index, usable, n_boot),
        "raw": {
            "usable": usable,
            "config_sha256": cache.config_sha256,
            "sample": compare,
            "full_mismatches": full_mismatches,
        },
        "annotations": annotations,
        "yield": yields,
        "yield_added_estimate": extrapolate_yield(yields["per_stratum"], annotations["dry_run"]["added_by_stratum"]),
        "figures": {s: handover_figures(index[s]) for s in dirs},
        "scans": scans,
        "baselines": baseline_report(
            val_rows=val_rows,
            model_preds=preds,
            train_qa=_jsonl(dirs["train"] / "qa.jsonl"),
            prior=_train_prior(dirs["train"], index["train"]),
            val_dir=dirs["val"],
            n_boot=n_boot,
        ),
        "n_val_rows": len(val_rows),
    }


def _table(head: list[str], rows: list[list[Any]]) -> list[str]:
    def cell(v: Any) -> str:
        return "n/a" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v).replace("|", "\\|")

    return ["", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + [
        "| " + " | ".join(cell(v) for v in r) + " |" for r in rows
    ]


def _raw_lines(rep: dict[str, Any]) -> list[str]:
    raw = rep["raw"]
    lines = ["", "## 1. Raw records against meta (MEASURED)", ""]
    s = raw["sample"]["train"]
    lines.append(
        f"Sample of {s['n']} qa_train images (seed {s['seed']}): {s['mismatched_images']} differ "
        f"(fields: {s['fields'] or 'none'}). Compared: the scene rebuilt from the raw detections with the current rules "
        "against meta (used objects' uid, label, box, score, area, depth; dropped uid/label/reason; relations; stacks). "
        f"Raw `config_sha256` `{raw['config_sha256']}`."
    )
    if not raw["usable"]:
        return lines + [
            "",
            f"Images differing in the full train and val pass (0 if it was not run): {raw['full_mismatches']}.",
            "**Mismatch: the raw records are not used for any number below.**",
        ]
    for split, scan in rep["scans"].items():
        n = rep["figures"][split]["n_images"]
        lines += [
            "",
            f"All {n} {split} images compared during the scan: {scan['raw_vs_meta_mismatched_images']} differ.",
        ]
    return lines


def _annotation_lines(rep: dict[str, Any]) -> list[str]:
    a = rep["annotations"]
    lines = ["", "## 2. instance_count rejects (MEASURED, annotations only)"]
    lines += _table(
        ["split", "images", "eligible at 6", "instance_count rejects", "< 2", "7..12"],
        [
            [
                s,
                a[s]["n_images"],
                a[s]["eligible"],
                a[s]["instance_count_rejects"],
                a[s]["below_min"],
                a[s]["above_max"],
            ]
            for s in ("train", "val")
        ],
    )
    keys = sorted({k for s in ("train", "val") for k in a[s]["above_hist"]}, key=int)
    lines += _table(
        ["qualifying instances", *keys], [[s, *[a[s]["above_hist"].get(k, 0) for k in keys]] for s in ("train", "val")]
    )
    d = a["dry_run"]
    lines += [
        "",
        "## 3. Add-on selection dry run, train, max_instances 10 (MEASURED counts; nothing fetched or written)",
        "",
        f"Multiset cap and layout dedup off (D16), no class cap (n_train unbounded, D8/D19). Eligible at 10: "
        f"{d['eligible']}; already selected: {d['already_selected']}; on the near-duplicate exclusion list: "
        f"{d['excluded_near_duplicate']}; **added: {d['added']}**; remaining greedy skips: 0 (no constraint left). "
        f"Added images already in the raw cache: {d['added_already_in_raw_cache']}. The perceptual-hash "
        "near-duplicate pass needs the images, so it is NOT run here and can lower the count.",
    ]
    lines += _table(["qualifying instances", *d["added_by_n"]], [["added", *d["added_by_n"].values()]])
    lines += [
        "",
        f"`person` share of images: existing {d['person_share_existing']:.3f}, added "
        f"{d['person_share_added']:.3f}, union {d['person_share_union']:.3f}. Most frequent classes among added: "
        + ", ".join(f"{k} {v:.3f}" for k, v in d["top_classes_added"].items())
        + ".",
    ]
    hours = d["added"] * SECONDS_PER_IMAGE / 3600
    lines += ["", f"ESTIMATE: labelling the added images takes about {hours:.0f} h at {SECONDS_PER_IMAGE} s/image."]
    return lines


def _yield_lines(rep: dict[str, Any]) -> list[str]:
    y, est, d = rep["yield"], rep["yield_added_estimate"], rep["annotations"]["dry_run"]
    lines = ["", "## 4. Yield per qualifying-instance count, labelled train (MEASURED)"]
    lines += _table(
        ["n_instances", "images", "with pairs", "yield", "pairs"],
        [[n, c["images"], c["with_pairs"], c["yield"], c["pairs"]] for n, c in y["per_n"].items()],
    )
    lines += [
        "",
        f"Selected images without a meta row: {y['selected_without_meta']}.",
        "",
        f"ESTIMATE: of the {d['added']} added images about {est['low']} to {est['high']} give pairs under the "
        f"current rules, {est['from_2_to_6']} of them from the 2-6 instance images. Stratified by instance count "
        "and by the number of classes annotated exactly once (0, 1, 2 or more): n <= 6 at the measured yield of the "
        "stratum; 7-10 between a continued linear drop and the n = 6 yield held flat. The added images are the ones "
        "the multiset cap and layout dedup skipped or max_instances 6 rejected, so their yield may still differ.",
        "",
        "Yield per stratum of the labelled selection (MEASURED):",
    ]
    lines += _table(
        ["n_instances", "classes seen once", "images", "with pairs", "yield", "added images"],
        [
            [*k.split("|"), c["images"], c["with_pairs"], c["yield"], d["added_by_stratum"].get(k, 0)]
            for k, c in y["per_stratum"].items()
        ],
    )
    return lines


def _headline_lines(rep: dict[str, Any]) -> list[str]:
    """Generated from the numbers below, so a rerun never overwrites hand-written text."""
    d, est, f = rep["annotations"]["dry_run"], rep["yield_added_estimate"], rep["figures"]["train"]
    by_n = {int(k): v for k, v in d["added_by_n"].items()}
    low_n, high_n = (sum(v for n, v in by_n.items() if side(n)) for side in (lambda n: n <= 6, lambda n: n > 6))
    lines = [
        "",
        "## Headline findings",
        "",
        f"- MEASURED, raw records against meta: {'match' if rep['raw']['usable'] else 'MISMATCH, not used'}.",
        f"- MEASURED, labelled train images: {f['empty']} give no pair, {f['empty_with_relations']} of those have "
        f"relations; {f['empty_complete']} of the {f['empty']} are complete ({f['empty_with_relations_complete']} "
        "of the ones with relations). Median detections dropped, empty incomplete images: "
        f"{f['median_dropped_incomplete_empty']}.",
        f"- MEASURED, dry run: {d['added']} images added, {low_n} with 2-6 instances and {high_n} with 7-10; "
        f"{by_n.get(2, 0)} have 2. `person` share {d['person_share_added']:.3f} among added, "
        f"{d['person_share_existing']:.3f} now.",
        f"- ESTIMATE, labelled images among the added: {est['low']} to {est['high']}, of which {est['from_2_to_6']} "
        f"from 2-6 instances and {est['low'] - est['from_2_to_6']} to {est['high'] - est['from_2_to_6']} from 7-10.",
    ]
    v = rep["scans"]["train"]["variants"]
    gains = ", ".join(
        f"floor {k}: +{v[k]['newly_admitted_images']} images, +{v[k]['pairs'] - v[CURRENT]['pairs']} pairs"
        for k in v
        if k not in (CURRENT, DUPLICATE)
    )
    lines.append(f"- MEASURED (counts only, correctness not checked), train: {gains}.")
    same = rep["scans"]["train"].get("same_class")
    if same:
        cells = same["detections_band_overlap"]
        total, apart = sum(cells.values()), sum(n for k, n in cells.items() if k.endswith("|< 0.5"))
        lines.append(
            f"- MEASURED, train: {apart} of {total} low_score same-class detections that floor 0.6 ignores have IoM "
            "< 0.5 with the anchor, so they may be second objects (hand check in R1)."
        )
    return lines + _headline_baselines(rep["baselines"])


def _headline_baselines(b: dict[str, Any]) -> list[str]:
    def span(rels: tuple[str, ...], key: str) -> str:
        vals = [b["yes_no"][r][key] for r in rels if r in b["yes_no"]]
        return f"{min(vals):.3f}-{max(vals):.3f}" if vals else "n/a"

    vertical, sides = ("above", "below", "behind", "front"), ("left", "right")
    lr = b["where_left_right"]
    wr = ", ".join(f"{k} {r['model']:.3f} / {r['prior']:.3f}" for k, r in b["what_relation"].items())
    return [
        f"- MEASURED, val yes_no above/below/behind/front: model {span(vertical, 'model')}, class-pair prior "
        f"{span(vertical, 'prior')}. Left/right: model {span(sides, 'model')}, prior {span(sides, 'prior')}, "
        f"question-only {span(sides, 'question_only')}.",
        f"- MEASURED, val what_relation, model / prior (the prior is also given the object list): {wr}.",
        f"- MEASURED, val `where`: the model writes {lr['predicted']} left/right clauses in {lr['answers']} answers; "
        f"the gold has {lr['gold']}.",
    ]


def _figure_lines(rep: dict[str, Any]) -> list[str]:
    f = rep["figures"]
    lines = ["", "## 5. Handover figures re-checked (MEASURED, meta_index.csv)"]
    lines += _table(["figure", "train", "val"], [[k, f["train"][k], f["val"][k]] for k in f["train"]])
    return lines


def _floor_lines(rep: dict[str, Any]) -> list[str]:
    lines = [
        "",
        "## 6. Uniqueness floors (MEASURED counts of what the rules would emit; correctness NOT checked)",
        "",
        "Floor f: a low_score detection counts against class uniqueness only if its score >= f. 0.35 is the "
        "current rule, 0.6 ignores every low_score drop (computable from meta alone). `duplicate_only` ignores "
        "only low_score boxes of the same class with IoM >= 0.8 on a used object. Completeness rules unchanged.",
    ]
    for split, scan in rep["scans"].items():
        v = scan["variants"]
        lines += [
            "",
            f"### {split} (current-rule pair count differs from meta_index on "
            f"{scan['current_rule_count_mismatches']} images)",
        ]
        lines += _table(
            ["floor", "images with pairs", "newly admitted", "pairs", "yes_no", "where"],
            [
                [
                    k,
                    c["images_with_pairs"],
                    c["newly_admitted_images"],
                    c["pairs"],
                    c["by_type"].get("yes_no", 0),
                    c["by_type"].get("where", 0),
                ]
                for k, c in v.items()
                if k in (CURRENT, DUPLICATE) or k[0] == "0"
            ],
        )
        blocked = v["0.6"]["newly_admitted_images"]
        lines += ["", f"Empty images whose only blocker is a low_score same-class drop: {blocked}."]
        lines += _same_class_lines(scan.get("same_class"))
    return lines


def _same_class_lines(same: dict[str, Any] | None) -> list[str]:
    if not same:
        return []
    a = same["anchor_classes"]
    lines = [
        "",
        f"(image, used class) combinations: {a.get('all', 0)}; unique {a.get('unique', 0)}; another "
        f"detection at >= 0.6 (stays ambiguous) {a.get('ambiguous_at_0.6', 0)}; other detections only below 0.6 "
        f"{a.get('only_low_score_others', 0)}.",
        "",
        "Same-class detections besides the anchor, for classes with one detection at >= 0.6 (so all are "
        "low_score), by score band and by IoM with the anchor:",
    ]
    cells = same["detections_band_overlap"]
    bands = sorted({k.split("|")[0] for k in cells})
    overlaps = ["< 0.5", "0.5-0.8", ">= 0.8"]
    lines += _table(
        ["score band", *[f"IoM {o}" for o in overlaps], "images"],
        [[b, *[cells.get(f"{b}|{o}", 0) for o in overlaps], same["images_by_band"].get(b, 0)] for b in bands],
    )
    return lines


def _baseline_lines(rep: dict[str, Any]) -> list[str]:
    b = rep["baselines"]
    lines = [
        "",
        "## 7. Per-relation baselines against the model on the same val rows (MEASURED)",
        "",
        f"{rep['n_val_rows']} val pairs; agreement with rule labels, not accuracy; 95% CI over images. The "
        "class-pair prior uses train meta relation counts and no image.",
    ]

    def ci(r: dict, k: str) -> str:
        lo, hi = r[f"{k}_ci95"]
        return f"{r[k]:.3f} ({lo:.2f}-{hi:.2f})"

    for qtype, note in (
        ("yes_no", "class-pair prior: same information as the question"),
        ("what_relation", "class-pair prior is ALSO given the image's object list"),
    ):
        lines += ["", f"### {qtype} ({note})"]
        lines += _table(
            ["relation", "n", "model", "question-only", "class-pair prior"],
            [[k, r["n"], ci(r, "model"), ci(r, "question_only"), ci(r, "prior")] for k, r in b[qtype].items()],
        )
    lines += [
        "",
        f"yes_no rows whose class pair never has that relation or its inverse in train: {b['yes_no_unseen_pairs']}.",
        "",
        "### where: share of gold clauses reproduced (prior is given the gold anchor, one relation per pair)",
    ]
    lines += _table(
        ["relation", "gold clauses", "model", "question-only", "prior given anchor"],
        [
            [k, r["n"], r["model"], r["question_only"], r["prior_given_anchor"]]
            for k, r in b["where_clause_recall"].items()
        ],
    )
    return lines


def format_report(rep: dict[str, Any], today: str) -> str:
    head = [
        f"# Recovery diagnosis, R0 ({today})",
        "",
        "CPU only; nothing fetched; data root read-only. No test answers or labels were read: the test manifest ids "
        "are used only to refuse those images in qa/meta, and no raw record outside train and val ids was opened. "
        "The val2014 annotation figures in section 2 (instance_count split) cover all of val2014, images in the test "
        "manifests included; they are counts from annotations only. MEASURED = computed from files on disk by "
        "`diagnose-recovery`; ESTIMATE = extrapolation. This file is fully generated: do not edit it by hand.",
    ]
    parts = (
        _headline_lines,
        _raw_lines,
        _annotation_lines,
        _yield_lines,
        _figure_lines,
        _floor_lines,
        _baseline_lines,
    )
    body = head + [line for part in parts for line in part(rep)]
    return "\n".join(body + provenance_lines(rep["provenance"])) + "\n"


def write_report(rep: dict[str, Any], out_dir: Path, today: str | None = None) -> Path:
    today = today or datetime.date.today().isoformat()
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    path = Path(out_dir) / f"recovery-diagnosis-{today}.md"
    path.write_text(format_report(rep, today), encoding="utf-8")
    return path
