"""CLI entry: python -m spvqa <command>. Heavy stages are stubs until their phase is built."""

import argparse
from pathlib import Path

from .log_setup import setup_logging

STAGES = {
    "export-onnx": "export to ONNX with a parity check (planned: later phase)",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="spatial-vqa")
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("info", help="print resolved settings and config")
    sel = sub.add_parser("select-subset", help="choose train/val images from the COCO annotations only")
    sel.add_argument("--split", choices=["train", "val", "both"], default="both")
    sel.add_argument("--annotations-dir", default=None, help="default: <data_root>/annotations")
    sel.add_argument("--out-dir", default=None, help="default: <data_root>/work")
    sel.add_argument("--n-train", type=int, default=None)
    sel.add_argument("--n-val", type=int, default=None)
    sel.add_argument(
        "--exclude-manifest",
        action="append",
        default=[],
        metavar="PATH",
        help="switches to add-on mode (new files only): images of these manifests are never drawn; repeatable. The "
        "existing train and val subsets are always excluded",
    )
    sel.add_argument("--train-subset", default=None, help="add-on mode: default <data_root>/work/subset_train.json")
    sel.add_argument("--val-subset", default=None, help="add-on mode: default <data_root>/work/subset_val.json")
    sel.add_argument(
        "--exclusion-list", default=None, help="add-on mode: default <data_root>/manifests/exclude_near_duplicates.json"
    )
    sel.add_argument("--report-dir", default="docs/evaluation", help="add-on mode: directory of the report")
    prep = sub.add_parser("prepare-data", help="detect, estimate depth, derive relations, write samples")
    prep.add_argument("--images", required=True, help="directory of .jpg images")
    prep.add_argument("--out", required=True, help="output directory")
    prep.add_argument("--limit", type=int, default=None)
    prep.add_argument(
        "--subset", default=None, help="subset_<split>.json or test manifest: label only the images it lists"
    )
    prep.add_argument("--split", default=None, help="split name recorded in every qa record (train, val, test)")
    st = sub.add_parser("select-test", help="draw the held-out test manifest from val2014 (minus the val subset)")
    st.add_argument("--annotations-dir", default=None, help="default: <data_root>/annotations")
    st.add_argument("--val-subset", default=None, help="default: <data_root>/work/subset_val.json")
    st.add_argument("--train-subset", default=None, help="optional: also checked for disjointness")
    st.add_argument(
        "--exclude-manifest",
        action="append",
        default=[],
        metavar="PATH",
        help="an earlier test manifest whose images must not be drawn; repeatable",
    )
    st.add_argument("--out", default="splits/test_val2014.json", help="new file; an existing one is never overwritten")
    st.add_argument("--n-test", type=int, default=1000)
    st.add_argument("--seed", type=int, default=None, help="default: config seed (42)")
    qs = sub.add_parser("qa-stats", help="tabulate question types, relations, answers and completeness of a data dir")
    qs.add_argument("--data", required=True, help="prepare-data output dir (qa.jsonl, meta_index.csv)")
    qs.add_argument("--json", action="store_true", help="print JSON instead of a table")
    tr = sub.add_parser("train", help="fine-tune BLIP VQA on prepare-data outputs (recipe: train.recipe)")
    tr.add_argument(
        "--data",
        action="append",
        required=True,
        help="prepare-data output dir (qa.jsonl, manifest); repeat for more (same label version)",
    )
    tr.add_argument(
        "--images",
        action="append",
        required=True,
        help="directory with the .jpg files of those images; one per --data, in the same order",
    )
    tr.add_argument(
        "--exclude-list",
        action="append",
        default=[],
        metavar="PATH",
        help="near-dup list: its train images are left out of training; repeatable",
    )
    tr.add_argument("--val-data", default=None)
    tr.add_argument("--val-images", default=None)
    tr.add_argument(
        "--train-subset",
        action="append",
        default=None,
        help="subset_train.json (disjointness check at start); repeat for the add-on manifest",
    )
    tr.add_argument("--val-subset", default=None, help="subset_val.json (disjointness check at start)")
    tr.add_argument("--test-manifest", default=None, help="test manifest (disjointness check at start)")
    tr.add_argument(
        "--out", required=True, help="run directory: metrics.json, checkpoint_best/, checkpoint_last/, resume.pt"
    )
    tr.add_argument("--recipe", choices=["original_style", "optimized"], default=None, help="overrides train.recipe")
    tr.add_argument("--max-steps", type=int, default=None, help="stop after this many optimizer steps")
    tr.add_argument("--batch-size", type=int, default=None, help="original_style: QA pairs per batch")
    tr.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a train.* key (YAML value), e.g. --set images_per_batch=2; repeatable",
    )
    tr.add_argument("--resume", action="store_true", help="continue from <out>/resume.pt if present")
    ev = sub.add_parser("evaluate", help="exact match per question type + baselines + bootstrap CIs -> eval.json")
    ev.add_argument(
        "--checkpoint",
        action="append",
        required=True,
        help="checkpoint directory written by train; repeat to score several in ONE use of the split",
    )
    ev.add_argument("--data", required=True, help="prepare-data output dir of the split to score")
    ev.add_argument("--images", required=True, help="directory with the .jpg files of those images")
    ev.add_argument(
        "--train-data",
        action="append",
        required=True,
        help="train prepare-data dir (fits the baselines, disjointness); repeatable",
    )
    ev.add_argument(
        "--train-exclude-list",
        action="append",
        default=[],
        metavar="PATH",
        help="the near-dup lists training used; repeatable",
    )
    ev.add_argument(
        "--exclude-list",
        action="append",
        default=[],
        metavar="PATH",
        help="near-dup list: its images of --split are not scored; repeatable",
    )
    ev.add_argument(
        "--out",
        required=True,
        help="run directory: eval.json goes here (the test-scored marker lives next to the test manifest)",
    )
    ev.add_argument("--split", choices=["val", "test"], default="val")
    ev.add_argument("--allow-test", action="store_true", help="required to score the test split")
    ev.add_argument("--force", action="store_true", help="score the test split again (logged)")
    ev.add_argument(
        "--train-subset", action="append", default=None, help="subset_train.json (disjointness check); repeatable"
    )
    ev.add_argument("--val-subset", default=None, help="subset_val.json (disjointness check)")
    ev.add_argument("--test-manifest", default=None, help="test manifest (disjointness check)")
    ev.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ev.add_argument("--batch-size", type=int, default=16, help="same-length questions are batched; 1 disables")
    ev.add_argument("--bootstrap", type=int, default=1000, help="bootstrap resamples (images)")
    ev.add_argument("--num-beams", type=int, default=1, help="beam search width; 1 = greedy")
    ev.add_argument("--length-penalty", type=float, default=1.0, help="beam search only; >1 favours longer answers")
    ev.add_argument(
        "--end-bias",
        type=float,
        default=0.0,
        help="subtracted from the score of '.' and [SEP] for where / what-is-there questions; 0 = off (choose on val)",
    )
    ev.add_argument(
        "--limit",
        type=int,
        default=None,
        help="score only the first N qa pairs (smoke runs; refused with --split test)",
    )
    inf = sub.add_parser("infer", help="answer one question about one image")
    inf.add_argument("--checkpoint", required=True)
    inf.add_argument("--image", required=True)
    inf.add_argument("--question", required=True)
    inf.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    inf.add_argument(
        "--route",
        choices=["auto", "rules", "model"],
        default="auto",
        help="auto: left/right and where questions to the rules, the rest to BLIP (infer.rules_route); "
        "model: BLIP only (the old behaviour); rules: rule pipeline only",
    )
    inf.add_argument(
        "--labels-manifest",
        default=None,
        help="prepare_data.manifest.json of the labels: warn if its config hash differs from this run's pipeline",
    )
    inf.add_argument("--json", action="store_true", help="print the full result (source, evidence, provenance)")
    fd = sub.add_parser("flip-diag", help="does the answer change on a mirrored image? (val only) -> flip_diag.json")
    fd.add_argument("--checkpoint", required=True, help="checkpoint directory written by train")
    fd.add_argument("--data", required=True, help="prepare-data output dir of the val split")
    fd.add_argument("--images", required=True, help="directory with the .jpg files of those images")
    fd.add_argument("--out", required=True, help="directory: flip_diag.json goes here")
    fd.add_argument("--split", choices=["val", "test"], default="val", help="only val is accepted; test is refused")
    fd.add_argument("--test-manifest", required=True, help="refuse if any qa image is listed in this test manifest")
    fd.add_argument("--n-per-relation", type=int, default=400)
    fd.add_argument("--seed", type=int, default=None, help="default: config seed (42)")
    fd.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    fd.add_argument("--batch-size", type=int, default=16)
    rc = sub.add_parser(
        "rules-check",
        help="do the inference rules reproduce the stored val labels? parity, coverage (val only) -> rules_check.json",
    )
    rc.add_argument("--data", required=True, help="prepare-data output dir of the val split (qa.jsonl, meta/)")
    rc.add_argument("--out", required=True, help="directory: rules_check.json goes here")
    rc.add_argument("--split", choices=["val", "test"], default="val", help="only val is accepted; test is refused")
    rc.add_argument("--test-manifest", required=True, help="refuse if any qa image is listed in this test manifest")
    an = sub.add_parser(
        "analyse", help="val-only headroom report: order-only errors, set-EM/F1, yield, hybrid split (no model, no GPU)"
    )
    an.add_argument("--data", required=True, help="prepare-data output dir of the val split (qa.jsonl, meta_index.csv)")
    an.add_argument("--predictions", required=True, help="predictions_val.jsonl written by evaluate")
    an.add_argument("--test-manifest", required=True, help="refuse if any image is listed in this test manifest")
    an.add_argument("--out", default="docs/evaluation", help="directory for headroom-val-<date>.md")
    an.add_argument("--split", choices=["val", "test"], default="val", help="only val is accepted; test is refused")
    rc.add_argument("--unique-ignore", default=None, help="overrides qa.unique_ignore (match the labels in --data)")
    _add_diagnose_parser(sub)
    _add_relabel_parsers(sub)
    _add_near_dup_parser(sub)
    _add_probe_parser(sub)
    for stage, text in STAGES.items():
        sub.add_parser(stage, help=text)
    return parser


def _add_diagnose_parser(sub: argparse._SubParsersAction) -> None:
    dr = sub.add_parser(
        "diagnose-recovery",
        help="R0: why images give no pair, add-on dry run, raw records, priors (read-only, no GPU, no network)",
    )
    dr.add_argument("--test-manifest", required=True, help="its images are refused; nothing of the test split is read")
    dr.add_argument("--raw-dir", default=None, help="default: <data_root>/work/raw/<detector>_<depth>")
    dr.add_argument("--predictions", default=None, help="default: <data_root>/runs/full/eval_val/predictions_val.jsonl")
    dr.add_argument("--out", default="docs/evaluation", help="directory for recovery-diagnosis-<date>.md")


def _add_relabel_parsers(sub: argparse._SubParsersAction) -> None:
    rl = sub.add_parser(
        "relabel", help="rebuild meta/ and qa.jsonl from stored meta or raw records into a NEW folder (no GPU)"
    )
    rl.add_argument("--source", choices=["meta", "raw"], required=True)
    rl.add_argument("--data", default=None, help="meta source: prepare-data folder to relabel")
    rl.add_argument("--subset", default=None, help="raw source: subset_<split>.json or test manifest listing images")
    rl.add_argument("--raw-dir", default=None, help="default: <data_root>/work/raw/<detector>_<depth>")
    rl.add_argument("--out", required=True, help="new or empty output folder")
    rl.add_argument("--split", required=True, choices=["train", "val", "test"], help="recorded in every qa record")
    rl.add_argument("--unique-ignore", default=None, help="overrides qa.unique_ignore")
    rl.add_argument(
        "--test-manifest",
        action="append",
        default=[],
        metavar="PATH",
        help="required unless --split test: refuse its images; repeatable",
    )
    ur = sub.add_parser(
        "uniqueness-report", help="R1 on relabelled val folders: counts, parity, equality, hand-check sheet"
    )
    ur.add_argument("--base", required=True, help="current val labels (format 1)")
    ur.add_argument("--variant", action="append", required=True, metavar="LABEL=DIR", help="relabelled folder")
    ur.add_argument("--equal", action="append", default=[], metavar="DIR,DIR", help="folders expected to be equal")
    ur.add_argument("--sample", action="append", default=[], metavar="LABEL=N", help="hand-check size per variant")
    ur.add_argument("--images", required=True, help="val image folder")
    ur.add_argument("--sheet-dir", required=True, help="hand-check sheets and rendered images go here")
    ur.add_argument("--test-manifest", action="append", required=True, help="refuse its images; repeatable")
    ur.add_argument("--raw-dir", default=None, help="default: <data_root>/work/raw/<detector>_<depth>")
    ur.add_argument("--out", default="docs/evaluation", help="directory for uniqueness-r1-<date>.md")


def _add_near_dup_parser(sub: argparse._SubParsersAction) -> None:
    nd = sub.add_parser(
        "near-dup", help="perceptual-hash near-duplicates between image sets -> a NEW exclusion list (CPU)"
    )
    nd.add_argument(
        "--drop",
        nargs=3,
        action="append",
        required=True,
        metavar=("SPLIT", "MANIFEST", "IMAGES"),
        help="a set whose hits are excluded from SPLIT (train, val, test); repeatable",
    )
    nd.add_argument(
        "--against",
        nargs=2,
        action="append",
        required=True,
        metavar=("MANIFEST", "IMAGES"),
        help="a set compared with and never excluded; repeatable",
    )
    nd.add_argument("--out", required=True, help="new file; an existing one is never overwritten")
    nd.add_argument("--max-distance", type=int, default=6, help="max Hamming distance of 64 bits (default 6)")
    nd.add_argument("--workers", type=int, default=4, help="image reading threads")


def _add_probe_parser(sub: argparse._SubParsersAction) -> None:
    pr = sub.add_parser(
        "probe-lr",
        help="is left/right order decodable from frozen vision tokens pooled in GIVEN boxes, beyond box position? "
        "(rule-decidable pairs: separated, similar depth, uniquely named; train fit, val score)",
    )
    pr.add_argument("--train-data", required=True, help="prepare-data folder of train (meta/, qa.jsonl)")
    pr.add_argument("--train-images", required=True)
    pr.add_argument("--val-data", required=True, help="prepare-data folder of val")
    pr.add_argument("--val-images", required=True)
    pr.add_argument(
        "--test-manifest", action="append", required=True, metavar="PATH", help="refuse its images; repeatable"
    )
    pr.add_argument("--out", required=True, help="new JSON result file")
    pr.add_argument("--report", required=True, help="new markdown report file")
    pr.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    pr.add_argument("--n-train-pairs", type=int, default=4000)
    pr.add_argument("--n-val-pairs", type=int, default=1000)
    pr.add_argument("--seed", type=int, default=None, help="default: config seed (42)")
    pr.add_argument("--batch-size", type=int, default=16, help="images per vision pass")
    pr.add_argument("--bootstrap", type=int, default=1000, help="bootstrap resamples (images)")


def _probe_lr(args: argparse.Namespace) -> int:
    import json

    from transformers import BlipForQuestionAnswering, BlipProcessor

    from .evaluation.generate import resolve_device
    from .evaluation.probe import ProbeConfig, Split, run_probe

    cfg, root = _config(args)
    probe_cfg = ProbeConfig(  # built first: bad values fail before the model loads
        seed=args.seed if args.seed is not None else int(cfg.get("seed", 42)),
        n_train_pairs=args.n_train_pairs,
        n_val_pairs=args.n_val_pairs,
        n_boot=args.bootstrap,
        batch_size=args.batch_size,
    )
    device = resolve_device(args.device)  # before the model loads: a missing GPU fails at once
    name, revision = cfg["model"]["name"], cfg["model"].get("revision")
    kw = {"cache_dir": str(root / "weights" / "hf"), "revision": revision}
    processor = BlipProcessor.from_pretrained(name, **kw)
    model = BlipForQuestionAnswering.from_pretrained(name, **kw)
    report = run_probe(
        train=Split(Path(args.train_data), Path(args.train_images)),
        val=Split(Path(args.val_data), Path(args.val_images)),
        test_manifests=[Path(p) for p in args.test_manifest],
        vision_model=model.vision_model,
        image_processor=processor.image_processor,
        model_id=name,
        revision=revision,
        out_json=Path(args.out),
        report_md=Path(args.report),
        device=device,
        cfg=probe_cfg,
        data_root=root,
    )
    results = {k: round(v["accuracy"], 3) for k, v in report["results"].items()}
    summary = {"verdict": report["verdict"], "difference": report["difference"], "n": report["n"]}
    print(json.dumps({**summary, "accuracy": results}))
    return 0


def _near_dup(args: argparse.Namespace) -> int:
    import json

    from .data.near_dup import ImageSet, find_near_duplicates, write_new_list

    if Path(args.out).exists():
        raise SystemExit(f"{args.out} exists: an exclusion list is never overwritten, choose a new --out")
    drop = [ImageSet(Path(m), Path(d), split) for split, m, d in args.drop]
    against = [ImageSet(Path(m), Path(d)) for m, d in args.against]
    doc = find_near_duplicates(drop, against, args.max_distance, args.workers)
    sha = write_new_list(doc, Path(args.out))
    meta = doc["meta"]
    print(json.dumps({"n_images": meta["n_images"], "n_excluded": meta["n_excluded"], "sha256": sha}))
    return 0


def _with_unique_ignore(cfg: dict, value: str | None) -> dict:
    return cfg if value is None else {**cfg, "qa": {**(cfg.get("qa") or {}), "unique_ignore": value}}


def _raw_cache(cfg: dict, root: Path, raw_dir: str | None):
    from .data.raw_cache import RawCache

    path = Path(raw_dir) if raw_dir else root / "work" / "raw" / f"{cfg['detector']['name']}_{cfg['depth']['name']}"
    pinned = (cfg.get("raw_cache") or {}).get("config_sha256")
    if not pinned:
        raise SystemExit("raw_cache.config_sha256 is not set in the config")
    return RawCache(path, pinned)


def _relabel(args: argparse.Namespace) -> int:
    from .data.relabel import MetaSource, RawSource, relabel
    from .data.relations import RelationParams
    from .data.subset import load_split_images

    cfg, root = _config(args)
    cfg = _with_unique_ignore(cfg, args.unique_ignore)
    if args.source == "meta":
        if not args.data:
            raise SystemExit("relabel --source meta needs --data")
        listing = Path(args.data) / "meta_index.csv"
        import csv

        with open(listing, encoding="utf-8", newline="") as fh:
            ids = [row["image_id"] for row in csv.DictReader(fh)]
        source = MetaSource(Path(args.data), cfg)
    else:
        if not args.subset:
            raise SystemExit("relabel --source raw needs --subset")
        listing = Path(args.subset)
        ids = [Path(i["file_name"]).stem for i in load_split_images(listing)]
        source = RawSource(_raw_cache(cfg, root, args.raw_dir), RelationParams.from_config(cfg.get("relations")))
    if args.split != "test":
        if not args.test_manifest:
            raise SystemExit("--test-manifest is required unless --split test")
        test = {Path(i["file_name"]).stem for p in args.test_manifest for i in load_split_images(Path(p))}
        if hit := sorted(test & set(ids)):
            raise SystemExit(f"{len(hit)} images are in a test manifest (e.g. {hit[:3]}): refused for {args.split}")
    stats = relabel(source, ids, Path(args.out), cfg=cfg, split=args.split, inputs=[listing])
    if args.split == "test":  # no label statistics of the test split are shown
        stats = {k: stats[k] for k in ("images", "source", "qa_format_version")}
    print(stats)
    return 0


def _uniqueness_report(args: argparse.Namespace) -> int:
    import datetime

    from .evaluation import uniqueness as u
    from .evaluation.provenance import display_path

    cfg, root = _config(args)
    base, manifests = Path(args.base), [Path(p) for p in args.test_manifest]
    variants = {k: Path(v) for k, v in (x.split("=", 1) for x in args.variant)}
    sheet_dir, seed = Path(args.sheet_dir), int(cfg.get("seed", 42))
    counts, parity = u.evaluate_variants(base, variants, cfg, manifests, sheet_dir / "rules_check")
    equality = [u.compare_folders(*map(Path, pair.split(",", 1))) for pair in args.equal]
    cache = _raw_cache(cfg, root, args.raw_dir)
    checks = []
    for label, n in (x.split("=", 1) for x in args.sample):
        h = u.hand_check(variants[label], u.Sample(label, int(n)), seed, cache, Path(args.images), sheet_dir)
        checks.append({**h, "sheet_display": display_path(Path(h["sheet"]), root)})
    params = {"seed": seed, "qa": cfg.get("qa"), "relations": cfg.get("relations"), "samples": args.sample}
    params["raw_cache_config_sha256"] = cache.config_sha256
    date = datetime.date.today().isoformat()
    report = {"date": date, "seed": seed, "counts": counts, "parity": parity, "equality": equality}
    report["hand_check"] = checks
    report["provenance"] = u.report_provenance(base, variants, manifests, root, params)
    path = Path(args.out) / f"uniqueness-r1-{date}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(u.render_report(report), encoding="utf-8", newline="\n")
    print(path)
    return 0 if all(p["parity"] == 1.0 for p in parity.values()) else 2


def run_stage(stage: str) -> None:
    raise NotImplementedError(f"'{stage}' is not implemented yet: {STAGES[stage]}")


def _config(args: argparse.Namespace) -> tuple[dict, Path]:
    from .config import get_settings, load_config

    cfg = load_config(Path(args.config) if args.config else None)
    return cfg, get_settings().data_root


def _select_addon(args: argparse.Namespace) -> int:
    from .data.addon import AddonPaths, ExpandConfig, run_addon
    from .data.subset import SubsetConfig
    from .evaluation.addon_report import report_path, write_report

    if args.split != "both" or args.n_train is not None or args.n_val is not None:
        raise SystemExit("--split, --n-train and --n-val do not apply with --exclude-manifest (add-on mode)")
    if (target := report_path(Path(args.report_dir))).exists():  # before any manifest is written
        raise SystemExit(f"{target} exists: a report is never overwritten, choose another --report-dir")
    cfg, root = _config(args)
    paths = AddonPaths(
        annotations_dir=Path(args.annotations_dir) if args.annotations_dir else root / "annotations",
        out_dir=Path(args.out_dir) if args.out_dir else root / "work",
        train_subset=Path(args.train_subset) if args.train_subset else root / "work" / "subset_train.json",
        val_subset=Path(args.val_subset) if args.val_subset else root / "work" / "subset_val.json",
        exclude_manifests=tuple(Path(p) for p in args.exclude_manifest),
        exclusion_list=Path(args.exclusion_list or root / "manifests" / "exclude_near_duplicates.json"),
        data_root=root,
    )
    sc = SubsetConfig.from_config({"seed": cfg.get("seed", 42), **(cfg.get("subset") or {})})
    res = run_addon(paths, sc, ExpandConfig.from_config(cfg.get("subset_expand")))
    report = write_report(res, paths, Path(args.report_dir))
    print({k: len(v) for k, v in res["images"].items()}, "->", paths.out_dir)
    print(report)
    return 0


def _select_subset(args: argparse.Namespace) -> int:
    from .data.subset import SubsetConfig, run_selection

    if args.exclude_manifest:
        return _select_addon(args)
    cfg, root = _config(args)
    sc = SubsetConfig.from_config({"seed": cfg.get("seed", 42), **(cfg.get("subset") or {})})
    if args.n_train is not None:
        sc.n_train = args.n_train
    if args.n_val is not None:
        sc.n_val = args.n_val
    splits = ("train", "val") if args.split == "both" else (args.split,)
    ann = Path(args.annotations_dir) if args.annotations_dir else root / "annotations"
    out = Path(args.out_dir) if args.out_dir else root / "work"
    res = run_selection(ann, out, sc, splits)
    for split, r in res.items():
        print(split, "selected", r["meta"]["selected"], "of", r["meta"]["n_eligible"], "eligible")
    return 0


def _select_test(args: argparse.Namespace) -> int:
    import json

    from . import lineage
    from .data.subset import SubsetConfig, assert_disjoint, load_split_images, select_test

    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists: a test manifest is never overwritten, choose a new --out")
    cfg, root = _config(args)
    sc = SubsetConfig.from_config({"seed": cfg.get("seed", 42), **(cfg.get("subset") or {})})
    path = (Path(args.annotations_dir) if args.annotations_dir else root / "annotations") / "instances_val2014.json"
    val_path = Path(args.val_subset) if args.val_subset else root / "work" / "subset_val.json"
    with open(path, encoding="utf-8") as fh:
        coco = json.load(fh)
    val = load_split_images(val_path)
    seed = args.seed if args.seed is not None else int(cfg.get("seed", 42))
    # keyed by <folder>/<file>: two earlier manifests share a file name, and no host path goes into the manifest
    exclude, excluded = {}, []
    for p in (Path(x).resolve() for x in args.exclude_manifest):
        name = f"{p.parent.name}/{p.name}"
        exclude[name] = load_split_images(p)
        excluded.append({"name": name, "sha256": lineage.file_sha256(p), "n": len(exclude[name])})
    manifest = select_test(coco, val, args.n_test, seed, sc, lineage.file_sha256(path), exclude)
    manifest["val_subset_sha256"] = lineage.file_sha256(val_path)
    manifest["excluded_manifests"] = excluded
    train = load_split_images(Path(args.train_subset)) if args.train_subset else []
    assert_disjoint(train, val, manifest["images"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(manifest, indent=1) + "\n")
    print("test", manifest["n"], "of", manifest["pool_size"], "pool ->", out)
    return 0


def _prepare_data(args: argparse.Namespace) -> int:
    from .data.assemble import assemble
    from .data.relations import RelationParams
    from .data.qa import QAConfig, emit_qa
    from .pipeline import build_backends, pipeline_config

    cfg, root = _config(args)
    detector, depth = build_backends(cfg, root)
    images = sorted(Path(args.images).glob("*.jpg"))
    inputs = None
    if args.subset:
        from .data.subset import load_split_images

        wanted = {i["file_name"] for i in load_split_images(Path(args.subset))}
        images = [p for p in images if p.name in wanted]
        if missing := wanted - {p.name for p in images}:
            print(f"warning: {len(missing)} of {len(wanted)} subset images not found in --images")
        if not images:
            raise SystemExit(f"no image in {args.images} matches {args.subset}")
        inputs = [Path(args.subset)]
    images = images[: args.limit]
    hashes = Path(args.images) / "images_sha256.json"  # written by scripts/fetch_images.py
    if hashes.exists():
        inputs = (inputs or []) + [hashes]
    stats = assemble(
        images,
        Path(args.out),
        params=RelationParams.from_config(cfg.get("relations")),
        detector=detector,
        depth=depth,
        emit=emit_qa(QAConfig.from_config(cfg.get("qa"))),
        emit_name="qa",
        seed=int(cfg.get("seed", 42)),
        config=pipeline_config(cfg),
        split=args.split,
        inputs=inputs,
    )
    print(stats)
    return 0


def _manifests(args: argparse.Namespace) -> dict:
    """Split manifests for the disjointness check; train may be a list (base subset + add-on)."""
    out: dict = {"train": [Path(p) for p in args.train_subset]} if args.train_subset else {}
    return out | {k: Path(v) for k, v in (("val", args.val_subset), ("test", args.test_manifest)) if v}


def _train(args: argparse.Namespace) -> int:
    from .training.run import train

    cfg, root = _config(args)
    import yaml

    extra = {k: yaml.safe_load(v) for k, v in (kv.split("=", 1) for kv in args.set)}
    manifests = _manifests(args)
    overrides = {
        **extra,
        "max_steps": args.max_steps,
        "batch_size": args.batch_size,
        "resume": True if args.resume else None,
    }
    metrics = train(
        cfg,
        root,
        data_dir=[Path(d) for d in args.data],
        images_dir=[Path(d) for d in args.images],
        exclude_lists=[Path(p) for p in args.exclude_list],
        out_dir=Path(args.out),
        val_data_dir=Path(args.val_data) if args.val_data else None,
        val_images_dir=Path(args.val_images) if args.val_images else None,
        recipe=args.recipe,
        overrides=overrides,
        manifests=manifests,
    )
    print(
        {
            k: metrics.get(k)
            for k in (
                "status",
                "recipe",
                "steps",
                "s_per_step",
                "pairs_per_s",
                "loss_first",
                "loss_last",
                "torch_max_allocated_mib",
                "best",
            )
        }
    )
    return 0 if metrics["status"] == "ok" else 2


def _evaluate(args: argparse.Namespace) -> int:
    import json

    from .evaluation.generate import Decoding
    from .evaluation.run import evaluate

    decoding = Decoding(args.num_beams, args.length_penalty, args.end_bias)
    cfg, _ = _config(args)
    manifests = _manifests(args)
    res = evaluate(
        checkpoint=[Path(c) for c in args.checkpoint],
        data_dir=Path(args.data),
        images_dir=Path(args.images),
        train_data_dir=[Path(d) for d in args.train_data],
        exclude_lists=[Path(p) for p in args.exclude_list],
        train_exclude_lists=[Path(p) for p in args.train_exclude_list],
        out_dir=Path(args.out),
        split=args.split,
        allow_test=args.allow_test,
        force=args.force,
        manifests=manifests,
        device=args.device,
        batch_size=args.batch_size,
        n_boot=args.bootstrap,
        seed=int(cfg.get("seed", 42)),
        limit=args.limit,
        decoding=decoding,
    )
    for label, one in (res.get("checkpoints") or {None: res}).items():
        summary = {
            "split": one["split"],
            "n_pairs": one["n_pairs"],
            "model": one["model"]["all"]["macro"],
            "baselines": {n: b["all"]["macro"] for n, b in one["baselines"].items()},
        }
        print(json.dumps({"checkpoint": label, **summary} if label else summary))
    return 0


def _flip_diag(args: argparse.Namespace) -> int:
    from .evaluation.flip_diag import flip_diag

    cfg, _ = _config(args)
    report = flip_diag(
        checkpoint=Path(args.checkpoint),
        data_dir=Path(args.data),
        images_dir=Path(args.images),
        out_dir=Path(args.out),
        split=args.split,
        test_manifest=Path(args.test_manifest),
        n_per_relation=args.n_per_relation,
        seed=args.seed if args.seed is not None else int(cfg.get("seed", 42)),
        device=args.device,
        batch_size=args.batch_size,
    )
    for rel, s in report["relations"].items():
        print(rel, {k: round(v, 3) for k, v in s.items()})
    return 0


def _rules_check(args: argparse.Namespace) -> int:
    import json
    import sys

    from .evaluation.rules_check import rules_check

    cfg, _ = _config(args)
    cfg = _with_unique_ignore(cfg, args.unique_ignore)
    report = rules_check(
        data_dir=Path(args.data),
        out_dir=Path(args.out),
        test_manifest=Path(args.test_manifest),
        split=args.split,
        cfg=cfg,
    )
    summary = {k: report[k] for k in ("note", "rules_version", "route_counts_by_type")}
    summary["parity"] = {k: v for k, v in report["parity"].items() if k != "mismatches"}
    summary["coverage_shares"] = report["coverage_left_right_yes_no"]["shares"]
    summary["n_images_missing_meta"] = report["rounding_sensitivity"]["n_images_missing_meta"]
    print(json.dumps(summary))
    for w in report["warnings"]:
        print(f"warning: {w}", file=sys.stderr)
    if report["parity"]["vacuous"]:
        print(
            "rules-check: no row was routed to the rules (empty qa, infer.rules_route off, or nothing parses); "
            "parity is vacuous, not a pass",
            file=sys.stderr,
        )
        return 2
    if summary["n_images_missing_meta"]:
        print(f"rules-check: {summary['n_images_missing_meta']} images have no meta file", file=sys.stderr)
        return 2
    return 0 if report["parity"]["parity"] == 1.0 else 2


def _analyse(args: argparse.Namespace) -> int:
    import json

    from .evaluation.analysis import analyse, write_report

    cfg, root = _config(args)
    report = analyse(
        data_root=root,
        data_dir=Path(args.data),
        predictions=Path(args.predictions),
        test_manifest=Path(args.test_manifest),
        split=args.split,
        rules_route=(cfg.get("infer") or {}).get("rules_route", "leftright"),
    )
    path = write_report(report, Path(args.out))
    o = report["order_only"]
    print(
        json.dumps(
            {"note": report["note"], "report": str(path), "order_only": {k: v for k, v in o.items() if k != "per_type"}}
        )
    )
    return 0


def _diagnose_recovery(args: argparse.Namespace) -> int:
    from .evaluation.recovery_report import Paths, diagnose, write_report

    cfg, root = _config(args)
    raw = root / "work" / "raw" / f"{cfg['detector']['name']}_{cfg['depth']['name']}"
    paths = Paths(
        data_root=root,
        raw_dir=Path(args.raw_dir) if args.raw_dir else raw,
        predictions=Path(args.predictions) if args.predictions else root / "runs/full/eval_val/predictions_val.jsonl",
        test_manifest=Path(args.test_manifest),
    )
    report = diagnose(paths, cfg)
    print(write_report(report, Path(args.out)))
    return 0 if report["raw"]["usable"] else 2


def _infer(args: argparse.Namespace) -> int:
    import json

    from .evaluation.hybrid import format_text
    from .evaluation.run import infer

    cfg, root = _config(args)
    res = infer(
        checkpoint=Path(args.checkpoint),
        image=Path(args.image),
        question=args.question,
        device=args.device,
        route=args.route,
        cfg=cfg,
        root=root,
        labels_manifest=Path(args.labels_manifest) if args.labels_manifest else None,
    )
    print(json.dumps(res.as_dict(), indent=1, ensure_ascii=False) if args.json else format_text(res))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)
    if args.command == "info":
        from .config import get_settings, load_config

        print(get_settings().model_dump())
        print(load_config(Path(args.config) if args.config else None))
        return 0
    if args.command == "select-subset":
        return _select_subset(args)
    if args.command == "select-test":
        return _select_test(args)
    if args.command == "prepare-data":
        return _prepare_data(args)
    if args.command == "qa-stats":
        import json

        from .data.qa_stats import format_stats, qa_stats

        stats = qa_stats(Path(args.data))
        print(json.dumps(stats, indent=1) if args.json else format_stats(stats))
        return 0
    if args.command == "train":
        return _train(args)
    if args.command == "evaluate":
        return _evaluate(args)
    if args.command == "flip-diag":
        return _flip_diag(args)
    if args.command == "rules-check":
        return _rules_check(args)
    if args.command == "analyse":
        return _analyse(args)
    if args.command == "diagnose-recovery":
        return _diagnose_recovery(args)
    if args.command == "relabel":
        return _relabel(args)
    if args.command == "uniqueness-report":
        return _uniqueness_report(args)
    if args.command == "infer":
        return _infer(args)
    if args.command == "near-dup":
        return _near_dup(args)
    if args.command == "probe-lr":
        return _probe_lr(args)
    run_stage(args.command)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
