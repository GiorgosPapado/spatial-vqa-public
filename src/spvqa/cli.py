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
    st.add_argument("--out", default="splits/test_val2014.json")
    st.add_argument("--n-test", type=int, default=1000)
    st.add_argument("--seed", type=int, default=None, help="default: config seed (42)")
    qs = sub.add_parser("qa-stats", help="tabulate question types, relations, answers and completeness of a data dir")
    qs.add_argument("--data", required=True, help="prepare-data output dir (qa.jsonl, meta_index.csv)")
    qs.add_argument("--json", action="store_true", help="print JSON instead of a table")
    tr = sub.add_parser("train", help="fine-tune BLIP VQA on prepare-data outputs (recipe: train.recipe)")
    tr.add_argument("--data", required=True, help="prepare-data output dir (qa.jsonl, manifest)")
    tr.add_argument("--images", required=True, help="directory with the .jpg files of those images")
    tr.add_argument("--val-data", default=None)
    tr.add_argument("--val-images", default=None)
    tr.add_argument("--train-subset", default=None, help="subset_train.json (disjointness check at start)")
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
    ev.add_argument("--checkpoint", required=True, help="checkpoint directory written by train")
    ev.add_argument("--data", required=True, help="prepare-data output dir of the split to score")
    ev.add_argument("--images", required=True, help="directory with the .jpg files of those images")
    ev.add_argument("--train-data", required=True, help="train prepare-data dir (fits the baselines, disjointness)")
    ev.add_argument(
        "--out",
        required=True,
        help="run directory: eval.json goes here (the test-scored marker lives next to the test manifest)",
    )
    ev.add_argument("--split", choices=["val", "test"], default="val")
    ev.add_argument("--allow-test", action="store_true", help="required to score the test split")
    ev.add_argument("--force", action="store_true", help="score the test split again (logged)")
    ev.add_argument("--train-subset", default=None, help="subset_train.json (disjointness check)")
    ev.add_argument("--val-subset", default=None, help="subset_val.json (disjointness check)")
    ev.add_argument("--test-manifest", default=None, help="test manifest (disjointness check)")
    ev.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ev.add_argument("--batch-size", type=int, default=16, help="same-length questions are batched; 1 disables")
    ev.add_argument("--bootstrap", type=int, default=1000, help="bootstrap resamples (images)")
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
    for stage, text in STAGES.items():
        sub.add_parser(stage, help=text)
    return parser


def run_stage(stage: str) -> None:
    raise NotImplementedError(f"'{stage}' is not implemented yet: {STAGES[stage]}")


def _config(args: argparse.Namespace) -> tuple[dict, Path]:
    from .config import get_settings, load_config

    cfg = load_config(Path(args.config) if args.config else None)
    return cfg, get_settings().data_root


def _select_subset(args: argparse.Namespace) -> int:
    from .data.subset import SubsetConfig, run_selection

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

    cfg, root = _config(args)
    sc = SubsetConfig.from_config({"seed": cfg.get("seed", 42), **(cfg.get("subset") or {})})
    path = (Path(args.annotations_dir) if args.annotations_dir else root / "annotations") / "instances_val2014.json"
    val_path = Path(args.val_subset) if args.val_subset else root / "work" / "subset_val.json"
    with open(path, encoding="utf-8") as fh:
        coco = json.load(fh)
    val = load_split_images(val_path)
    seed = args.seed if args.seed is not None else int(cfg.get("seed", 42))
    manifest = select_test(coco, val, args.n_test, seed, sc, lineage.file_sha256(path))
    train = load_split_images(Path(args.train_subset)) if args.train_subset else []
    assert_disjoint(train, val, manifest["images"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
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


def _train(args: argparse.Namespace) -> int:
    from .training.run import train

    cfg, root = _config(args)
    import yaml

    extra = {k: yaml.safe_load(v) for k, v in (kv.split("=", 1) for kv in args.set)}
    manifests = {
        k: Path(v)
        for k, v in (("train", args.train_subset), ("val", args.val_subset), ("test", args.test_manifest))
        if v
    }
    overrides = {
        **extra,
        "max_steps": args.max_steps,
        "batch_size": args.batch_size,
        "resume": True if args.resume else None,
    }
    metrics = train(
        cfg,
        root,
        data_dir=Path(args.data),
        images_dir=Path(args.images),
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

    from .evaluation.run import evaluate

    cfg, _ = _config(args)
    manifests = {
        k: Path(v)
        for k, v in (("train", args.train_subset), ("val", args.val_subset), ("test", args.test_manifest))
        if v
    }
    res = evaluate(
        checkpoint=Path(args.checkpoint),
        data_dir=Path(args.data),
        images_dir=Path(args.images),
        train_data_dir=Path(args.train_data),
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
    )
    summary = {
        "split": res["split"],
        "n_pairs": res["n_pairs"],
        "model": res["model"]["all"]["macro"],
        "baselines": {n: b["all"]["macro"] for n, b in res["baselines"].items()},
    }
    print(json.dumps(summary))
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
    if args.command == "infer":
        return _infer(args)
    run_stage(args.command)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
