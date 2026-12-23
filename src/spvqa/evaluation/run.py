"""`evaluate` and `infer` commands: guards, generation, scoring, eval.json."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import metrics
from .generate import Decoding

log = logging.getLogger(__name__)
TEST_SCORED = "test_scored.json"


def marker_path(test_manifest: Path) -> Path:
    """Marker next to the test manifest, named by the manifest's sha256: a new --out does not reset it, a changed
    manifest (a different test set) gets its own. A guard against accidents, not tamper-proof (delete the file or
    use --force and nothing stops you)."""
    from .. import lineage

    return Path(test_manifest).with_name(f"test_scored_{lineage.file_sha256(Path(test_manifest))[:16]}.json")


def check_split_use(
    split: str,
    manifests: dict[str, Path],
    allow_test: bool,
    force: bool,
    limit: int | None = None,
    decoding: Decoding | None = None,
) -> Path | None:
    """Test data is scored once, in full, and only when asked for. Raises before anything is loaded.
    A forced re-score must use the decoding already recorded, so decoding cannot be tuned on test.
    Returns the marker path for the test split, else None."""
    if split not in ("val", "test"):
        raise ValueError(f"--split must be val or test, got {split!r}")
    if split != "test":
        return None
    if not allow_test:
        raise PermissionError("refusing to score the test split: pass --allow-test to do it on purpose")
    if "test" not in manifests:
        raise ValueError("--split test requires --test-manifest (the guard and the disjointness check need it)")
    if limit:
        raise ValueError("--limit cannot be combined with --split test: a partial test score would use up the test set")
    marker = marker_path(manifests["test"])
    if marker.exists() and not force:
        raise PermissionError(f"the test split was already scored ({marker}); pass --force to score it again")
    if marker.exists():
        greedy, want = Decoding().as_dict(), (decoding or Decoding()).as_dict()
        uses = json.loads(marker.read_text(encoding="utf-8"))["uses"]
        if any(u.get("decoding", greedy) != want for u in uses):  # a use without the key predates it: greedy
            raise PermissionError(
                f"the test split was scored with another decoding ({marker}); "
                "decoding is chosen on val, never by re-scoring test"
            )
    return marker


def record_test_use(
    marker: Path,
    manifest: Path,
    checkpoint: Path | list[Path],
    forced: bool,
    exclusion_sha256: list[str] | None = None,
    decoding: Decoding | None = None,
) -> None:
    from .. import lineage

    uses = json.loads(marker.read_text(encoding="utf-8"))["uses"] if marker.exists() else []
    use: dict[str, Any] = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if isinstance(checkpoint, list):
        use["checkpoints"] = [str(c) for c in checkpoint]
    else:
        use["checkpoint"] = str(checkpoint)
    use["forced"] = forced
    use["decoding"] = (decoding or Decoding()).as_dict()
    if exclusion_sha256:
        use["exclusion_list_sha256"] = exclusion_sha256
    uses.append(use)
    body = {"manifest": str(manifest), "manifest_sha256": lineage.file_sha256(Path(manifest)), "uses": uses}
    marker.write_text(json.dumps(body, indent=1) + "\n", encoding="utf-8")
    log.warning("TEST SPLIT SCORED (use #%d, forced=%s, checkpoint=%s)", len(uses), forced, checkpoint)


def _manifest_images(paths: Path | list[Path]) -> list[dict]:
    """Image entries of a split's manifest, or of all of them (train: base subset + add-on)."""
    from ..data.subset import load_split_images

    return [im for p in (paths if isinstance(paths, list) else [paths]) for im in load_split_images(p)]


def manifest_keys(path: Path | list[Path]) -> set[str]:
    """Names a qa row's image_id can have for a manifest entry: the file stem (what prepare-data records as
    image_id) and the COCO id."""
    keys: set[str] = set()
    for im in _manifest_images(path):
        keys.add(Path(str(im["file_name"])).stem)
        keys.add(str(im["image_id"]))
    return keys


def check_disjoint(rows: dict[str, list[dict]], manifests: dict[str, Any]) -> list[str]:
    """Row-level split checks; raises AssertionError on overlap and ValueError on missing split labels.
    rows: split name ('train', 'val', 'test') -> qa rows of that split. Always: no image id is shared between two
    row sets. With manifests: each row set must carry a matching `split` field, its image ids must all be in its
    own manifest (when given), and must not be in any other split's manifest. Returns what was checked."""
    names = [n for n in ("train", "val", "test") if n in rows]
    ids = {n: {str(r["image_id"]) for r in rows[n]} for n in names}
    checked = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            shared = ids[a] & ids[b]
            if shared:
                raise AssertionError(f"{a}/{b} qa rows share {len(shared)} image ids, e.g. {sorted(shared)[:3]}")
    checked.append("qa_image_ids")
    if not manifests:
        return checked
    keys = {n: manifest_keys(p) for n, p in manifests.items()}
    for n in names:
        labels = {r.get("split") for r in rows[n]}
        if labels != {n}:
            raise ValueError(
                f"manifests were given, so every {n} qa row needs split={n!r}; found {sorted(map(str, labels))}"
            )
        for m, k in keys.items():
            if m != n and ids[n] & k:
                raise AssertionError(f"{n} qa rows contain {len(ids[n] & k)} images listed in the {m} manifest")
        if n in keys and ids[n] - keys[n]:
            raise AssertionError(f"{n} qa rows contain {len(ids[n] - keys[n])} images not in the {n} manifest")
        checked.append(f"rows:{n}")
    from ..data.subset import assert_disjoint

    mnames = tuple(n for n in ("train", "val", "test") if n in manifests)
    assert_disjoint(*[_manifest_images(manifests[n]) for n in mnames], names=mnames)
    return checked + [f"manifest:{n}" for n in mnames]


def _read_qa(d: Path) -> list[dict]:
    from ..training.data import read_qa

    return read_qa(d)


def scoring_exclusions(split: str, manifests: dict[str, Any], lists: list[Path]) -> set[str]:
    """Image ids the near-duplicate lists exclude from the scored split. A test list must be bound to this test
    manifest, use the fixed threshold and cover train, val and both test v1 sets; a test manifest that has a list
    next to it (spvqa_near_dup_<manifest>.json) is never scored without one. Raises before anything is loaded."""
    from ..data.near_dup import TEST_AGAINST, check_coverage, load_excluded

    test = Path(manifests["test"]) if split == "test" else None
    if test is not None and not lists:
        beside = test.with_name(f"spvqa_near_dup_{test.stem}.json")
        if beside.exists():
            raise ValueError(f"{beside} exists for this test manifest: pass it as --exclude-list")
    if test is not None and lists:
        from ..config import get_settings

        for p in lists:
            check_coverage(p, get_settings().data_root, TEST_AGAINST)
    return set().union(*(load_excluded(p, split, test) for p in lists))


def checkpoint_labels(checkpoints: list[Path]) -> list[str]:
    """Output sub-folder per checkpoint: <run folder>-<checkpoint folder>. Missing or repeated ones raise."""
    if missing := [str(c) for c in checkpoints if not Path(c).is_dir()]:
        raise FileNotFoundError(f"checkpoint folders not found: {missing}")
    labels = [f"{Path(c).resolve().parent.name}-{Path(c).resolve().name}" for c in checkpoints]
    if len(set(labels)) != len(labels):
        raise ValueError(f"checkpoints must have distinct <run>/<folder> names, got {labels}")
    return labels


def _predict(
    checkpoint: Path, rows: list[dict], images_dir: Path, device: str | None, batch_size: int, decoding: Decoding
) -> tuple:
    from .generate import generate_answers, load_checkpoint, resolve_device

    dev = resolve_device(device)
    model, processor = load_checkpoint(checkpoint, dev)
    items = [(images_dir / f"{r['image_id']}.jpg", r["question"]) for r in rows]
    preds = generate_answers(model, processor, items, dev, batch_size=batch_size, decoding=decoding)
    return preds, str(dev)


def _write_result(out_dir: Path, result: dict[str, Any], rows: list[dict], preds: list[str]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    (out_dir / f"predictions_{result['split']}.jsonl").write_text(
        "\n".join(
            json.dumps(
                {
                    "image_id": r["image_id"],
                    "type": r["type"],
                    "question": r["question"],
                    "gold": r["answer"],
                    "pred": p,
                }
            )
            for r, p in zip(rows, preds)
        )
        + "\n",
        encoding="utf-8",
    )


def evaluate(
    *,
    checkpoint: Path | list[Path],
    data_dir: Path,
    images_dir: Path,
    train_data_dir: Path | list[Path],
    out_dir: Path,
    split: str = "val",
    allow_test: bool = False,
    force: bool = False,
    manifests: dict[str, Any] | None = None,
    device: str | None = None,
    batch_size: int = 16,
    n_boot: int = 1000,
    seed: int = 42,
    limit: int | None = None,
    exclude_lists: list[Path] | None = None,
    train_exclude_lists: list[Path] | None = None,
    decoding: Decoding | None = None,
) -> dict[str, Any]:
    """Score one checkpoint (files in out_dir) or a list of several in ONE use of the split (files in
    out_dir/<run>-<folder>/, plus out_dir/eval.json over all; a test use is recorded once, after every one is scored).
    exclude_lists drop images from scoring; train_data_dir and train_exclude_lists repeat what training used."""
    from ..training.data import read_train_sources

    dec = decoding or Decoding()
    marker = check_split_use(split, manifests or {}, allow_test, force, limit, dec)
    excluded = scoring_exclusions(split, manifests or {}, exclude_lists or [])
    several = isinstance(checkpoint, list) and len(checkpoint) > 1
    checkpoints = [Path(c) for c in (checkpoint if isinstance(checkpoint, list) else [checkpoint])]
    labels = checkpoint_labels(checkpoints) if several else [""]
    rows = _read_qa(data_dir)
    train = read_train_sources(train_data_dir, exclude_lists=train_exclude_lists or []).qa
    if not rows:
        raise ValueError(f"no QA pairs in {data_dir / 'qa.jsonl'}")
    wrong = {r["split"] for r in rows if r.get("split") not in (None, split)}
    if wrong:
        raise ValueError(f"--split {split} but {data_dir} holds qa records marked {sorted(wrong)}")
    from ..data.qa import check_same_label_version

    check_same_label_version({"train": train, split: rows})
    checked = check_disjoint({"train": train, split: rows}, manifests or {})
    exclusion = None
    if exclude_lists:
        from .. import lineage

        kept = [r for r in rows if r["image_id"] not in excluded]
        exclusion = {
            "list_sha256": [lineage.file_sha256(p) for p in exclude_lists],
            "n_images_listed": len(excluded),
            "n_pairs_excluded": len(rows) - len(kept),
        }
        rows = kept
        if not rows:
            raise ValueError(f"the exclusion list removes every {split} pair")
    if limit:
        rows = rows[:limit]
    base = metrics.Baselines(train)
    baselines = {
        n: metrics.score_by_completeness(rows, [base.predict(n, r) for r in rows], n_boot, seed) for n in base.names
    }
    scored = []  # nothing is written until every checkpoint is scored: a failure shows no result
    for ck in checkpoints:
        preds, dev = _predict(ck, rows, images_dir, device, batch_size, dec)
        result = {
            "split": split,
            "checkpoint": str(ck),
            "device": dev,
            "batch_size": batch_size,
            "decoding": dec.as_dict(),
            "n_pairs": len(rows),
            "disjointness_checked": checked,
            "normalisation": "lowercase, trim, drop trailing '.', collapse whitespace",
            "model": metrics.score_by_completeness(rows, preds, n_boot, seed),
            "baselines": baselines,
            "note": "agreement with rule-based labels, not with human ground truth",
        }
        if exclusion:
            result["exclusion"] = exclusion
        scored.append((result, preds))
    if split == "test":  # before the first result file: a partial write must not leave scores without a marker
        used = checkpoints if several else checkpoints[0]
        shas = exclusion["list_sha256"] if exclusion else None
        record_test_use(marker, (manifests or {})["test"], used, force, shas, dec)
    for label, (result, preds) in zip(labels, scored):
        _write_result(out_dir / label, result, rows, preds)
    out = scored[0][0]
    if several:
        out = {"split": split, "n_pairs": len(rows), "checkpoints": {k: r for k, (r, _) in zip(labels, scored)}}
        (out_dir / "eval.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return out


def build_answerer(checkpoint: Path, cfg: dict[str, Any], root: Path, device: str | None) -> Any:
    """HybridAnswerer with lazy backends; the resolved device goes explicitly to the detector, depth and BLIP."""
    from ..data.qa import QAConfig, require_online_rule
    from ..data.relations import RULES_VERSION, RelationParams
    from ..pipeline import build_backends, pipeline_config_sha256
    from .generate import load_checkpoint, resolve_device
    from .hybrid import Factories, HybridAnswerer

    qa_cfg = QAConfig.from_config(cfg.get("qa"))
    require_online_rule(qa_cfg.unique_ignore, "infer")
    dev = resolve_device(device)  # validated now: --device cuda without a GPU fails before any work
    name = str(dev)
    provenance = {
        "rules_version": RULES_VERSION,
        "pipeline_config_sha256": pipeline_config_sha256(cfg),
        "detector": (cfg.get("detector") or {}).get("name"),
        "depth": {k: (cfg.get("depth") or {}).get(k) for k in ("name", "model_id", "revision")},
        "checkpoint": str(checkpoint),
    }
    cache: dict[str, Any] = {}

    def backends() -> tuple[Any, Any]:  # one build of both, only when the first of them is needed
        if "b" not in cache:
            cache["b"] = build_backends(cfg, root, name)
        return cache["b"]

    factories = Factories(
        detector=lambda: backends()[0],
        depth=lambda: backends()[1],
        model=lambda: load_checkpoint(checkpoint, dev),
    )
    return HybridAnswerer(
        factories,
        params=RelationParams.from_config(cfg.get("relations")),
        qa_cfg=qa_cfg,
        rules_route=(cfg.get("infer") or {}).get("rules_route", "leftright"),
        device=dev,
        provenance=provenance,
    )


def infer(
    *,
    checkpoint: Path,
    image: Path,
    question: str,
    device: str | None = None,
    route: str = "auto",
    cfg: dict[str, Any] | None = None,
    root: Path | None = None,
    labels_manifest: Path | None = None,
) -> Any:
    """Answer one question about one image; returns an InferResult (source: rules | model | none).
    labels_manifest (a prepare_data.manifest.json): if its config_sha256 differs from this run's pipeline config,
    a warning is added (the rules would not reproduce the labels); nothing is refused."""
    if not Path(image).is_file():
        raise FileNotFoundError(f"image not found: {image}")
    if cfg is None or root is None:
        from ..config import get_settings, load_config

        cfg, root = cfg or load_config(None), root or get_settings().data_root
    res = build_answerer(Path(checkpoint), cfg, root, device).answer(Path(image), question, route)
    if labels_manifest is not None:
        want = json.loads(Path(labels_manifest).read_text(encoding="utf-8")).get("config_sha256")
        have = res.provenance.get("pipeline_config_sha256")
        if want != have:
            res.warnings.append(
                f"pipeline config differs from the labels manifest {labels_manifest} "
                f"(manifest {want}, now {have}); rule answers may not match how the labels were made"
            )
    return res
