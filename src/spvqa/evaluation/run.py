"""`evaluate` and `infer` commands: guards, generation, scoring, eval.json."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import metrics

log = logging.getLogger(__name__)
TEST_SCORED = "test_scored.json"


def marker_path(test_manifest: Path) -> Path:
    """Marker next to the test manifest, named by the manifest's sha256: a new --out does not reset it, a changed
    manifest (a different test set) gets its own. A guard against accidents, not tamper-proof (delete the file or
    use --force and nothing stops you)."""
    from .. import lineage

    return Path(test_manifest).with_name(f"test_scored_{lineage.file_sha256(Path(test_manifest))[:16]}.json")


def check_split_use(
    split: str, manifests: dict[str, Path], allow_test: bool, force: bool, limit: int | None = None
) -> Path | None:
    """Test data is scored once, in full, and only when asked for. Raises before anything is loaded.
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
    return marker


def record_test_use(marker: Path, manifest: Path, checkpoint: Path, forced: bool) -> None:
    from .. import lineage

    uses = json.loads(marker.read_text(encoding="utf-8"))["uses"] if marker.exists() else []
    uses.append(
        {
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "checkpoint": str(checkpoint),
            "forced": forced,
        }
    )
    body = {"manifest": str(manifest), "manifest_sha256": lineage.file_sha256(Path(manifest)), "uses": uses}
    marker.write_text(json.dumps(body, indent=1) + "\n", encoding="utf-8")
    log.warning("TEST SPLIT SCORED (use #%d, forced=%s, checkpoint=%s)", len(uses), forced, checkpoint)


def manifest_keys(path: Path) -> set[str]:
    """Names a qa row's image_id can have for a manifest entry: the file stem (what prepare-data records as
    image_id) and the COCO id."""
    from ..data.subset import load_split_images

    keys: set[str] = set()
    for im in load_split_images(path):
        keys.add(Path(str(im["file_name"])).stem)
        keys.add(str(im["image_id"]))
    return keys


def check_disjoint(rows: dict[str, list[dict]], manifests: dict[str, Path]) -> list[str]:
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
    from ..data.subset import assert_disjoint, load_split_images

    mnames = tuple(n for n in ("train", "val", "test") if n in manifests)
    assert_disjoint(*[load_split_images(manifests[n]) for n in mnames], names=mnames)
    return checked + [f"manifest:{n}" for n in mnames]


def _read_qa(d: Path) -> list[dict]:
    from ..training.data import read_qa

    return read_qa(d)


def evaluate(
    *,
    checkpoint: Path,
    data_dir: Path,
    images_dir: Path,
    train_data_dir: Path,
    out_dir: Path,
    split: str = "val",
    allow_test: bool = False,
    force: bool = False,
    manifests: dict[str, Path] | None = None,
    device: str | None = None,
    batch_size: int = 16,
    n_boot: int = 1000,
    seed: int = 42,
    limit: int | None = None,
) -> dict[str, Any]:
    marker = check_split_use(split, manifests or {}, allow_test, force, limit)
    rows, train = _read_qa(data_dir), _read_qa(train_data_dir)
    if not rows:
        raise ValueError(f"no QA pairs in {data_dir / 'qa.jsonl'}")
    wrong = {r["split"] for r in rows if r.get("split") not in (None, split)}
    if wrong:
        raise ValueError(f"--split {split} but {data_dir} holds qa records marked {sorted(wrong)}")
    checked = check_disjoint({"train": train, split: rows}, manifests or {})
    if limit:
        rows = rows[:limit]
    from .generate import load_checkpoint, resolve_device
    from .generate import generate_answers

    dev = resolve_device(device)
    model, processor = load_checkpoint(checkpoint, dev)
    preds = generate_answers(
        model,
        processor,
        [(images_dir / f"{r['image_id']}.jpg", r["question"]) for r in rows],
        dev,
        batch_size=batch_size,
    )
    base = metrics.Baselines(train)
    result = {
        "split": split,
        "checkpoint": str(checkpoint),
        "device": str(dev),
        "batch_size": batch_size,
        "n_pairs": len(rows),
        "disjointness_checked": checked,
        "normalisation": "lowercase, trim, drop trailing '.', collapse whitespace",
        "model": metrics.score_by_completeness(rows, preds, n_boot, seed),
        "baselines": {
            n: metrics.score_by_completeness(rows, [base.predict(n, r) for r in rows], n_boot, seed) for n in base.names
        },
        "note": "agreement with rule-based labels, not with human ground truth",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    (out_dir / f"predictions_{split}.jsonl").write_text(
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
    if split == "test":
        record_test_use(marker, (manifests or {})["test"], checkpoint, force)
    return result


def build_answerer(checkpoint: Path, cfg: dict[str, Any], root: Path, device: str | None) -> Any:
    """HybridAnswerer with lazy backends; the resolved device goes explicitly to the detector, depth and BLIP."""
    from ..data.qa import QAConfig
    from ..data.relations import RULES_VERSION, RelationParams
    from ..pipeline import build_backends, pipeline_config_sha256
    from .generate import load_checkpoint, resolve_device
    from .hybrid import Factories, HybridAnswerer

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
        qa_cfg=QAConfig.from_config(cfg.get("qa")),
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
