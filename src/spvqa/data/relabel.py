"""Build qa.jsonl + meta/ again from stored data, into a NEW folder, with no detector, depth model or image.

Two sources give the same files for the same image:
  MetaSource  meta/<id>.json of an earlier prepare-data (or relabel) folder
  RawSource   the shared raw detection records (raw_cache.RawCache, read-only, pinned config hash): the scene is
              rebuilt with the relation rules, so images that never had a spatial-vqa meta can be labelled too
Meta written from raw records also carries `dropped_scores` (uid -> detector score), which a
qa.unique_ignore score floor needs. Nothing runs at import time."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Protocol

from .. import lineage
from ..pipeline import pipeline_config
from .assemble import _outputs_digest, config_sha256, derive_seed, write_scene
from .qa import QAConfig, build_qa, format_version
from .qa_answer import scene_from_meta
from .raw_cache import RawCache, raw_objects
from .relations import RelationParams, Scene, build_scene

log = logging.getLogger(__name__)
INDEX_HEADER = [
    "image_id", "n_detected", "n_eligible", "n_used", "n_relations", "n_stacks", "solo", "complete", "n_samples"
]  # fmt: skip


@dataclass(frozen=True)
class Stored:
    scene: Scene
    depth_stats: dict[str, Any]
    scores: dict[int, float] | None  # detector scores of the dropped detections, if the source has them


class Source(Protocol):
    name: str

    def load(self, image_id: str) -> Stored: ...


def drop_scores(meta: dict[str, Any]) -> dict[int, float] | None:
    stored = meta.get("dropped_scores")
    return None if stored is None else {int(uid): score for uid, score in stored.items()}


class MetaSource:
    """Stored scenes keep the relations and boxes of the run that wrote them, so the source folder's manifest must
    hold the same detector, depth and relations settings as `cfg` (the new manifest would otherwise be wrong)."""

    name = "meta"
    SAME = ("detector", "depth", "relations")

    def __init__(self, data_dir: Path, cfg: dict[str, Any]):
        self.meta_dir = Path(data_dir) / "meta"
        self.manifest = Path(data_dir) / "prepare_data.manifest.json"
        if not self.manifest.is_file():
            raise ValueError(f"{self.manifest} not found: cannot tell how the stored meta was made")
        stored = json.loads(self.manifest.read_text(encoding="utf-8")).get("config") or {}
        if differ := [k for k in self.SAME if stored.get(k) != cfg.get(k)]:
            raise ValueError(f"{self.manifest}: {', '.join(differ)} differ from the config; use --source raw")

    def load(self, image_id: str) -> Stored:
        meta = json.loads((self.meta_dir / f"{image_id}.json").read_text(encoding="utf-8"))
        return Stored(scene_from_meta(meta), meta["depth_map"], drop_scores(meta))


class RawSource:
    name = "raw"

    def __init__(self, cache: RawCache, params: RelationParams):
        self.cache, self.params = cache, params

    def load(self, image_id: str) -> Stored:
        rec = self.cache.read(image_id)
        objs = raw_objects(rec)
        scene = build_scene(objs, rec["width"], rec["height"], self.params)
        dropped = {uid for uid, _, _ in scene.dropped}
        return Stored(scene, rec["depth_stats"], {o.uid: o.score for o in objs if o.uid in dropped})


def _write_image(meta_dir: Path, image_id: str, item: Stored, run_hash: str, samples: list[dict]) -> None:
    write_scene(meta_dir, image_id, item.scene, item.depth_stats, run_hash, samples)
    if item.scores is not None:
        path = meta_dir / f"{image_id}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["dropped_scores"] = {str(uid): score for uid, score in item.scores.items()}
        path.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")


def relabel(
    source: Source,
    image_ids: Iterable[str],
    out_dir: Path,
    *,
    cfg: dict[str, Any],
    split: str | None,
    inputs: list[Path] | None = None,
) -> dict[str, Any]:
    """Writes meta/, meta_index.csv, qa.jsonl and prepare_data.manifest.json like prepare-data does. `out_dir` must
    be new or empty: existing labels are never overwritten."""
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"{out_dir} is not empty: relabel only writes new folders")
    config = pipeline_config(cfg)
    run_hash, seed = config_sha256(config), int(cfg.get("seed", 42))
    params_qa = QAConfig.from_config(cfg.get("qa"))
    out_dir.mkdir(parents=True, exist_ok=True)
    index, samples = [], []
    for image_id in sorted(image_ids):
        item = source.load(image_id)
        scene = item.scene
        qa = build_qa(scene, image_id, derive_seed(seed, image_id), params_qa, item.scores)
        _write_image(out_dir / "meta", image_id, item, run_hash, qa)
        samples += [{**r, "split": split} for r in qa] if split else qa
        index.append(
            [image_id, scene.n_detected, scene.n_eligible, scene.n_used, len(scene.relations), len(scene.stacks),
             int(scene.solo), int(scene.complete), len(qa)]
        )  # fmt: skip
        if len(index) % 2000 == 0:
            log.info("relabel: %d images", len(index))
    with open(out_dir / "meta_index.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(INDEX_HEADER)
        writer.writerows(index)
    with open(out_dir / "qa.jsonl", "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(s, ensure_ascii=False) + "\n" for s in samples)
    stats: dict[str, Any] = {
        "images": len(index),
        "with_samples": sum(row[-1] > 0 for row in index),
        "samples": len(samples),
        "source": source.name,
        "qa_format_version": format_version(params_qa.unique_ignore),
        "unique_ignore": params_qa.unique_ignore,
    }
    if isinstance(source, RawSource):
        stats["raw_cache_config_sha256"] = source.cache.config_sha256
    if isinstance(source, MetaSource):
        stats["source_manifest_sha256"] = lineage.file_sha256(source.manifest)
        inputs = [*(inputs or []), source.manifest]
    digest = json.dumps(_outputs_digest(out_dir), sort_keys=True)  # same definition as prepare-data
    stats["outputs_sha256"] = hashlib.sha256(digest.encode()).hexdigest()
    lineage.write_manifest(out_dir, "prepare_data", config=config, seed=seed, metrics=stats, inputs=inputs)
    return stats
