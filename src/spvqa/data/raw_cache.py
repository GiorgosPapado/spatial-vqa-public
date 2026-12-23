"""Read-only reader for the raw detection records spatial-captioning writes under the shared data root
(`work/raw/<detector>_<depth>/<image_id>.json`), and the comparison of those records with this repo's meta files.

A record holds every detection with score >= the detector threshold: {raw_version, image_id, config_sha256, width,
height, depth_stats, objects:[{uid,label,box,area,depth,score}], image_bytes}. Nothing here writes, deletes or
recomputes anything: the cache is shared. Pure Python (no torch, no images)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .assemble import IGNORED_LABELS
from .relations import RelationParams, SceneObject, build_scene, scene_to_dict

RAW_VERSION = 1
OBJECT_FIELDS = ("label", "score", "box", "mask_area", "depth")
SCENE_FIELDS = ("width", "height", "n_detected", "n_eligible", "dropped", "relations", "stacks")


class RawCacheError(ValueError):
    """The cache is not what this reader understands: stop, never repair or delete it."""


class RawCache:
    """One cache directory. Every record read must have `raw_version` 1 and the same `config_sha256` (the first
    one seen, or the expected one given)."""

    def __init__(self, directory: Path, config_sha256: str | None = None):
        self.directory = Path(directory)
        self.config_sha256 = config_sha256
        if not self.directory.is_dir():
            raise RawCacheError(f"raw cache directory not found: {self.directory}")

    def read(self, image_id: str) -> dict[str, Any]:
        path = self.directory / f"{image_id}.json"
        rec = json.loads(path.read_text(encoding="utf-8"))
        if rec.get("raw_version") != RAW_VERSION:
            raise RawCacheError(f"{path}: raw_version {rec.get('raw_version')!r}, this reader knows {RAW_VERSION}")
        if rec.get("image_id") != image_id:
            raise RawCacheError(f"{path}: holds image_id {rec.get('image_id')!r}")
        sha = rec.get("config_sha256")
        if self.config_sha256 is None:
            self.config_sha256 = sha
        if not sha or sha != self.config_sha256:
            raise RawCacheError(f"{path}: config_sha256 {sha!r} differs from {self.config_sha256!r}")
        return rec


def raw_objects(rec: dict[str, Any]) -> list[SceneObject]:
    return [
        SceneObject(o["uid"], o["label"], tuple(o["box"]), o["area"], o["depth"], o["score"])
        for o in rec["objects"]
        if o["label"] not in IGNORED_LABELS
    ]


def compare_with_meta(rec: dict[str, Any], meta: dict[str, Any], params: RelationParams) -> list[str]:
    """Rebuild the scene from the raw detections with the rules and compare it with the stored meta. Returns the
    names of the fields that differ (empty = identical at the precision meta stores)."""
    scene = build_scene(raw_objects(rec), rec["width"], rec["height"], params)
    mine = json.loads(json.dumps(scene_to_dict(scene)))  # tuples -> lists, as stored
    diff = [k for k in SCENE_FIELDS if mine[k] != meta[k]]
    if [o["uid"] for o in mine["objects"]] != [o["uid"] for o in meta["objects"]]:
        return diff + ["used_uids"]
    for name in OBJECT_FIELDS:
        if any(a[name] != b[name] for a, b in zip(mine["objects"], meta["objects"], strict=True)):
            diff.append(f"object.{name}")
    return diff
