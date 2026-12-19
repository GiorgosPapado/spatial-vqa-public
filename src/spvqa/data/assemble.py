"""Shared data assembly: image -> detections + depth -> Scene (relations.py) -> per-image meta files.

The repo-specific generator (captions.py or qa.py) is passed in as `emit(scene, image_id, seed) -> list[dict]`,
so this module is identical in both repos. Outputs under out_dir:
  meta/<id>.json        full scene (used objects with depth, dropped objects, relations, stacks, n_detected/n_used),
                        the run config hash and the image's samples; written last, so it marks the image as done
  meta/<id>_meta.csv    original-style class_names;object_uids;spatial_relationships rows
  meta_index.csv        one row per image: counts and status
  <emit_name>.jsonl     generated samples
  prepare_data.manifest.json   config, config hash, seed, counts, sha256 of every output file
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any, Callable, Protocol

from .. import lineage
from .detect import Detection, Detector
from .relations import RelationParams, Scene, SceneObject, build_scene, scene_to_dict
from .text import display_name

log = logging.getLogger(__name__)
IGNORED_LABELS = {"N/A", "__background__"}
Emit = Callable[[Scene, str, int], list[dict]]


class DepthEstimator(Protocol):
    """Anything with predict(PIL image) -> (H, W) array of depth in metres (see the depth backend module)."""

    def predict(self, image: Any) -> Any: ...


def mean_depth_in_mask(depth: Any, mask: Any = None, box: tuple[float, float, float, float] | None = None) -> float:
    """Mean of the finite depth values under a boolean mask (nearest-neighbour resize of the MASK if its size
    differs from the depth map). Falls back to the box region when the mask is missing or empty; nan if nothing
    usable is left."""
    import numpy as np

    depth = np.asarray(depth, dtype=np.float32)
    h, w = depth.shape
    sel = None
    if mask is not None:
        m = np.asarray(mask).astype(bool)
        if m.shape != (h, w):
            ys = (np.arange(h) * m.shape[0] // h).clip(0, m.shape[0] - 1)
            xs = (np.arange(w) * m.shape[1] // w).clip(0, m.shape[1] - 1)
            m = m[np.ix_(ys, xs)]
        if m.any():
            sel = m
    if sel is None and box is not None:
        x0, y0, x1, y1 = (int(round(v)) for v in box)
        sel = np.zeros((h, w), dtype=bool)
        sel[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = True
    if sel is None:
        return float("nan")
    vals = depth[sel]
    vals = vals[np.isfinite(vals)]
    return float(vals.mean()) if vals.size else float("nan")


def derive_seed(seed: int, image_id: str) -> int:
    """Per-image seed independent of processing order."""
    return int.from_bytes(hashlib.sha256(f"{seed}:{image_id}".encode()).digest()[:8], "big")


def config_sha256(cfg: Any) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()


def detections_to_objects(dets: list[Detection], depth_map: Any) -> list[SceneObject]:
    """uid = position in the detector output. area = mask pixels (box area if no mask). A depth that is not
    finite becomes None, which makes the depth based rules skip that object."""
    import math

    objs = []
    for uid, d in enumerate(dets):
        if d.label in IGNORED_LABELS:
            continue
        area = float(d.mask.sum()) if d.mask is not None else (d.box_xyxy[2] - d.box_xyxy[0]) * (
            d.box_xyxy[3] - d.box_xyxy[1])
        depth = mean_depth_in_mask(depth_map, d.mask, d.box_xyxy) if depth_map is not None else None
        if depth is not None and not math.isfinite(depth):
            depth = None
        objs.append(SceneObject(uid, d.label, tuple(d.box_xyxy), area, depth, d.score))
    return objs


def analyse_image(image: Any, detector: Detector, depth: DepthEstimator | None, params: RelationParams,
                  timings: dict[str, float] | None = None) -> tuple[Scene, dict[str, float]]:
    """timings, if given, accumulates wall seconds under 'detect' and 'depth' (never written to the outputs)."""
    import time

    import numpy as np

    image = image.convert("RGB")
    t0 = time.perf_counter()
    dets = detector.detect(image)
    t1 = time.perf_counter()
    dmap = depth.predict(image) if depth is not None else None
    t2 = time.perf_counter()
    if timings is not None:
        timings["detect"] = timings.get("detect", 0.0) + (t1 - t0)
        timings["depth"] = timings.get("depth", 0.0) + (t2 - t1)
    scene = build_scene(detections_to_objects(dets, dmap), image.width, image.height, params)
    stats = {}
    if dmap is not None:
        stats = {"min": float(np.min(dmap)), "median": float(np.median(dmap)), "max": float(np.max(dmap)),
                 "mean": float(np.mean(dmap)), "finite": bool(np.isfinite(dmap).all())}
    return scene, stats


def meta_rows(scene: Scene) -> list[list[str]]:
    """Original-style rows: class_names;object_uids;relationship (right/left/... , h_stack/v_stack/z_stack, solo)."""
    by_uid = {o.uid: display_name(o.label) for o in scene.used}
    rows: list[list[str]] = []
    if scene.solo and scene.used:
        rows.append([by_uid[scene.used[0].uid], str(scene.used[0].uid), "solo"])
    for r in scene.relations:
        if by_uid[r.subj] != by_uid[r.obj]:
            rows.append([f"{by_uid[r.subj]};{by_uid[r.obj]}", f"{r.subj};{r.obj}", r.rel])
    for s in scene.stacks:
        rows.append([";".join([display_name(s.label)] * len(s.uids)), ";".join(map(str, s.uids)), f"{s.kind}_stack"])
    return rows


def write_scene(meta_dir: Path, image_id: str, scene: Scene, depth_stats: dict[str, float],
                run_hash: str | None = None, samples: list[dict] | None = None) -> None:
    meta_dir.mkdir(parents=True, exist_ok=True)
    data = scene_to_dict(scene)
    data["image_id"] = image_id
    data["depth_map"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in depth_stats.items()}
    if run_hash is not None:
        data["run_config_sha256"] = run_hash
        data["samples"] = samples or []
    with open(meta_dir / f"{image_id}_meta.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["class_names", "object_uids", "spatial_relationships"])
        w.writerows(meta_rows(scene))
    tmp = meta_dir / f"{image_id}.json.part"   # the json is the done-marker: written last and atomically
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(meta_dir / f"{image_id}.json")


def _check_resumable(meta_dir: Path, run_hash: str) -> None:
    """Refuse to continue in an out_dir written with a different config (or by a version without the hash)."""
    for p in sorted(meta_dir.glob("*.json")) if meta_dir.is_dir() else []:
        if json.loads(p.read_text(encoding="utf-8")).get("run_config_sha256") != run_hash:
            raise ValueError(f"{p} was written with a different config; use a new --out (or delete the old one)")


def _outputs_digest(out_dir: Path) -> dict[str, str]:
    skip = {"prepare_data.manifest.json"}
    return {p.relative_to(out_dir).as_posix(): lineage.file_sha256(p)
            for p in sorted(out_dir.rglob("*")) if p.is_file() and p.name not in skip}


def assemble(images: list[Path], out_dir: Path, *, params: RelationParams, detector: Detector,
             depth: DepthEstimator | None, emit: Callable[[Scene, str, int], list[dict]], emit_name: str,
             seed: int, config: dict[str, Any], split: str | None = None,
             inputs: list[Path] | None = None) -> dict[str, Any]:
    from PIL import Image

    out_dir.mkdir(parents=True, exist_ok=True)
    run_hash = config_sha256(config)
    _check_resumable(out_dir / "meta", run_hash)
    index_rows, samples = [], []
    stats = {"images": 0, "with_samples": 0, "solo": 0, "incomplete": 0, "samples": 0, "resumed": 0}
    timings: dict[str, float] = {}
    t_start = time.perf_counter()
    for path in sorted(images):
        image_id = path.stem
        done = out_dir / "meta" / f"{image_id}.json"
        if done.exists():   # finished by an earlier run with this same config: reuse it
            prev = json.loads(done.read_text(encoding="utf-8"))
            out = prev["samples"]
            counts = [prev["n_detected"], prev["n_eligible"], prev["n_used"], len(prev["relations"]),
                      len(prev["stacks"]), int(prev["solo"]), int(prev["complete"])]
            stats["resumed"] += 1
        else:
            with Image.open(path) as im:
                scene, dstats = analyse_image(im, detector, depth, params, timings)
            out = emit(scene, image_id, derive_seed(seed, image_id))
            write_scene(out_dir / "meta", image_id, scene, dstats, run_hash, out)
            counts = [scene.n_detected, scene.n_eligible, scene.n_used, len(scene.relations), len(scene.stacks),
                      int(scene.solo), int(scene.complete)]
        samples += [{**r, "split": split} for r in out] if split else out
        stats["images"] += 1
        stats["with_samples"] += bool(out)
        stats["solo"] += counts[5]
        stats["incomplete"] += not counts[6]
        stats["samples"] += len(out)
        index_rows.append([image_id, *counts, len(out)])
        log.info("%s: detected=%d used=%d relations=%d samples=%d", image_id, counts[0], counts[2], counts[3], len(out))
    with open(out_dir / "meta_index.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["image_id", "n_detected", "n_eligible", "n_used", "n_relations", "n_stacks", "solo",
                    "complete", "n_samples"])
        w.writerows(index_rows)
    with open(out_dir / f"{emit_name}.jsonl", "w", encoding="utf-8") as fh:
        for s in samples:
            fh.write(json.dumps(s, ensure_ascii=False) + "\n")
    stats["timings_s"] = {"detect": round(timings.get("detect", 0.0), 2), "depth": round(timings.get("depth", 0.0), 2),
                          "total": round(time.perf_counter() - t_start, 2)}
    try:
        import torch
        if torch.cuda.is_available():
            stats["gpu_peak_mem_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    except ImportError:
        pass
    stats["outputs_sha256"] = hashlib.sha256(json.dumps(_outputs_digest(out_dir), sort_keys=True).encode()).hexdigest()
    lineage.write_manifest(out_dir, "prepare_data", config=config, seed=seed, metrics=stats, inputs=inputs)
    return stats
