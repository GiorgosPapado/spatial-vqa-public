"""Backend and config helpers shared by `prepare-data` (labels) and `infer` (rule answers), so both use the same
detector thresholds, depth revision pin, cache_dir and config hash. Nothing loads here: the backends are lazy objects
that read their weights on the first detect()/predict() call."""

from __future__ import annotations

from pathlib import Path
from typing import Any

PIPELINE_KEYS = ("detector", "depth", "relations", "qa", "seed")


def pipeline_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """The dict prepare-data hashes into the labels manifest (config_sha256). qa.unique_ignore 'none' is left out,
    so format version "1" keeps the hash it had; any other value adds the QA format version."""
    from .data.qa import format_version

    out = {k: cfg.get(k) for k in PIPELINE_KEYS}
    if "unique_ignore" in (out["qa"] or {}):
        qa = dict(out["qa"])
        if qa["unique_ignore"] == "none":
            del qa["unique_ignore"]
        else:
            qa["format_version"] = format_version(qa["unique_ignore"])
        out["qa"] = qa
    return out


def pipeline_config_sha256(cfg: dict[str, Any]) -> str:
    from .data.assemble import config_sha256

    return config_sha256(pipeline_config(cfg))


def build_backends(cfg: dict[str, Any], root: Path, device: str | None = None) -> tuple[Any, Any]:
    """(detector, depth or None). `device` None keeps each backend's own default (prepare-data); a string
    ('cpu' / 'cuda') is passed explicitly to both and overrides depth.device from the config."""
    from .data.detect import build_detector

    det_cfg = dict(cfg.get("detector") or {})
    det_cfg.pop("name", None)
    extra = {} if device is None else {"device": device}
    detector = build_detector(
        (cfg.get("detector") or {}).get("name"),
        score_threshold=det_cfg.get("score_threshold", 0.35),
        mask_threshold=det_cfg.get("mask_threshold", 0.5),
        **extra,
    )
    depth = None
    if "depth" in cfg:  # the depth backend module is owned separately; imported only when configured
        from .data.depth import build_depth_estimator

        dcfg = dict(cfg["depth"])
        dcfg.update(extra)
        depth = build_depth_estimator(dcfg.pop("name", None), cache_dir=str(root / "weights" / "hf"), **dcfg)
    return detector, depth
