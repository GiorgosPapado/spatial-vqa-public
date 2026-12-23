"""R3 add-on selection (docs/plans/reach-070-macro-em.md, D8/D16/D19; `select-subset --exclude-manifest`).

Annotation-only, writes new files only. The existing train selection stays fixed and every other eligible train2014
image at `subset_expand.max_instances` is added: no multiset cap, no layout dedup, no class cap, no n_train. A val
slice of busy scenes is drawn from val2014 outside every manifest. Both are ordered by a hash of (seed, salt, id), so
any prefix is a seeded random sample. Nothing is fetched or read from the images; nothing runs at import time."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, replace
from itertools import combinations
from pathlib import Path
from typing import Any

from ..lineage import file_sha256
from .subset import Candidate, SubsetConfig, _h, assert_disjoint, candidates_from_coco, load_split_images

log = logging.getLogger(__name__)

ADDON_FILE = "spvqa_addon_train_mi10.json"
PILOT_FILE = "spvqa_addon_train_mi10_pilot{n}.json"
SLICE_FILE = "spvqa_val_mi10.json"
TRAIN, ADDON, SLICE = "train_existing", "train_addon", "val_slice"


@dataclass(frozen=True)
class ExpandConfig:
    max_instances: int = 10
    train_salt: str = "addon_mi10"
    val_slice_n: int = 500
    val_slice_min_instances: int = 7
    val_slice_salt: str = "val_mi10"
    pilot_n: int = 200

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None) -> ExpandConfig:
        cfg = cfg or {}
        return cls(**{k: cfg[k] for k in cls.__dataclass_fields__ if k in cfg})


@dataclass(frozen=True)
class AddonPaths:
    annotations_dir: Path
    out_dir: Path
    train_subset: Path
    val_subset: Path
    exclude_manifests: tuple[Path, ...]
    exclusion_list: Path
    data_root: Path


def near_duplicate_names(path: Path) -> set[str]:
    """File names on the near-duplicate exclusion list (any split). A missing file or a malformed row raises."""
    rows = json.loads(Path(path).read_text(encoding="utf-8"))["exclude"]
    return {row["file_name"] for row in rows}


def manifest_name(path: Path) -> str:
    """<folder>/<file>: two earlier test manifests share a file name, and no host path is written."""
    return f"{Path(path).resolve().parent.name}/{Path(path).name}"


def check_test_manifests_listed(data_root: Path, listed: tuple[Path, ...]) -> None:
    """Every test manifest present under the data root must be excluded: a forgotten one would leak into val."""
    have = {Path(p).resolve() for p in listed}
    found = [p for d in ("manifests", "splits") for p in sorted((Path(data_root) / d).glob("test*_val2014.json"))]
    if missing := [manifest_name(p) for p in found if p.resolve() not in have]:
        raise ValueError(f"test manifests not passed as --exclude-manifest: {missing}")


def seeded_order(cands: list[Candidate], seed: int, salt: str) -> list[Candidate]:
    return sorted(cands, key=lambda c: (_h(seed, f"{salt}:{c.image_id}"), c.image_id))


def remaining(cands: list[Candidate], taken: list[dict], excluded_names: set[str]) -> list[Candidate]:
    ids = {i["image_id"] for i in taken}
    files = {i["file_name"] for i in taken} | excluded_names
    return [c for c in cands if c.image_id not in ids and c.file_name not in files]


def entry(c: Candidate, cat_name: dict[int, str], rank: int) -> dict[str, Any]:
    return {
        "rank": rank,
        "image_id": c.image_id,
        "file_name": c.file_name,
        "width": c.width,
        "height": c.height,
        "categories": sorted({cat_name[x] for x in c.cats}),
        "n_instances": c.n_qual,
        "tags": list(c.tags),
    }


def _candidates(annotations_dir: Path, split: str, cfg: SubsetConfig) -> tuple[list[Candidate], dict[str, Any], str]:
    path = Path(annotations_dir) / f"instances_{split}2014.json"
    log.info("loading %s", path)
    with open(path, encoding="utf-8") as fh:
        coco = json.load(fh)
    if bad := [i["file_name"] for i in coco["images"] if f"_{split}2014_" not in i["file_name"]][:3]:
        raise ValueError(f"annotations do not look like {split}2014: {bad}")
    cands, stats = candidates_from_coco(coco, cfg)
    return cands, stats, file_sha256(path)


def overlap_table(sets: dict[str, list[dict]], tests: set[str]) -> list[dict[str, Any]]:
    """Shared image ids / file names for every pair. Any overlap raises, except between two earlier test manifests
    (they are existing files and overlapping each other is not a leak)."""
    rows = []
    for (na, a), (nb, b) in combinations(sets.items(), 2):
        shared = len({i["image_id"] for i in a} & {i["image_id"] for i in b})
        files = len({i["file_name"] for i in a} & {i["file_name"] for i in b})
        checked = not (na in tests and nb in tests)
        if checked:
            assert_disjoint(a, b, names=(na, nb))
        rows.append({"a": na, "b": nb, "ids": shared, "files": files, "asserted": checked})
    return rows


def _manifest(split: str, images: list[dict], meta: dict[str, Any]) -> dict[str, Any]:
    # "meta.split" is what `spcap prepare-data --subset` checks against --split
    return {"meta": {"split": split, "n": len(images), **meta}, "images": images}


def _write_new(payloads: dict[Path, dict[str, Any]]) -> None:
    """All or nothing on existing files: an existing target refuses the whole run; files are opened with 'x'."""
    if taken := [p.name for p in payloads if p.exists()]:
        raise FileExistsError(f"never overwritten, already present: {taken}")
    for path, payload in payloads.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "x", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(payload, indent=1) + "\n")


def _existing_sets(paths: AddonPaths) -> tuple[dict[str, list[dict]], list[dict[str, Any]], dict[str, Path]]:
    """name -> images of the existing train selection, the val subset and every excluded manifest (once per file)."""
    files = {TRAIN: paths.train_subset, "val_subset": paths.val_subset}
    seen = {Path(p).resolve() for p in files.values()}
    for p in paths.exclude_manifests:
        if Path(p).resolve() not in seen:
            seen.add(Path(p).resolve())
            files[manifest_name(p)] = p
    sets = {name: load_split_images(p) for name, p in files.items()}
    listed = [{"name": n, "sha256": file_sha256(p), "n": len(sets[n])} for n, p in files.items()]
    return sets, listed, files


def run_addon(paths: AddonPaths, subset_cfg: SubsetConfig, expand: ExpandConfig) -> dict[str, Any]:
    """Select, check disjointness, write the three manifests. Returns everything the report needs."""
    check_test_manifests_listed(paths.data_root, paths.exclude_manifests)
    cfg = replace(subset_cfg, max_instances=expand.max_instances)
    sets, listed, files = _existing_sets(paths)
    near = near_duplicate_names(paths.exclusion_list)
    taken = [i for images in sets.values() for i in images]

    train_cands, train_stats, train_sha = _candidates(paths.annotations_dir, "train", cfg)
    added = seeded_order(remaining(train_cands, taken, near), cfg.seed, expand.train_salt)
    val_cands, val_stats, val_sha = _candidates(paths.annotations_dir, "val", cfg)
    busy = [c for c in val_cands if c.n_qual >= expand.val_slice_min_instances]
    pool = remaining(busy, taken, near)
    if len(pool) < expand.val_slice_n:
        raise ValueError(f"only {len(pool)} busy val2014 images outside every manifest, need {expand.val_slice_n}")
    drawn = seeded_order(pool, cfg.seed, expand.val_slice_salt)[: expand.val_slice_n]

    images = {
        ADDON: [entry(c, train_stats["cat_name"], r) for r, c in enumerate(added, 1)],
        SLICE: [entry(c, val_stats["cat_name"], r) for r, c in enumerate(drawn, 1)],
    }
    tests = set(sets) - {TRAIN, "val_subset"}
    overlaps = overlap_table({**sets, **images}, tests)
    written = _write_manifests(paths, cfg, expand, images, listed, {ADDON: train_sha, SLICE: val_sha})
    return {
        "images": images,
        "sets": sets,
        "overlaps": overlaps,
        "written": written,
        "listed": listed,
        "inputs": list(files.values()),
        "annotations": {c.file_name: c for c in (*train_cands, *val_cands)},
        "cat_name": train_stats["cat_name"],
        "counts": {
            "train_eligible": len(train_cands),
            "val_busy_eligible": len(busy),
            "val_slice_pool": len(pool),
            "near_duplicate_names": len(near),
        },
        "params": {"seed": cfg.seed, "subset_expand": asdict(expand)},
    }


def _write_manifests(
    paths: AddonPaths,
    cfg: SubsetConfig,
    expand: ExpandConfig,
    images: dict[str, list[dict]],
    listed: list[dict],
    annotations_sha: dict[str, str],
) -> dict[str, Path]:
    common = {
        "seed": cfg.seed,
        "filter_config": {k: getattr(cfg, k) for k in _FILTER_KEYS},
        "excluded_manifests": listed,
        "exclusion_list_sha256": file_sha256(paths.exclusion_list),
    }
    addon = {**common, "salt": expand.train_salt, "annotations_sha256": annotations_sha[ADDON]}
    slice_meta = {**common, "salt": expand.val_slice_salt, "annotations_sha256": annotations_sha[SLICE]}
    slice_meta["min_instances_slice"] = expand.val_slice_min_instances
    out = Path(paths.out_dir)
    targets = {
        "addon": out / ADDON_FILE,
        "pilot": out / PILOT_FILE.format(n=expand.pilot_n),
        "val_slice": out / SLICE_FILE,
    }
    pilot = {**addon, "pilot_of": ADDON_FILE}
    _write_new(
        {
            targets["addon"]: _manifest("train", images[ADDON], addon),
            targets["pilot"]: _manifest("train", images[ADDON][: expand.pilot_n], pilot),
            targets["val_slice"]: _manifest("val", images[SLICE], slice_meta),
        }
    )
    return targets


_FILTER_KEYS = ("min_side", "min_instances", "max_instances", "min_area_frac", "max_box_frac", "max_total_instances")
