"""Perceptual-hash near-duplicates between image sets (`near-dup`), and the exclusion lists it writes.

Same hash, file format and version id as spatial-captioning's `spcap dedup` (64-bit pHash: grayscale, 32x32, 2-D DCT,
8x8 low-frequency block, one bit per coefficient above the median without the DC term; near-duplicate when the Hamming
distance is <= max_distance). Unlike `spcap dedup`, the caller says which side loses an image: `drop` sets can be
excluded, `against` sets are only compared with. It finds pHash-visible duplicates only: not flips, strong crops or
heavy colour edits. Only image pixels are read. numpy and PIL are imported inside the functions."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, NamedTuple

from ..lineage import file_sha256
from .subset import load_split_images

VERSION = "phash64-v1"
DEFAULT_MAX_DISTANCE = 6
SPLITS = ("train", "val", "test")


class ImageSet(NamedTuple):
    manifest: Path  # subset or test manifest: {"images": [{image_id, file_name}]}
    images_dir: Path
    split: str | None = None  # drop sets only: the split the image is excluded from


def set_name(manifest: Path) -> str:
    """<folder>/<file>: two test manifests share a file name, and no host path is written."""
    return f"{Path(manifest).resolve().parent.name}/{Path(manifest).name}"


def phash(image: Any) -> Any:
    """64-bit pHash of a PIL image as 8 uint8 bytes."""
    import numpy as np
    from PIL import Image

    k, i = np.meshgrid(np.arange(32), np.arange(32), indexing="ij")
    dct = np.cos(np.pi * (2 * i + 1) * k / 64) * np.sqrt(2.0 / 32)
    dct[0] *= 1 / np.sqrt(2)
    pix = np.asarray(image.convert("L").resize((32, 32), Image.BILINEAR), dtype=np.float64)
    low = (dct @ pix @ dct.T)[:8, :8]
    return np.packbits((low > np.median(low.ravel()[1:])).ravel())


def _phash_file(path: Path) -> Any:
    from PIL import Image

    with Image.open(path) as im:
        return phash(im)


def _hashes(images: ImageSet, entries: list[dict], workers: int) -> Any:
    """(n, 8) hashes. A missing file raises: an unchecked image would silently stay."""
    import numpy as np

    paths = [Path(images.images_dir) / e["file_name"] for e in entries]
    if missing := [p.name for p in paths if not p.is_file()]:
        raise FileNotFoundError(
            f"{len(missing)} of {len(paths)} images of {set_name(images.manifest)} are not in {images.images_dir} "
            f"(e.g. {missing[:3]}): fetch them first"
        )
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        return np.stack(list(pool.map(_phash_file, paths)))


def find_near_duplicates(
    drop: list[ImageSet], against: list[ImageSet], max_distance: int = DEFAULT_MAX_DISTANCE, workers: int = 4
) -> dict[str, Any]:
    """The exclusion list document: one row per excluded `drop` image (its closest `against` twin) plus settings."""
    import numpy as np

    if not 0 <= max_distance <= 64:
        raise ValueError(f"max_distance must be in 0..64, got {max_distance}")
    if not drop or not against:
        raise ValueError("need at least one drop set and one against set")
    if bad := [d.split for d in drop if d.split not in SPLITS]:
        raise ValueError(f"unknown split {bad}; choose from {SPLITS}")
    if len({d.split for d in drop}) != len(drop):
        raise ValueError("one drop manifest per split (the list is bound to its sha256)")
    popcount = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    refs = [(a, load_split_images(a.manifest)) for a in against]
    ref_entries = [(set_name(a.manifest), e) for a, entries in refs for e in entries]
    ref_hashes = np.concatenate([_hashes(a, entries, workers) for a, entries in refs])
    rows, n_images = [], {}
    for d in drop:
        entries = load_split_images(d.manifest)
        n_images[d.split] = len(entries)
        for e, h in zip(entries, _hashes(d, entries, workers)):
            dist = popcount[np.bitwise_xor(ref_hashes, h)].sum(axis=1)
            j = int(dist.argmin())
            if dist[j] <= max_distance:
                name, twin = ref_entries[j]
                rows.append(
                    {
                        "split": d.split,
                        "file_name": e["file_name"],
                        "image_id": e.get("image_id"),
                        "duplicate_of": {
                            "set": name,
                            "file_name": twin["file_name"],
                            "image_id": twin.get("image_id"),
                        },
                        "distance": int(dist[j]),
                    }
                )
    return {
        "meta": {
            "version": VERSION,
            "method": "pHash 64 bit (32x32 bilinear grayscale, DCT, 8x8 block, median without DC), Hamming <= "
            "max_distance",
            "max_distance": max_distance,
            "hash_bits": 64,
            "input_sha256": {d.split: file_sha256(d.manifest) for d in drop},
            "drop": [{"set": set_name(d.manifest), "split": d.split} for d in drop],
            "against": [{"set": set_name(a.manifest), "sha256": file_sha256(a.manifest), "n": len(e)} for a, e in refs],
            "n_images": n_images,
            "n_excluded": {s: sum(r["split"] == s for r in rows) for s in n_images},
        },
        "exclude": sorted(rows, key=lambda r: (r["split"], r["file_name"])),
    }


def write_new_list(doc: dict[str, Any], out: Path) -> str:
    """Write a NEW LF-only file (an existing one raises FileExistsError); returns its sha256."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    return file_sha256(out)


def load_excluded(path: Path, split: str, manifest: Path | None = None) -> set[str]:
    """Image ids (file stems) the list excludes from `split`. Refuses a wrong version, a list that never checked
    `split` and, with `manifest`, a list built from another manifest."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    meta = doc.get("meta") or {}
    if meta.get("version") != VERSION:
        raise ValueError(f"{path}: exclusion list version {meta.get('version')!r}, expected {VERSION!r}")
    if split not in (meta.get("n_images") or {}):
        raise ValueError(f"{path}: this list did not check any {split} image")
    if manifest is not None and (meta.get("input_sha256") or {}).get(split) != file_sha256(manifest):
        raise ValueError(f"{path}: built from another {split} manifest than {manifest}")
    return {Path(r["file_name"]).stem for r in doc["exclude"] if r["split"] == split}


BASE_TRAIN = "work/subset_train.json"
# manifests under the data root that a list must have compared against
TEST_AGAINST = (BASE_TRAIN, "work/subset_val.json", "splits/test_val2014.json", "manifests/test_val2014.json")
ADDON_AGAINST = (
    "manifests/test2_val2014.json",
    "splits/test_val2014.json",
    "manifests/test_val2014.json",
    "work/subset_val.json",
    "work/spvqa_val_mi10.json",
)


def check_coverage(path: Path, data_root: Path, against: tuple[str, ...]) -> None:
    """Refuse a list made with another threshold, or not compared with every one of these manifests (by sha256)."""
    meta = json.loads(Path(path).read_text(encoding="utf-8")).get("meta") or {}
    if meta.get("max_distance") != DEFAULT_MAX_DISTANCE:
        raise ValueError(f"{path}: max_distance {meta.get('max_distance')!r}, expected {DEFAULT_MAX_DISTANCE}")
    have = {a.get("sha256") for a in meta.get("against") or []}
    if absent := [n for n in against if not (Path(data_root) / n).is_file()]:
        raise ValueError(f"cannot check {path}: {absent} not found under the data root")
    if missing := [n for n in against if file_sha256(Path(data_root) / n) not in have]:
        raise ValueError(f"{path}: not compared against {missing} (as they are now)")


def check_addon_lists(lists: list[Path], train_subsets: list[Path], data_root: Path) -> None:
    """Training with add-on folders: every add-on manifest (each --train-subset but the base one) needs a list built
    from exactly that manifest and compared with every held-out set."""
    base = Path(data_root) / BASE_TRAIN
    base_sha = file_sha256(base) if base.is_file() else None
    addons = {file_sha256(p): Path(p) for p in train_subsets}
    addons.pop(base_sha, None)
    if base_sha is None or not addons:
        raise ValueError(
            f"several train data folders: pass {BASE_TRAIN} (under the data root) and the add-on manifest(s) as "
            "--train-subset, and their near-dup list as --exclude-list"
        )
    built_from = {
        p: (json.loads(Path(p).read_text(encoding="utf-8")).get("meta") or {}).get("input_sha256", {}).get("train")
        for p in lists
    }
    for sha, manifest in addons.items():
        matching = [p for p, s in built_from.items() if s == sha]
        if not matching:
            raise ValueError(f"no --exclude-list was built from the add-on manifest {manifest}: run near-dup on it")
        for p in matching:
            check_coverage(p, data_root, ADDON_AGAINST)
