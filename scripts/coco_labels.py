"""Val labels from COCO's human annotations instead of a detector (experiment). Val only.

Same depth model, relation rules and QA generation as `prepare-data`; writes meta/ and qa.jsonl only (no
meta_index.csv, so `analyse` cannot read the folder). Refuses images of the test manifests and an existing --out.

    python scripts/coco_labels.py --subset <subset_val.json> --images <val2014> --out <new dir> \
        --test-manifest <path> [--test-manifest <path> ...]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from detector_check import CocoHuman

from spvqa import lineage
from spvqa.config import get_settings, load_config
from spvqa.data.assemble import analyse_image, derive_seed, write_scene
from spvqa.data.qa import QAConfig, emit_qa
from spvqa.data.relations import RelationParams
from spvqa.pipeline import build_backends


def main() -> None:
    from PIL import Image

    parser = argparse.ArgumentParser(description=__doc__.split(":")[0])
    for name in ("--subset", "--images", "--out"):
        parser.add_argument(name, required=True)
    parser.add_argument("--test-manifest", action="append", required=True, help="refuse its images; repeatable")
    args = parser.parse_args()

    entries = json.loads(Path(args.subset).read_text(encoding="utf-8"))["images"]
    ids = [Path(e["file_name"]).stem for e in entries]
    for manifest in args.test_manifest:
        held = {e["image_id"] for e in json.loads(Path(manifest).read_text(encoding="utf-8"))["images"]}
        overlap = sum(e["image_id"] in held for e in entries)
        if overlap:
            raise SystemExit(f"{overlap} subset images are in {manifest}; val only")

    cfg = load_config(None)
    root = get_settings().data_root
    seed = int(cfg.get("seed", 42))
    _, depth = build_backends(cfg, root, "cuda")
    annotations = root / "annotations" / "instances_val2014.json"
    detector = CocoHuman(annotations, set(ids))
    params = RelationParams.from_config(cfg.get("relations"))
    emit = emit_qa(QAConfig.from_config(cfg.get("qa")))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    samples, with_samples = [], 0
    for n, image_id in enumerate(sorted(ids), 1):
        detector.image_id = image_id
        with Image.open(Path(args.images) / f"{image_id}.jpg") as im:
            scene, depth_stats = analyse_image(im, detector, depth, params)
        records = emit(scene, image_id, derive_seed(seed, image_id))
        write_scene(out / "meta", image_id, scene, depth_stats, samples=records)
        samples += [{**r, "split": "val"} for r in records]
        with_samples += bool(records)
        if n % 200 == 0:
            print(f"{n}/{len(ids)} images", flush=True)
    with open(out / "qa.jsonl", "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(s, ensure_ascii=False) + "\n" for s in samples)
    stats = {"images": len(ids), "with_samples": with_samples, "samples": len(samples), "objects": "coco_annotations"}
    config = {k: cfg.get(k) for k in ("depth", "relations", "qa")}
    lineage.write_manifest(
        out, "prepare_data", config=config, seed=seed, metrics=stats, inputs=[annotations, Path(args.subset)]
    )
    print(stats)


if __name__ == "__main__":
    main()
