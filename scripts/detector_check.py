"""Re-derive the answers of a hand-check sheet's where / yes_no questions with another instance detector. Val only.

The depth model, the relation rules and the answering rules are those of the labels; only the detector changes.
`--detector maskrcnn` is the control: it must reproduce the sheet's answers. Writes results_<tag>.json and, for
every question the new detector still answers, one image with the boxes of the two named classes and the answer
(no detector name or score, so the images can be judged blind).

    python scripts/detector_check.py --sheet <sheet.csv> --images <val2014> --detector mask2former --out <new dir> \
        --test-manifest <path> [--test-manifest <path> ...]
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from spvqa.config import get_settings, load_config
from spvqa.data.assemble import analyse_image
from spvqa.data.detect import Detection, Detector
from spvqa.data.qa import QAConfig
from spvqa.data.qa_answer import answer_from_scene
from spvqa.data.qa_parse import parse
from spvqa.data.relations import RelationParams
from spvqa.data.text import display_name
from spvqa.pipeline import build_backends

MASK2FORMER = "facebook/mask2former-swin-large-coco-instance"
# Some checkpoints use the VOC spelling of a COCO class.
COCO_NAMES = {
    "motorbike": "motorcycle",
    "aeroplane": "airplane",
    "sofa": "couch",
    "pottedplant": "potted plant",
    "diningtable": "dining table",
    "tvmonitor": "tv",
}


class Mask2Former(Detector):
    name = "mask2former_swin_large"

    def __init__(self, score_threshold: float, cache_dir: str, short_edge: int = 0, device: str = "cuda") -> None:
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

        self.score_threshold = score_threshold
        self.device = device
        # The checkpoint's own processor squashes to 384x384; short_edge > 0 keeps the aspect ratio instead.
        size = {"size": {"shortest_edge": short_edge, "longest_edge": 1333}} if short_edge else {}
        self.processor = AutoImageProcessor.from_pretrained(MASK2FORMER, cache_dir=cache_dir, **size)
        model = Mask2FormerForUniversalSegmentation.from_pretrained(MASK2FORMER, cache_dir=cache_dir)
        self.model = model.to(device).eval()
        self.revision = getattr(model.config, "_commit_hash", None)

    def detect(self, image: Any) -> list[Detection]:
        import torch

        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        # Not the library's post_process_instance_segmentation: it paints all instances into one map (a later mask
        # erases an earlier one, e.g. a table over a cup) and assumes a square 384 input without padding.
        classes = outputs.class_queries_logits[0].softmax(-1)[:, :-1]
        n_queries, n_classes = classes.shape
        scores, index = classes.flatten().topk(n_queries)
        labels = index % n_classes
        logits = outputs.masks_queries_logits[0][index // n_classes]
        hard = logits > 0
        scores = scores * (logits.sigmoid() * hard).flatten(1).sum(1) / (hard.flatten(1).sum(1) + 1e-6)
        keep = scores >= self.score_threshold
        if not keep.any():
            return []
        pixel_mask = inputs["pixel_mask"][0]  # 1 = image, 0 = padding (bottom and right)
        height, width = int(pixel_mask[:, 0].sum()), int(pixel_mask[0].sum())
        resize = torch.nn.functional.interpolate
        full = resize(logits[keep][None], size=pixel_mask.shape, mode="bilinear", align_corners=False)
        full = resize(full[..., :height, :width], size=(image.height, image.width), mode="bilinear")
        found = []
        for mask, score, label_id in zip((full[0] > 0).cpu().numpy(), scores[keep].tolist(), labels[keep].tolist()):
            if not mask.any():
                continue
            ys, xs = mask.nonzero()
            label = self.model.config.id2label[label_id].strip().lower()
            box = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
            found.append(Detection(COCO_NAMES.get(label, label), float(score), box, mask))
        return found


class CocoHuman(Detector):
    """COCO's human instance annotations in place of a detector (score 1.0). Set `image_id` before detect().

    A crowd region stands for several objects: it is emitted twice, so its class is never counted as unique."""

    name = "coco_annotations"

    def __init__(self, annotations: Path, image_ids: set[str]) -> None:
        data = json.loads(annotations.read_text(encoding="utf-8"))
        names = {c["id"]: c["name"] for c in data["categories"]}
        wanted = {int(i.rsplit("_", 1)[-1]): i for i in image_ids}
        self.by_image: dict[str, list[dict]] = {i: [] for i in image_ids}
        for ann in data["annotations"]:
            if ann["image_id"] in wanted:
                self.by_image[wanted[ann["image_id"]]].append({**ann, "label": names[ann["category_id"]]})
        self.image_id = ""

    def detect(self, image: Any) -> list[Detection]:
        import numpy as np
        from PIL import Image, ImageDraw

        found = []
        for ann in self.by_image[self.image_id]:
            x, y, w, h = ann["bbox"]
            canvas = Image.new("1", image.size, 0)
            pen = ImageDraw.Draw(canvas)
            if ann["iscrowd"]:  # run-length mask: the box is enough, the class is ambiguous anyway
                pen.rectangle((x, y, x + w, y + h), fill=1)
            else:
                for polygon in ann["segmentation"]:
                    pen.polygon(polygon, fill=1)
            mask = np.asarray(canvas, dtype=bool)
            if not mask.any():
                continue
            det = Detection(ann["label"], 1.0, (float(x), float(y), float(x + w), float(y + h)), mask)
            found += [det, det] if ann["iscrowd"] else [det]
        return found


def draw(path: Path, question: str, answer: str, boxes: list[tuple[str, tuple]], out: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    with Image.open(path) as im:
        picture = im.convert("RGB")
    pen = ImageDraw.Draw(picture)
    font = ImageFont.load_default(size=16)
    names = sorted({name for name, _ in boxes})
    for name, box in boxes:
        colour = ((220, 0, 0), (0, 90, 220))[names.index(name) % 2]
        pen.rectangle(box, outline=colour, width=3)
        text = name
        area = pen.textbbox((box[0] + 3, box[1] + 2), text, font=font)
        pen.rectangle(area, fill=colour)
        pen.text((box[0] + 3, box[1] + 2), text, fill=(255, 255, 255), font=font)
    head = [f"Q: {question}", f"A: {answer}"]
    width = max(picture.width, *(int(pen.textlength(t, font=font)) + 12 for t in head))
    canvas = Image.new("RGB", (width, picture.height + 48), (255, 255, 255))
    canvas.paste(picture, (0, 48))
    top = ImageDraw.Draw(canvas)
    for i, text in enumerate(head):
        top.text((6, 4 + 21 * i), text, fill=(0, 0, 0), font=font)
    canvas.save(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split(":")[0])
    for name in ("--sheet", "--images", "--out"):
        parser.add_argument(name, required=True)
    parser.add_argument("--detector", choices=("maskrcnn", "mask2former", "coco"), required=True)
    parser.add_argument("--test-manifest", action="append", required=True, help="refuse its images; repeatable")
    parser.add_argument("--short-edge", type=int, default=0, help="mask2former input size; 0 = the checkpoint's")
    args = parser.parse_args()

    with open(args.sheet, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    ids = {r["image_id"] for r in rows}
    for manifest in args.test_manifest:
        text = Path(manifest).read_text(encoding="utf-8")
        held = sorted(i for i in ids if i in text or str(int(i.rsplit("_", 1)[-1])) in text.split())
        if held:
            raise SystemExit(f"{len(held)} sheet images are in {manifest}; val only")

    cfg = load_config(None)
    root = get_settings().data_root
    detector, depth = build_backends(cfg, root, "cuda")
    if args.detector == "mask2former":
        threshold = cfg["detector"]["score_threshold"]
        detector = Mask2Former(threshold, str(root / "weights" / "hf"), args.short_edge)
    elif args.detector == "coco":
        detector = CocoHuman(root / "annotations" / "instances_val2014.json", ids)
    params = RelationParams.from_config(cfg.get("relations"))
    qa_cfg = QAConfig.from_config(cfg.get("qa"))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    scenes: dict[str, Any] = {}
    results = []
    from PIL import Image

    for row in rows:
        image_id = row["image_id"]
        path = Path(args.images) / f"{image_id}.jpg"
        if image_id not in scenes:
            if isinstance(detector, CocoHuman):
                detector.image_id = image_id
            with Image.open(path) as im:
                scenes[image_id] = analyse_image(im, detector, depth, params)[0]
        scene = scenes[image_id]
        q = parse(row["question"])
        rule = answer_from_scene(scene, q, params, qa_cfg)
        record = {
            "n": int(row["n"]),
            "image_id": image_id,
            "type": row["type"],
            "question": row["question"],
            "old_answer": row["answer"],
            "old_verdict": row["verdict"],
            "new_answer": rule.answer,
            "reason": rule.reason,
        }
        results.append(record)
        if rule.answer is not None:
            wanted = {q.subject, q.obj} - {None}
            boxes = [(display_name(o.label), o.box) for o in scene.used if display_name(o.label) in wanted]
            draw(path, row["question"], rule.answer, boxes, out / f"{int(row['n']):03d}.png")

    same = sum(r["new_answer"] == r["old_answer"] for r in results)
    answered = sum(r["new_answer"] is not None for r in results)
    meta = {
        "detector": args.detector,
        "model": {"mask2former": MASK2FORMER, "coco": "instances_val2014.json"}.get(args.detector, detector.name),
        "revision": getattr(detector, "revision", None),
        "short_edge": args.short_edge,
        "n": len(results),
        "answered": answered,
        "same_answer": same,
        "results": results,
    }
    (out / f"results_{args.detector}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"{args.detector}: {len(results)} questions, {answered} answered, {same} same as the sheet")
    print("revision:", meta["revision"])


if __name__ == "__main__":
    main()
