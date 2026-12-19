"""QA data for training: reads the prepare-data outputs (qa.jsonl + the images), batching and collation."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Callable

import torch

from .. import lineage
from .augment import mirror_pair

MANIFEST = "prepare_data.manifest.json"


def read_qa(data_dir: Path) -> list[dict]:
    rows = [json.loads(line) for line in (data_dir / "qa.jsonl").read_text(encoding="utf-8").splitlines() if line]
    return sorted(rows, key=lambda r: r["image_id"]) if rows else rows  # stable sort keeps in-image order


def data_manifest_sha256(data_dir: Path) -> str:
    """sha256 of the prepare-data manifest, which itself pins the hash of every output file."""
    return lineage.file_sha256(data_dir / MANIFEST)


def group_by_image(qa: list[dict]) -> list[tuple[str, list[dict]]]:
    groups: dict[str, list[dict]] = {}
    for r in qa:
        groups.setdefault(r["image_id"], []).append(r)
    return sorted(groups.items())


def check_truncation(tokenizer: Any, qa: list[dict], q_cap: int, a_cap: int) -> dict[str, Any]:
    """Token lengths (with special tokens) of questions and answers against the caps."""
    ql = [len(x) for x in tokenizer([r["question"] for r in qa])["input_ids"]]
    al = [len(x) for x in tokenizer([r["answer"] for r in qa])["input_ids"]]
    return {
        "q_cap": q_cap,
        "a_cap": a_cap,
        "q_max": max(ql),
        "a_max": max(al),
        "q_over_cap": sum(n > q_cap for n in ql),
        "a_over_cap": sum(n > a_cap for n in al),
        "n": len(qa),
    }


def make_batches(n_items: int, batch_size: int, seed: int, epoch: int, shuffle: bool = True) -> list[list[int]]:
    """Index batches for one epoch; depends only on (seed, epoch), so a resumed run sees the same order."""
    order = list(range(n_items))
    if shuffle:
        random.Random(seed * 1_000_003 + epoch).shuffle(order)
    return [order[i : i + batch_size] for i in range(0, n_items, batch_size)]


def _load_pixels(image_processor: Any, images_dir: Path, image_id: str, flip: bool = False) -> torch.Tensor:
    """Pixels of one image. flip mirrors it left-right (PIL) before the processor, as evaluation.flip_diag does."""
    from PIL import Image

    with Image.open(images_dir / f"{image_id}.jpg") as im:
        im = im.convert("RGB")
        if flip:
            im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        return image_processor(im, return_tensors="pt")["pixel_values"][0]


def _split_index(item: int | tuple[int, bool]) -> tuple[int, bool]:
    """Dataset index: an int (never flipped) or (int, flip). Only the training loader passes the tuple form."""
    return (item, False) if isinstance(item, int) else (int(item[0]), bool(item[1]))


class PairDataset(torch.utils.data.Dataset):
    """One item per QA pair (original recipe: every pair carries its own image tensor)."""

    def __init__(self, qa: list[dict], images_dir: Path, image_processor: Any):
        self.qa, self.images_dir, self.proc = qa, Path(images_dir), image_processor

    def __len__(self) -> int:
        return len(self.qa)

    def image_id(self, i: int) -> str:
        return self.qa[i]["image_id"]

    def __getitem__(self, item: int | tuple[int, bool]) -> dict:
        i, flip = _split_index(item)
        r = mirror_pair(self.qa[i]) if flip else self.qa[i]
        return {
            "pixel_values": _load_pixels(self.proc, self.images_dir, r["image_id"], flip),
            "question": r["question"],
            "answer": r["answer"],
        }


class ImageDataset(torch.utils.data.Dataset):
    """One item per image with all of its QA pairs (grouped recipe: one image tensor per image)."""

    def __init__(self, qa: list[dict], images_dir: Path, image_processor: Any):
        self.groups = group_by_image(qa)
        self.images_dir, self.proc = Path(images_dir), image_processor

    def __len__(self) -> int:
        return len(self.groups)

    def n_pairs(self) -> int:
        return sum(len(g) for _, g in self.groups)

    def image_id(self, i: int) -> str:
        return self.groups[i][0]

    def __getitem__(self, item: int | tuple[int, bool]) -> dict:
        i, flip = _split_index(item)
        image_id, rows = self.groups[i]
        if flip:
            rows = [mirror_pair(r) for r in rows]
        return {
            "pixel_values": _load_pixels(self.proc, self.images_dir, image_id, flip),
            "questions": [r["question"] for r in rows],
            "answers": [r["answer"] for r in rows],
        }


def original_collate(tokenizer: Any, q_len: int = 250) -> Callable[[list[dict]], dict]:
    """As the original script: questions padded to q_len, answers padded to the tokenizer default (512), pad ids
    kept in the labels (so they enter the loss)."""

    def collate(items: list[dict]) -> dict:
        q = tokenizer(
            [x["question"] for x in items], padding="max_length", truncation=True, max_length=q_len, return_tensors="pt"
        )
        a = tokenizer([x["answer"] for x in items], padding="max_length", truncation=True, return_tensors="pt")
        return {
            "pixel_values": torch.stack([x["pixel_values"] for x in items]),
            "input_ids": q["input_ids"],
            "attention_mask": q["attention_mask"],
            "labels": a["input_ids"],
            "n_pairs": len(items),
        }

    return collate


def grouped_collate(tokenizer: Any, q_cap: int = 32, a_cap: int = 32) -> Callable[[list[dict]], dict]:
    """Image-grouped batch: one pixel tensor per image, all questions flattened with image_index, dynamic padding
    to the longest item of the batch (capped)."""

    def collate(items: list[dict]) -> dict:
        qs = [q for x in items for q in x["questions"]]
        ans = [a for x in items for a in x["answers"]]
        index = torch.tensor([g for g, x in enumerate(items) for _ in x["questions"]], dtype=torch.long)
        q = tokenizer(qs, padding=True, truncation=True, max_length=q_cap, return_tensors="pt")
        a = tokenizer(ans, padding=True, truncation=True, max_length=a_cap, return_tensors="pt")
        return {
            "pixel_values": torch.stack([x["pixel_values"] for x in items]),
            "image_index": index,
            "input_ids": q["input_ids"],
            "attention_mask": q["attention_mask"],
            "answer_ids": a["input_ids"],
            "answer_mask": a["attention_mask"],
            "n_pairs": len(qs),
        }

    return collate
