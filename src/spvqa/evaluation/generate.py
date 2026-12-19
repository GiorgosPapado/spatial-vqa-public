"""Greedy answer generation from a checkpoint. Heavy imports are lazy.

BlipForQuestionAnswering.generate hands the decoder an all-ones mask over the question tokens, whereas training masks
the padding. So a padded batch would not reproduce training behaviour. Questions are therefore batched only with
others of the same token length (no padding at all), which is exact and still batches the common templates."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def resolve_device(device: str | None) -> Any:
    """'auto'/None: cuda if available else cpu. 'cuda' without a GPU is an error, never a silent CPU run."""
    import torch

    want = (device or "auto").lower()
    if want not in ("auto", "cpu", "cuda"):
        raise ValueError(f"device must be auto, cpu or cuda, got {device!r}")
    if want == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but no CUDA device is available; use --device cpu or auto")
    return torch.device("cuda" if want == "cuda" or (want == "auto" and torch.cuda.is_available()) else "cpu")


def load_checkpoint(path: Path, device: Any) -> tuple[Any, Any]:
    from transformers import BlipForQuestionAnswering, BlipProcessor

    if not Path(path).exists():
        raise FileNotFoundError(f"checkpoint directory not found: {path}")
    model = BlipForQuestionAnswering.from_pretrained(str(path)).to(device).eval()
    return model, BlipProcessor.from_pretrained(str(path))


def _pixels(image_processor: Any, image_path: Path) -> Any:
    from PIL import Image

    with Image.open(image_path) as im:
        return image_processor(im.convert("RGB"), return_tensors="pt")["pixel_values"][0]


def generate_answers(
    model: Any,
    processor: Any,
    items: list[tuple[Path, str]],
    device: Any,
    batch_size: int = 16,
    q_cap: int = 32,
    max_new_tokens: int = 32,
) -> list[str]:
    """Answer (image path, question) pairs; the result is in input order. batch_size=1 disables batching."""
    import torch

    tok = processor.tokenizer
    ids = tok([q for _, q in items])["input_ids"]
    too_long = [i for i, x in enumerate(ids) if len(x) > q_cap]
    if too_long:  # never silently truncate: the answer would be to a different question
        raise ValueError(
            f"{len(too_long)} question(s) exceed q_cap={q_cap} tokens, e.g. {items[too_long[0]][1]!r}; raise q_cap"
        )
    by_len: dict[int, list[int]] = {}
    for i, x in enumerate(ids):
        by_len.setdefault(len(x), []).append(i)
    out = [""] * len(items)
    cache: dict[Path, Any] = {}
    with torch.no_grad():
        for _, idx in sorted(by_len.items()):
            for s in range(0, len(idx), max(1, batch_size)):
                chunk = idx[s : s + max(1, batch_size)]
                pix = []  # local list: clearing the cache mid-chunk must not evict this chunk's images
                for i in chunk:
                    path = Path(items[i][0])
                    if path not in cache:
                        if len(cache) >= 64:
                            cache.clear()
                        cache[path] = _pixels(processor.image_processor, path)
                    pix.append(cache[path])
                px = torch.stack(pix).to(device)
                inp = torch.tensor([ids[i] for i in chunk], dtype=torch.long, device=device)
                gen = model.generate(
                    input_ids=inp,
                    pixel_values=px,
                    attention_mask=torch.ones_like(inp),
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    num_beams=1,
                )
                for i, text in zip(chunk, tok.batch_decode(gen, skip_special_tokens=True), strict=True):
                    out[i] = text.strip()
    return out
