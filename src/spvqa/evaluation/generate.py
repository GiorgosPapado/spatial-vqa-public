"""Answer generation from a checkpoint (greedy unless `Decoding` says otherwise). Heavy imports are lazy.

BlipForQuestionAnswering.generate hands the decoder an all-ones mask over the question tokens, whereas training masks
the padding. So a padded batch would not reproduce training behaviour. Questions are therefore batched only with
others of the same token length (no padding at all), which is exact and still batches the common templates."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..data.qa_parse import parse

LIST_QTYPES = ("where", "what_is_there")  # answers are lists: 'A and B and C.' / 'A, 2 Bs.'
LIST_END = "."  # closes a list answer; [SEP] follows it


@dataclass(frozen=True)
class Decoding:
    """Decoding options; the defaults are plain greedy search.

    end_bias is subtracted from the score of '.' and [SEP] for list questions (recognised from the question text),
    until the answer has its '.': a continuation (' and ...', ', ...') can then win. After '.', nothing is changed."""

    num_beams: int = 1
    length_penalty: float = 1.0
    end_bias: float = 0.0

    def __post_init__(self) -> None:
        if self.num_beams < 1:
            raise ValueError(f"num_beams must be >= 1, got {self.num_beams}")
        if self.num_beams == 1 and self.length_penalty != 1.0:
            raise ValueError("length_penalty only acts with beam search: set num_beams > 1")
        if not self.end_bias >= 0:
            raise ValueError(f"end_bias must be >= 0, got {self.end_bias}")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class _EndBias:
    """Logits processor. rows: one bool per batch item; with beams, each item's beams are consecutive rows."""

    def __init__(self, rows: Any, period_id: int, sep_id: int, delta: float) -> None:
        self.rows, self.period_id, self.sep_id, self.delta = rows, period_id, sep_id, delta

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        rows = self.rows.repeat_interleave(input_ids.shape[0] // len(self.rows))
        active = rows & (input_ids[:, -1] != self.period_id)
        out = scores.clone()
        for token in (self.period_id, self.sep_id):
            out[:, token] -= self.delta * active.to(out.dtype)
        return out


def _end_bias_kwargs(model: Any, tok: Any, flags: list[bool], delta: float, device: Any) -> dict[str, Any]:
    import torch
    from transformers import LogitsProcessorList

    period = tok.convert_tokens_to_ids(LIST_END)
    if period is None or period == getattr(tok, "unk_token_id", None):
        raise ValueError(f"the tokenizer has no single token for {LIST_END!r}: end_bias cannot be applied")
    rows = torch.tensor(flags, dtype=torch.bool, device=device)
    bias = _EndBias(rows, period, model.config.text_config.sep_token_id, delta)
    return {"logits_processor": LogitsProcessorList([bias])}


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
    decoding: Decoding | None = None,
) -> list[str]:
    """Answer (image path, question) pairs; the result is in input order. batch_size=1 disables batching."""
    import torch

    dec = decoding or Decoding()
    search: dict[str, Any] = {"num_beams": dec.num_beams}
    if dec.num_beams > 1:
        search["length_penalty"] = dec.length_penalty
    listy = [bool(dec.end_bias) and parse(q).qtype in LIST_QTYPES for _, q in items]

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
                flags = [listy[i] for i in chunk]
                bias = _end_bias_kwargs(model, tok, flags, dec.end_bias, device) if any(flags) else {}
                gen = model.generate(
                    input_ids=inp,
                    pixel_values=px,
                    attention_mask=torch.ones_like(inp),
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    **search,
                    **bias,
                )
                for i, text in zip(chunk, tok.batch_decode(gen, skip_special_tokens=True), strict=True):
                    out[i] = text.strip()
    return out
