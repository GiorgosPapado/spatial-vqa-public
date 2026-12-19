"""BLIP VQA loss computed from the model's own components, so one vision pass can serve many questions.

`BlipForQuestionAnswering.forward` runs vision_model -> text_encoder (question, cross-attending to the image)
-> text_decoder (answer, cross-attending to the question states). `qa_loss` repeats exactly that, but takes the
image embeddings per IMAGE and broadcasts them to that image's QA pairs via `image_index`. Gradients through the
broadcast sum over the pairs, so the result is the same loss as running every pair with its own image copy
(see tests/test_training_loss.py).

Difference to the model's own forward that is deliberate: padding positions of the answer are excluded from the
loss (label -100) and the decoder gets its attention mask. The original training script left pad tokens in the
labels, so most of its loss was spent on predicting [PAD].

First decoder token (LOSS_VERSION 2): `generate` starts the decoder from `text_config.bos_token_id` ([DEC]), but the
tokenizer puts [CLS] at the start of every answer. `decoder_input_ids` therefore replaces position 0 with bos so
training sees the same first input as generation. The labels stay unchanged; the decoder shifts them, so label
position 0 never enters the loss. The `original_style` recipe uses the model's own forward and keeps [CLS] there on
purpose (faithful copy of the original script): its first-token input differs from generation.

Label smoothing: the decoder builds its loss with `text_config.label_smoothing`. transformers 5.27.1 defaults it to
0.0 and the blip-vqa-base config does not set it, so there is no smoothing. Older 4.x releases hard-coded 0.1; check
the installed version when comparing losses. Both recipes go through the same decoder code, so they match.

Flip augmentation: a mirrored image arrives here as ordinary pixel values (mirrored in the data loader), so nothing
changes in the loss. No image-feature cache exists: `encode_images` runs the vision model on every batch. If one is
ever added it must be keyed on (image_id, flipped), or a mirrored image would reuse the features of the original.
"""

from __future__ import annotations

from typing import Any

import torch

IGNORE_INDEX = -100
LOSS_VERSION = 2  # 1 = decoder input started with [CLS]; 2 = starts with bos_token_id like generate


def decoder_input_ids(model: Any, answer_ids: torch.Tensor, answer_mask: torch.Tensor) -> torch.Tensor:
    """answer_ids with the first token replaced by the decoder start token that `generate` uses."""
    if not bool((answer_mask[:, 0] == 1).all()):
        raise ValueError("every answer must have a real first token (answer_mask[:, 0] == 1)")
    ids = answer_ids.clone()
    ids[:, 0] = model.config.text_config.bos_token_id
    return ids


def encode_images(model: Any, pixel_values: torch.Tensor, frozen: bool) -> torch.Tensor:
    """(G,3,H,W) -> (G,T,D) image embeddings; no autograd graph when the encoder is frozen."""
    if frozen:
        with torch.no_grad():
            return model.vision_model(pixel_values=pixel_values)[0]
    return model.vision_model(pixel_values=pixel_values)[0]


def qa_loss(
    model: Any,
    image_embeds: torch.Tensor,
    image_index: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    answer_ids: torch.Tensor,
    answer_mask: torch.Tensor,
) -> torch.Tensor:
    """Mean token cross-entropy over the non-pad answer tokens of all N pairs.

    image_embeds (G,T,D) one row per image; image_index (N,) maps pair -> image row;
    input_ids/attention_mask (N,Lq) question; answer_ids/answer_mask (N,La) answer (padded with the pad id).
    """
    embeds = image_embeds.index_select(0, image_index)
    img_mask = torch.ones(embeds.shape[:-1], dtype=torch.long, device=embeds.device)
    q = model.text_encoder(
        input_ids=input_ids,
        attention_mask=attention_mask,
        encoder_hidden_states=embeds,
        encoder_attention_mask=img_mask,
    )[0]
    labels = answer_ids.masked_fill(answer_mask == 0, IGNORE_INDEX)
    out = model.text_decoder(
        input_ids=decoder_input_ids(model, answer_ids, answer_mask),
        attention_mask=answer_mask,
        encoder_hidden_states=q,
        encoder_attention_mask=attention_mask,
        labels=labels,
        reduction="mean",
    )
    return out.loss.mean()


def grouped_loss(model: Any, batch: dict[str, torch.Tensor], frozen_vision: bool) -> torch.Tensor:
    emb = encode_images(model, batch["pixel_values"], frozen_vision)
    return qa_loss(
        model,
        emb,
        batch["image_index"],
        batch["input_ids"],
        batch["attention_mask"],
        batch["answer_ids"],
        batch["answer_mask"],
    )
