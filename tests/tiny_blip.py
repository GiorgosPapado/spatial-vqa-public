"""Tiny random-init BLIP VQA model for unit tests (no downloads)."""
import torch


def tiny_model(seed: int = 0):
    from transformers import BlipConfig, BlipForQuestionAnswering

    cfg = BlipConfig(
        text_config=dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=2, max_position_embeddings=64, encoder_hidden_size=32,
                         pad_token_id=0, bos_token_id=1, eos_token_id=2, sep_token_id=2),
        vision_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                           image_size=32, patch_size=16),
    )
    torch.manual_seed(seed)
    return BlipForQuestionAnswering(cfg)


def tiny_batch(n_images: int, pairs_per_image: list[int], seed: int = 0, lq: int = 7, la: int = 5):
    """Grouped batch with ragged question/answer lengths (pad id 0)."""
    g = torch.Generator().manual_seed(seed)
    n = sum(pairs_per_image)
    ids = torch.randint(3, 64, (n, lq), generator=g)
    mask = torch.ones(n, lq, dtype=torch.long)
    aid = torch.randint(3, 64, (n, la), generator=g)
    amask = torch.ones(n, la, dtype=torch.long)
    for i in range(n):
        lq_i, la_i = 3 + i % (lq - 2), 2 + i % (la - 1)
        ids[i, lq_i:], mask[i, lq_i:] = 0, 0
        aid[i, la_i:], amask[i, la_i:] = 0, 0
    index = torch.tensor([g_ for g_, c in enumerate(pairs_per_image) for _ in range(c)])
    return {"pixel_values": torch.randn(n_images, 3, 32, 32, generator=g), "image_index": index, "input_ids": ids,
            "attention_mask": mask, "answer_ids": aid, "answer_mask": amask, "n_pairs": n}
