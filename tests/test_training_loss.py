import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from spvqa.training.loss import IGNORE_INDEX, decoder_input_ids, grouped_loss  # noqa: E402
from tiny_blip import tiny_batch, tiny_model  # noqa: E402


def per_pair_reference(model, b):
    """The model's own forward, one vision pass per pair (image tensor repeated per pair), pad tokens masked."""
    pix = b["pixel_values"][b["image_index"]]
    labels = b["answer_ids"].masked_fill(b["answer_mask"] == 0, IGNORE_INDEX)
    out = model(
        input_ids=b["input_ids"],
        pixel_values=pix,
        attention_mask=b["attention_mask"],
        decoder_input_ids=decoder_input_ids(model, b["answer_ids"], b["answer_mask"]),
        decoder_attention_mask=b["answer_mask"],
        labels=labels,
    )
    return out.loss.mean()


@pytest.mark.parametrize("frozen", [False, True])
def test_grouped_loss_equals_per_pair_loss(frozen):
    model = tiny_model().eval()
    b = tiny_batch(3, [3, 1, 4])
    if frozen:
        for p in model.vision_model.parameters():
            p.requires_grad_(False)
    ref = per_pair_reference(model, b)
    got = grouped_loss(model, b, frozen)
    assert torch.allclose(ref, got, atol=1e-5), (ref.item(), got.item())
    ref.backward()
    ref_grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad()
    got.backward()
    assert ref_grads
    for n, p in model.named_parameters():
        if n in ref_grads:
            assert torch.allclose(ref_grads[n], p.grad, atol=1e-5), n
    if frozen:
        assert all(p.grad is None for p in model.vision_model.parameters())


def test_pad_tokens_do_not_change_loss():
    model = tiny_model().eval()
    b = tiny_batch(2, [2, 2])
    longer = dict(b)
    n = b["answer_ids"].shape[0]
    longer["answer_ids"] = torch.cat([b["answer_ids"], torch.zeros(n, 6, dtype=torch.long)], dim=1)
    longer["answer_mask"] = torch.cat([b["answer_mask"], torch.zeros(n, 6, dtype=torch.long)], dim=1)
    assert torch.allclose(grouped_loss(model, b, True), grouped_loss(model, longer, True), atol=1e-6)


def overfit_pair():
    """One image, one pair; the answer starts with a [CLS]-like id (3) that differs from bos (1)."""
    g = torch.Generator().manual_seed(1)
    return {
        "pixel_values": torch.randn(1, 3, 32, 32, generator=g),
        "image_index": torch.tensor([0]),
        "input_ids": torch.tensor([[3, 10, 11, 2]]),
        "attention_mask": torch.ones(1, 4, dtype=torch.long),
        "answer_ids": torch.tensor([[3, 20, 21, 22, 2]]),
        "answer_mask": torch.ones(1, 5, dtype=torch.long),
        "n_pairs": 1,
    }


def test_first_decoder_input_is_bos_not_cls():
    model = tiny_model()
    b = overfit_pair()
    ids = decoder_input_ids(model, b["answer_ids"], b["answer_mask"])
    with pytest.raises(ValueError, match="first token"):
        decoder_input_ids(model, b["answer_ids"], torch.zeros_like(b["answer_mask"]))
    assert ids[0, 0].item() == model.config.text_config.bos_token_id != b["answer_ids"][0, 0].item()
    assert torch.equal(ids[:, 1:], b["answer_ids"][:, 1:])
    assert b["answer_ids"][0, 0].item() == 3  # the input batch is not modified in place


def test_teacher_forced_argmax_equals_greedy_generate():
    """After overfitting through the grouped loss path, the argmax under teacher forcing (decoder inputs from the
    loss path) must be what `generate` produces. Fails when the first decoder input is [CLS] instead of bos."""
    model = tiny_model()
    for p in model.vision_model.parameters():
        p.requires_grad_(False)
    b = overfit_pair()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-3)
    model.eval()
    for _ in range(300):
        opt.zero_grad()
        grouped_loss(model, b, True).backward()
        opt.step()
    with torch.no_grad():
        emb = model.vision_model(pixel_values=b["pixel_values"])[0]
        img_mask = torch.ones(emb.shape[:2], dtype=torch.long)
        q = model.text_encoder(
            input_ids=b["input_ids"],
            attention_mask=b["attention_mask"],
            encoder_hidden_states=emb,
            encoder_attention_mask=img_mask,
        )[0]
        logits = model.text_decoder(
            input_ids=decoder_input_ids(model, b["answer_ids"], b["answer_mask"]),
            attention_mask=b["answer_mask"],
            encoder_hidden_states=q,
            encoder_attention_mask=b["attention_mask"],
        ).logits
        forced = logits[:, :-1].argmax(-1)[0].tolist()
        generated = model.generate(
            input_ids=b["input_ids"],
            pixel_values=b["pixel_values"],
            attention_mask=b["attention_mask"],
            max_new_tokens=8,
            do_sample=False,
            num_beams=1,
        )[0].tolist()
    assert generated[0] == model.config.text_config.bos_token_id
    assert forced == b["answer_ids"][0, 1:].tolist(), "overfit did not converge"
    assert generated[1:] == forced


@pytest.mark.slow
def test_real_blip_parity_on_three_pairs():
    """Real Salesforce/blip-vqa-base (CPU, needs network): teacher-forced argmax vs greedy generate, per pair,
    batch size 1 (generate does not mask question padding). Prints the agreement for before/after bookkeeping."""
    transformers = pytest.importorskip("transformers")
    from PIL import Image

    name = "Salesforce/blip-vqa-base"
    proc = transformers.BlipProcessor.from_pretrained(name)
    model = transformers.BlipForQuestionAnswering.from_pretrained(name).eval()
    img = Image.new("RGB", (384, 384), (120, 80, 40))
    pairs = [("what is in the picture?", "a brown wall"), ("is it dark?", "no"), ("where is the sky?", "above")]
    agree = {"bos": 0, "cls": 0}
    for question, answer in pairs:
        enc = proc(images=img, text=question, return_tensors="pt")
        ans = proc.tokenizer(answer, return_tensors="pt")["input_ids"]
        with torch.no_grad():
            emb = model.vision_model(pixel_values=enc["pixel_values"])[0]
            q = model.text_encoder(
                input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], encoder_hidden_states=emb
            )[0]
            gen = model.generate(**enc, max_new_tokens=ans.shape[1] - 1, do_sample=False, num_beams=1)[0, 1:].tolist()
            # Feed generate's own tokens back as decoder input: the argmax at each position must reproduce them.
            # (Feeding the gold answer diverges from generate whenever the model is not already right.)
            bos = model.config.text_config.bos_token_id
            cls = int(ans[0, 0])
            for tag, first in (("bos", bos), ("cls", cls)):
                ids = torch.tensor([[first] + gen[:-1]])
                forced = model.text_decoder(input_ids=ids, encoder_hidden_states=q).logits[0].argmax(-1).tolist()
                agree[tag] += int(forced == gen)
    print("teacher-forced == generate, pairs agreeing:", agree)
    assert agree["bos"] == len(pairs)
