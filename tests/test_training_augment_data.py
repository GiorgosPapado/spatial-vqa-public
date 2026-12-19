"""Flip augmentation in the training data path: item pixels/texts, hash rules, golden hash, the per-epoch decision."""

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
PIL_Image = pytest.importorskip("PIL.Image")

from spvqa.training import data  # noqa: E402
from spvqa.training.augment import MIRROR_VERSION, flip_for, mirror_pair  # noqa: E402
from spvqa.training.run import _loaders, config_sha256, full_config_sha256, hflip_p  # noqa: E402

QA = [
    {"image_id": "a", "type": "yes_no", "question": "Is the cup to the left of the bowl?", "answer": "Yes."},
    {"image_id": "a", "type": "where", "question": "Where is the cup?", "answer": "To the right of the bowl."},
    {"image_id": "b", "type": "count_total", "question": "How many objects are there?", "answer": "2."},
]


class RawProcessor:
    """Returns the image itself as a (3,H,W) float tensor, so pixel equality is checkable."""

    def __call__(self, image, return_tensors=None):
        t = torch.from_numpy(np.array(image, dtype=np.float32))  # (H, W, 3)
        return {"pixel_values": t.permute(2, 0, 1).unsqueeze(0)}


@pytest.fixture
def imgs(tmp_path):
    for name in ("a", "b"):
        im = PIL_Image.new("RGB", (6, 4))
        for x in range(6):
            for y in range(4):
                im.putpixel((x, y), (x * 40, y * 10, 7))  # left-right asymmetric
        im.save(tmp_path / f"{name}.jpg", quality=100)
    return tmp_path


def mirrored_ref(imgs, image_id):
    with PIL_Image.open(imgs / f"{image_id}.jpg") as im:
        return RawProcessor()(im.convert("RGB").transpose(PIL_Image.Transpose.FLIP_LEFT_RIGHT))["pixel_values"][0]


def test_flipped_image_item_has_mirrored_pixels_and_texts_and_unflipped_is_unchanged(imgs):
    ds = data.ImageDataset(QA, imgs, RawProcessor())
    plain, flipped, as_tuple = ds[0], ds[(0, True)], ds[(0, False)]
    assert torch.equal(flipped["pixel_values"], mirrored_ref(imgs, "a"))
    assert not torch.equal(flipped["pixel_values"], plain["pixel_values"])
    want = [mirror_pair(r) for r in QA[:2]]
    assert flipped["questions"] == [r["question"] for r in want] and flipped["answers"] == [r["answer"] for r in want]
    assert flipped["questions"][0] == "Is the cup to the right of the bowl?"
    assert as_tuple["questions"] == plain["questions"] == [r["question"] for r in QA[:2]]
    assert torch.equal(as_tuple["pixel_values"], plain["pixel_values"])


def test_flipped_pair_item_has_mirrored_pixels_and_texts(imgs):
    ds = data.PairDataset(QA, imgs, RawProcessor())
    f = ds[(1, True)]
    assert torch.equal(f["pixel_values"], mirrored_ref(imgs, "a"))
    assert (f["question"], f["answer"]) == ("Where is the cup?", "To the left of the bowl.")
    assert ds[1]["answer"] == "To the right of the bowl."


def test_default_config_hashes_are_the_pre_change_golden_values():
    """Computed with the code before the augment key existed; a changed value would break resume.pt of finished runs."""
    t = {"recipe": "optimized", "epochs": 5, "lr": 1e-4, "precision": "auto", "grad_accum": 2, "seed": None,
         "images_per_batch": 2, "q_cap": 32, "a_cap": 32, "freeze_vision": True,
         "qa_mix": {"min_spatial_frac": 0.5}, "resume": True, "max_steps": 3}  # fmt: skip
    cfg = {"relations": {"min_score": 0.6}, "detector": {"a": 1}, "depth": {"b": 2}, "qa": {"c": 3}}
    c, f = (
        "bc383d9bfc2d0eb28d76eed2f0cbc30308fcf2c566792bf2da9587f8467b12c7",
        ("741237c3d46e5cd4d1d8ee4d28048731f4d918f7b93865302e245f2102057209"),
    )
    for aug in ({}, {"augment": {"hflip_p": 0.0}}, {"augment": {}}, {"augment": None}):
        assert config_sha256({**t, **aug}, 42, "Salesforce/blip-vqa-base", "abc123") == c
        assert full_config_sha256(cfg, {**t, **aug}, 42, "Salesforce/blip-vqa-base", "abc123") == f


def test_flip_probability_changes_the_hashes_and_is_validated():
    t = {"lr": 1.0}
    half = {**t, "augment": {"hflip_p": 0.5}}
    assert config_sha256(half, 1, "m") != config_sha256(t, 1, "m")
    assert full_config_sha256({}, half, 1, "m") != full_config_sha256({}, t, 1, "m")
    assert config_sha256(half, 1, "m") != config_sha256({**t, "augment": {"hflip_p": 0.25}}, 1, "m")
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        config_sha256({**t, "augment": {"hflip_p": 1.5}}, 1, "m")
    with pytest.raises(ValueError):
        hflip_p({"augment": {"hflip_p": -0.1}})


def test_mirror_version_is_part_of_the_hash_when_flipping(monkeypatch):
    from spvqa.training import augment

    t = {"lr": 1.0, "augment": {"hflip_p": 0.5}}
    before = config_sha256(t, 1, "m")
    monkeypatch.setattr(augment, "MIRROR_VERSION", MIRROR_VERSION + 1)
    assert config_sha256(t, 1, "m") != before


def test_extra_augment_key_stays_in_the_hash_but_inactive_flip_does_not():
    t = {"lr": 1.0}
    base = config_sha256(t, 1, "m")
    assert config_sha256({**t, "augment": {"hflip_p": 0.0, "other": 1}}, 1, "m") != base
    assert config_sha256({**t, "augment": {"other": 1}}, 1, "m") != base
    assert config_sha256({**t, "augment": {"other": 1}}, 1, "m") != config_sha256(
        {**t, "augment": {"other": 2}}, 1, "m"
    )
    assert config_sha256({**t, "augment": {"hflip_p": 0.5, "other": 1}}, 1, "m") != config_sha256(
        {**t, "augment": {"hflip_p": 0.5}}, 1, "m"
    )
    assert config_sha256({**t, "augment": {"hflip_p": None}}, 1, "m") == base


def test_make_loader_batches_mirror_exactly_the_images_flip_for_marks(imgs):
    """Iterates the real DataLoader: pixels and decoded texts of each image follow flip_for for ALL its pairs."""
    pairs = [
        ("Is the cup to the left of the bowl?", "Yes."),
        ("Where is the cup?", "To the right of the bowl."),
        ("Is the cup above the bowl?", "No."),
    ]
    ids = [f"m{k}" for k in range(12)]
    qa = [{"image_id": i, "type": "x", "question": q, "answer": a} for i in ids for q, a in pairs]
    for k, i in enumerate(ids):
        im = PIL_Image.new("RGB", (6, 4))
        for x in range(6):
            for y in range(4):
                im.putpixel((x, y), (x * 40, y * 10, k))  # left-right asymmetric, distinct per image
        im.save(imgs / f"{i}.jpg", quality=100)

    vocab: dict[str, int] = {}

    class Tok:
        def __call__(self, texts, **kw):
            ids_ = torch.tensor([[vocab.setdefault(t, len(vocab))] for t in texts])
            return {"input_ids": ids_, "attention_mask": torch.ones_like(ids_)}

    seed, epoch, p = 5, 1, 0.5
    tcfg = {"recipe": "optimized", "images_per_batch": 12, "q_cap": 8, "a_cap": 8, "augment": {"hflip_p": p}}
    ds, _, make_loader = _loaders(tcfg, Tok(), RawProcessor(), qa, imgs, seed=seed)
    flags = [flip_for(seed, epoch, ds.image_id(i), p) for i in range(len(ds))]
    assert any(flags) and not all(flags)
    (batch,) = list(make_loader([list(range(len(ds)))], epoch))
    inv = {v: k for k, v in vocab.items()}
    qs = [inv[int(t)] for t in batch["input_ids"][:, 0]]
    ans = [inv[int(t)] for t in batch["answer_ids"][:, 0]]
    for g in range(len(ds)):
        image_id = ds.image_id(g)
        want_px = (
            mirrored_ref(imgs, image_id)
            if flags[g]
            else RawProcessor()(PIL_Image.open(imgs / f"{image_id}.jpg"))["pixel_values"][0]
        )
        assert torch.equal(batch["pixel_values"][g], want_px), image_id
        rows = [r for r in qa if r["image_id"] == image_id]
        rows = [mirror_pair(r) for r in rows] if flags[g] else rows
        sel = (batch["image_index"] == g).nonzero().flatten().tolist()
        assert [qs[j] for j in sel] == [r["question"] for r in rows], image_id
        assert [ans[j] for j in sel] == [r["answer"] for r in rows], image_id
    assert batch["n_pairs"] == len(qa)


def test_make_loader_flips_per_image_by_epoch_and_records_counts(imgs):
    qa = [{**r, "image_id": f"i{k}"} for k in range(40) for r in QA[:1]]
    for k in range(40):
        PIL_Image.new("RGB", (4, 4)).save(imgs / f"i{k}.jpg")

    class Tok:
        def __call__(self, texts, **kw):
            return {"input_ids": torch.ones(len(texts), 2, dtype=torch.long),
                    "attention_mask": torch.ones(len(texts), 2, dtype=torch.long)}  # fmt: skip

    counts: dict = {}
    tcfg = {"recipe": "optimized", "images_per_batch": 4, "q_cap": 8, "a_cap": 8, "augment": {"hflip_p": 0.5}}
    ds, _, make_loader = _loaders(tcfg, Tok(), RawProcessor(), qa, imgs, seed=3, flip_counts=counts)
    batches = data.make_batches(len(ds), 4, 3, 0)
    make_loader(batches, 0)
    make_loader(batches, 1)
    want0 = sum(flip_for(3, 0, ds.image_id(i), 0.5) for i in range(40))
    assert counts["0"] == {"items": 40, "flipped": want0}
    assert counts["1"]["flipped"] == sum(flip_for(3, 1, ds.image_id(i), 0.5) for i in range(40))
    # off: nothing is recorded and index batches stay plain ints
    off_counts: dict = {}
    _, _, off = _loaders({**tcfg, "augment": {"hflip_p": 0.0}}, Tok(), RawProcessor(), qa, imgs, 3, off_counts)
    off(batches, 0)
    assert off_counts == {}
