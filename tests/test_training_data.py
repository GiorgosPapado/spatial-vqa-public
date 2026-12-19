import json

import pytest

torch = pytest.importorskip("torch")

from spvqa.training import data  # noqa: E402
from spvqa.training.run import config_sha256, resolve_train_config  # noqa: E402


class StubTok:
    """Whitespace tokenizer: 0 = pad, 1/2 = cls/sep; mimics the HF call signature used by the collators."""
    model_max_length = 12

    def _enc(self, text):
        return [1] + [3 + len(w) for w in text.split()] + [2]

    def __call__(self, texts, padding=False, truncation=False, max_length=None, return_tensors=None):
        enc = [self._enc(t) for t in texts]
        if truncation and max_length:
            enc = [e[:max_length] for e in enc]
        if not padding:
            return {"input_ids": enc}
        width = (max_length or self.model_max_length) if padding == "max_length" else max(map(len, enc))
        ids = [e + [0] * (width - len(e)) for e in enc]
        return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor([[int(i != 0) for i in r] for r in ids])}


def items():
    px = torch.zeros(3, 4, 4)
    return [{"pixel_values": px, "questions": ["a b", "c"], "answers": ["x y z", "w"]},
            {"pixel_values": px + 1, "questions": ["d e f g"], "answers": ["v"]}]


def test_grouped_collate_dynamic_padding_and_index():
    b = data.grouped_collate(StubTok(), 32, 32)(items())
    assert b["pixel_values"].shape[0] == 2 and b["n_pairs"] == 3
    assert b["image_index"].tolist() == [0, 0, 1]
    assert b["input_ids"].shape == (3, 6)       # longest question: cls + 4 words + sep
    assert b["answer_ids"].shape == (3, 5)      # cls + 3 words + sep
    assert b["answer_mask"].sum(dim=1).tolist() == [5, 3, 3]


def test_original_collate_pads_to_fixed_lengths_and_keeps_pad_labels():
    its = [{"pixel_values": torch.zeros(3, 4, 4), "question": "a b", "answer": "x"}] * 2
    b = data.original_collate(StubTok(), q_len=9)(its)
    assert b["input_ids"].shape == (2, 9) and b["labels"].shape == (2, 12)
    assert (b["labels"][:, -1] == 0).all()      # pad ids stay in the labels, as in the original


def test_check_truncation_counts_over_cap():
    qa = [{"question": "a b c d e", "answer": "x"}, {"question": "a", "answer": "x y"}]
    r = data.check_truncation(StubTok(), qa, q_cap=5, a_cap=3)
    assert (r["q_max"], r["a_max"], r["q_over_cap"], r["a_over_cap"]) == (7, 4, 1, 1)


def test_batches_depend_only_on_seed_and_epoch():
    a = data.make_batches(10, 3, seed=1, epoch=0)
    assert a == data.make_batches(10, 3, seed=1, epoch=0)
    assert a != data.make_batches(10, 3, seed=1, epoch=1)
    assert sorted(i for b in a for i in b) == list(range(10))


def test_read_qa_and_manifest_hash(tmp_path):
    rows = [{"image_id": "b", "question": "q", "answer": "a"}, {"image_id": "a", "question": "q2", "answer": "a2"}]
    (tmp_path / "qa.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    (tmp_path / data.MANIFEST).write_text("{}", encoding="utf-8")
    assert [r["image_id"] for r in data.read_qa(tmp_path)] == ["a", "b"]
    assert len(data.data_manifest_sha256(tmp_path)) == 64
    assert [g for g, _ in data.group_by_image(data.read_qa(tmp_path))] == ["a", "b"]


def test_recipe_resolution():
    cfg = {"train": {"recipe": "optimized", "lr": 1, "recipes": {"optimized": {"images_per_batch": 4},
                                                                 "original_style": {"batch_size": 6}}}}
    t = resolve_train_config(cfg)
    assert t["recipe"] == "optimized" and t["images_per_batch"] == 4 and "recipes" not in t
    o = resolve_train_config(cfg, "original_style", {"batch_size": 2, "max_steps": None})
    assert o["batch_size"] == 2 and "max_steps" not in o and "images_per_batch" not in o
    with pytest.raises(ValueError):
        resolve_train_config(cfg, "nope")
    assert config_sha256(t, 1, "m") != config_sha256(o, 1, "m")
