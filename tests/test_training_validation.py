"""Phase 5: per-epoch validation, best-epoch selection, resume, RNG round-trip and the question-mix cap."""

import json
import random

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from spvqa.training import loop  # noqa: E402
from spvqa.training.loss import grouped_loss  # noqa: E402
from spvqa.training.mix import SPATIAL_TYPES, cap_question_mix  # noqa: E402
from tiny_blip import tiny_batch, tiny_model  # noqa: E402


def make_loader(index_batches, epoch=0):
    for idx in index_batches:
        yield tiny_batch(len(idx), [1 + i % 3 for i in idx], seed=sum(idx) + 7)


FIXED = tiny_batch(2, [2, 1], seed=99)


def validator(model):
    """Deterministic function of the weights: negative loss on a fixed batch (higher is better)."""
    model.eval()
    with torch.no_grad():
        m = -float(grouped_loss(model, FIXED, True))
    return {"val_loss": -m, "selection_metric": m}


def run(tmp, saved, epochs=3, **over):
    tcfg = {"epochs": epochs, "lr": 1e-2, "precision": "fp32", "save_resume": True, **over}
    model = tiny_model()
    for p in model.vision_model.parameters():
        p.requires_grad_(False)
    m = loop.fit(
        model,
        tcfg=tcfg,
        seed=3,
        n_items=8,
        batch_size=2,
        make_loader=make_loader,
        loss_fn=lambda mod, b: grouped_loss(mod, b, True),
        out_dir=tmp,
        device=torch.device("cpu"),
        config_sha256="c",
        data_sha256="d",
        frozen_vision=True,
        validate=validator,
        save_best=lambda: saved.append(len(saved)),
        save_last=lambda: saved.append("last"),
    )
    return model, m


def test_history_has_one_entry_per_epoch_and_best_is_the_argmax(tmp_path):
    saved = []
    _, m = run(tmp_path, saved, epochs=2)
    assert [h["epoch"] for h in m["val_history"]] == [1, 2]
    metrics = [h["selection_metric"] for h in m["val_history"]]
    assert m["best"]["epoch"] == 1 + metrics.index(max(metrics))
    assert m["best"]["metric"] == max(metrics)
    assert saved[-1] == "last" and len(saved) - 1 >= 1  # save_best at least for epoch 1, last once at the end
    assert json.loads((tmp_path / "metrics.json").read_text())["best"] == m["best"]


def test_best_is_saved_only_on_strict_improvement(tmp_path):
    scores = iter([0.5, 0.5, 0.4, 0.9])
    saved = []
    tcfg = {"epochs": 4, "lr": 1e-2, "precision": "fp32"}
    m = loop.fit(
        tiny_model(),
        tcfg=tcfg,
        seed=3,
        n_items=4,
        batch_size=2,
        make_loader=make_loader,
        loss_fn=lambda mod, b: grouped_loss(mod, b, False),
        out_dir=tmp_path,
        device=torch.device("cpu"),
        validate=lambda model: {"selection_metric": next(scores)},
        save_best=lambda: saved.append(1),
    )
    assert m["best"] == {"metric": 0.9, "epoch": 4} and len(saved) == 2  # epoch 1 and epoch 4, not the tie


def test_resume_after_epoch_one_gives_the_same_history_and_best(tmp_path):
    _, full = run(tmp_path / "full", [])
    spe = 4  # 8 items / batch 2, grad_accum 1
    _, part = run(tmp_path / "part", [], max_steps=spe)
    assert [h["epoch"] for h in part["val_history"]] == [1] and part["epochs_done"] == 1
    _, resumed = run(tmp_path / "part", [], resume=True)
    assert resumed["best"]["epoch"] == full["best"]["epoch"]
    assert [h["epoch"] for h in resumed["val_history"]] == [1, 2, 3]
    for a, b in zip(full["val_history"], resumed["val_history"]):
        assert a["selection_metric"] == pytest.approx(b["selection_metric"], abs=1e-5)
    assert resumed["steps"] == full["steps"]


def test_python_and_numpy_rng_state_round_trips_under_weights_only(tmp_path):
    np = pytest.importorskip("numpy")
    random.seed(11)
    np.random.seed(11)
    random.random(), np.random.rand()
    path = tmp_path / "rng.pt"
    torch.save(loop.py_np_rng_state(), path)
    expect = (random.random(), float(np.random.rand()))
    random.seed(0)
    np.random.seed(0)
    loop.set_py_np_rng_state(torch.load(path, map_location="cpu", weights_only=True))
    assert (random.random(), float(np.random.rand())) == expect


def test_resume_file_carries_best_history_and_rng(tmp_path):
    run(tmp_path, [], epochs=2)
    ck = torch.load(tmp_path / "resume.pt", map_location="cpu", weights_only=True)
    assert ck["state"]["best"] is not None and len(ck["state"]["val_history"]) == 2
    assert {"py", "np"} <= ck["rng_py_np"].keys()


def make_qa(n_spatial, n_there, n_count):
    rows = [
        {"image_id": f"i{i}", "type": SPATIAL_TYPES[i % 3], "question": "q", "answer": "a"} for i in range(n_spatial)
    ]
    rows += [{"image_id": f"t{i}", "type": "what_is_there", "question": "q", "answer": "a"} for i in range(n_there)]
    rows += [{"image_id": f"c{i}", "type": "count_class", "question": "q", "answer": "a"} for i in range(n_count)]
    return rows


def test_mix_cap_reaches_the_fraction_is_seeded_and_keeps_spatial_pairs():
    qa = make_qa(30, 40, 50)
    out, rep = cap_question_mix(qa, 0.5, seed=1)
    spatial = [r for r in out if r["type"] in SPATIAL_TYPES]
    assert len(spatial) == 30 and len(spatial) / len(out) >= 0.5 and rep["spatial_frac_after"] >= 0.5
    assert rep["before"]["what_is_there"] == 40 and rep["after"]["what_is_there"] + rep["after"]["count_class"] == 30
    assert rep["n_before"] == 120 and rep["n_after"] == len(out)
    again, _ = cap_question_mix(qa, 0.5, seed=1)
    assert again == out
    other, _ = cap_question_mix(qa, 0.5, seed=2)
    assert other != out
    assert [r["image_id"] for r in out] == sorted((r["image_id"] for r in out), key=[r["image_id"] for r in qa].index)


def test_mix_cap_leaves_a_dataset_that_already_meets_the_fraction_unchanged():
    qa = make_qa(30, 5, 5)
    out, rep = cap_question_mix(qa, 0.5, seed=1)
    assert out == qa and rep["before"] == rep["after"]


def test_mix_cap_refuses_without_spatial_pairs_and_bad_fraction():
    with pytest.raises(ValueError, match="no spatial"):
        cap_question_mix(make_qa(0, 3, 3), 0.5, seed=1)
    with pytest.raises(ValueError, match="min_spatial_frac"):
        cap_question_mix(make_qa(3, 3, 3), 1.0, seed=1)
