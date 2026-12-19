import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from spvqa.training import loop  # noqa: E402
from spvqa.training.loss import grouped_loss  # noqa: E402
from tiny_blip import tiny_batch, tiny_model  # noqa: E402


def make_loader(index_batches, epoch=0):
    for idx in index_batches:  # batch content depends only on the indices
        yield tiny_batch(len(idx), [1 + i % 3 for i in idx], seed=sum(idx) + 7)


def run(tmp, **over):
    tcfg = {"epochs": 2, "lr": 1e-2, "precision": "fp32", "save_resume": True, **over}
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
    )
    return model, m


def test_fit_writes_metrics_and_freezes_vision(tmp_path):
    before = tiny_model().vision_model.state_dict()
    model, m = run(tmp_path)
    assert m["status"] == "ok" and m["steps"] == 8 and m["epochs_done"] == 2
    saved = json.loads((tmp_path / "metrics.json").read_text())
    assert {
        "seed",
        "config_sha256",
        "data_sha256",
        "step_seconds",
        "s_per_step",
        "pairs_per_s",
        "loss_first",
        "loss_last",
    } <= saved.keys()
    assert saved["seed"] == 3 and saved["config_sha256"] == "c" and saved["data_sha256"] == "d"
    assert saved["loss_last"] < saved["loss_first"]
    for k, v in model.vision_model.state_dict().items():
        assert torch.equal(v, before[k])


def test_resume_matches_uninterrupted_run(tmp_path):
    full, _ = run(tmp_path / "full")
    run(tmp_path / "part", max_steps=3)
    resumed, m = run(tmp_path / "part", resume=True)
    assert m["steps"] == 8
    for (n, a), (_, b) in zip(full.named_parameters(), resumed.named_parameters()):
        assert torch.allclose(a, b, atol=1e-6), n


def test_resume_refuses_different_data(tmp_path):
    run(tmp_path, max_steps=2)
    with pytest.raises(RuntimeError):
        loop.fit(
            tiny_model(),
            tcfg={"epochs": 1, "lr": 1e-2, "resume": True},
            seed=3,
            n_items=8,
            batch_size=2,
            make_loader=make_loader,
            loss_fn=lambda m, b: grouped_loss(m, b, False),
            out_dir=tmp_path,
            device=torch.device("cpu"),
            config_sha256="c",
            data_sha256="OTHER",
        )


def lrs_per_step(tmp, monkeypatch, **over):
    """Learning rate used by the optimizer at every update (recorded from inside AdamW.step)."""
    seen = []

    class Rec(torch.optim.AdamW):
        def step(self, *a, **k):
            seen.append(self.param_groups[0]["lr"])
            return super().step(*a, **k)

    monkeypatch.setattr(torch.optim, "AdamW", Rec)
    run(tmp, **over)
    return seen


def test_warmup_cosine_changes_lr_per_step_and_reaches_peak(tmp_path, monkeypatch):
    lrs = lrs_per_step(tmp_path, monkeypatch, epochs=1, warmup_frac=0.25)  # 4 steps, 1 warmup step
    assert len(lrs) == 4 and lrs[0] == pytest.approx(1e-2)  # warmup of one step already is the peak
    assert lrs[1] == pytest.approx(lrs[0]) and lrs[1] > lrs[2] > lrs[3] >= 0.0  # cosine starts at the peak
    lrs = lrs_per_step(tmp_path / "b", monkeypatch, epochs=2, warmup_frac=0.5)  # 8 steps, 4 warmup steps
    assert lrs[:4] == pytest.approx([2.5e-3, 5e-3, 7.5e-3, 1e-2])
    assert max(lrs) == pytest.approx(1e-2) and lrs[-1] < lrs[4]


def test_exponential_schedule_stays_selectable_and_is_per_epoch(tmp_path, monkeypatch):
    lrs = lrs_per_step(tmp_path, monkeypatch, epochs=2, lr_schedule="exponential", lr_gamma=0.5)
    assert lrs == pytest.approx([1e-2] * 4 + [5e-3] * 4)


def test_unknown_lr_schedule_is_refused(tmp_path):
    with pytest.raises(ValueError, match="lr_schedule"):
        run(tmp_path, lr_schedule="linear")


def test_lr_factor_and_group_size():
    assert loop.lr_factor(0, 100, 10) == pytest.approx(0.1)
    assert loop.lr_factor(9, 100, 10) == pytest.approx(1.0)
    assert loop.lr_factor(100, 100, 10) == pytest.approx(0.0, abs=1e-12)
    assert [loop.group_size(p, 5, 2) for p in range(5)] == [2, 2, 2, 2, 1]
    assert loop.steps_per_epoch(5, 1, 2) == 3 and loop.steps_per_epoch(8, 2, 1) == 4


def test_short_last_accumulation_group_is_scaled_by_its_real_size(tmp_path, monkeypatch):
    """5 micro-batches, accum=2: the third update has one micro-batch and must see its plain gradient."""
    grads = []

    class Rec(torch.optim.AdamW):
        def step(self, *a, **k):
            grads.append([None if p.grad is None else p.grad.clone() for p in self.param_groups[0]["params"]])
            return super().step(*a, **k)

    monkeypatch.setattr(torch.optim, "AdamW", Rec)
    model = tiny_model()
    for p in model.vision_model.parameters():
        p.requires_grad_(False)
    tcfg = {"epochs": 1, "lr": 0.0, "precision": "fp32", "grad_accum": 2}  # lr 0: weights stay at their init
    loop.fit(
        model,
        tcfg=tcfg,
        seed=3,
        n_items=5,
        batch_size=1,
        make_loader=make_loader,
        loss_fn=lambda mod, b: grouped_loss(mod, b, True),
        out_dir=tmp_path,
        device=torch.device("cpu"),
        frozen_vision=True,
    )
    assert len(grads) == 3
    from spvqa.training.data import make_batches

    last = make_batches(5, 1, 3, 0)[-1]
    ref_model = tiny_model()
    for p in ref_model.vision_model.parameters():
        p.requires_grad_(False)
    grouped_loss(ref_model, next(make_loader([last])), True).backward()
    ref = [p.grad for p in ref_model.parameters() if p.requires_grad]
    assert len(ref) == len(grads[-1])
    for got, want in zip(grads[-1], ref):
        assert (got is None) == (want is None)
        if got is not None:
            assert torch.allclose(got, want, atol=1e-6)


def test_precision_resolution_on_cpu():
    assert loop.resolve_precision("fp16", torch.device("cpu")) == ("fp32", None)
