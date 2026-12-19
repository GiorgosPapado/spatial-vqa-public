"""Plain PyTorch training loop: AdamW, fp16/bf16 autocast, resumable, deterministic order, metrics.json."""

from __future__ import annotations

import json
import logging
import math
import random
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Iterable

import torch

log = logging.getLogger(__name__)
WARMUP_STEPS = 3  # optimizer steps excluded from the timing statistics


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        import numpy as np

        np.random.seed(seed % 2**32)
    except ImportError:
        pass


def py_np_rng_state() -> dict[str, Any]:
    """python and numpy RNG state as plain lists/numbers, so torch.load(weights_only=True) can read it back."""
    ver, internal, gauss = random.getstate()
    out: dict[str, Any] = {"py": [ver, list(internal), gauss], "np": None}
    try:
        import numpy as np

        name, keys, pos, has_gauss, cached = np.random.get_state()
        out["np"] = [name, keys.tolist(), int(pos), int(has_gauss), float(cached)]
    except ImportError:
        pass
    return out


def set_py_np_rng_state(state: dict[str, Any]) -> None:
    ver, internal, gauss = state["py"]
    random.setstate((ver, tuple(internal), gauss))
    if state.get("np") is not None:
        import numpy as np

        name, keys, pos, has_gauss, cached = state["np"]
        np.random.set_state((name, np.array(keys, dtype=np.uint32), pos, has_gauss, cached))


def resolve_precision(name: str, device: torch.device) -> tuple[str, torch.dtype | None]:
    """'auto' -> bf16 if the GPU supports it, else fp16; CPU -> fp32. Returns (name, autocast dtype or None)."""
    if device.type != "cuda":
        return "fp32", None
    if name == "auto":
        name = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    return name, {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": None}[name]


def gpu_stats() -> dict[str, float] | None:
    """Temperature (C) and memory used (MiB) of GPU 0 from nvidia-smi; None if unavailable."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.split(",")
        return {"temp_c": float(out[0]), "mem_used_mib": float(out[1])}
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def lr_factor(step: int, total_steps: int, warmup_steps: int) -> float:
    """LR multiplier for the optimizer update number `step` (0-based): linear warmup, then cosine decay to 0."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def steps_per_epoch(n_items: int, batch_size: int, accum: int) -> int:
    """Optimizer updates in one epoch (the last accumulation group may be short)."""
    return math.ceil(math.ceil(n_items / batch_size) / accum)


def group_size(pos: int, n_batches: int, accum: int) -> int:
    """Micro-batches in the accumulation group that holds micro-batch `pos` of an epoch of `n_batches`."""
    return min(accum, n_batches - (pos // accum) * accum)


def make_scheduler(opt: Any, tcfg: dict[str, Any], total_steps: int) -> tuple[Any, bool]:
    """(scheduler, steps_per_update). lr_schedule 'warmup_cosine' (default) steps every optimizer update;
    'exponential' is the original per-epoch ExponentialLR. total_steps must not depend on max_steps, so a
    stopped-and-resumed run follows the same curve."""
    name = str(tcfg.get("lr_schedule", "warmup_cosine"))
    if name == "exponential":
        return torch.optim.lr_scheduler.ExponentialLR(opt, gamma=float(tcfg.get("lr_gamma", 0.9))), False
    if name != "warmup_cosine":
        raise ValueError(f"unknown train.lr_schedule {name!r}; choose 'warmup_cosine' or 'exponential'")
    warmup = max(1, round(float(tcfg.get("warmup_frac", 0.03)) * total_steps))
    return torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, total_steps, warmup)), True


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def _to_device(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


def evaluate(
    model: Any, batches: Iterable[dict], loss_fn: Callable, device: torch.device, autocast_dtype: torch.dtype | None
) -> dict[str, float]:
    """Mean loss weighted by answer tokens (loss only, not a quality measure)."""
    was_training = model.training
    model.eval()
    total, tokens, pairs = 0.0, 0, 0
    with torch.no_grad():
        for batch in batches:
            batch = _to_device(batch, device)
            with torch.autocast(device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
                loss = loss_fn(model, batch)
            n = int(batch["answer_mask"][:, 1:].sum())
            total += float(loss) * n
            tokens += n
            pairs += int(batch["n_pairs"])
    model.train(was_training)
    return {"loss": total / max(tokens, 1), "answer_tokens": tokens, "pairs": pairs}


def fit(
    model: Any,
    *,
    tcfg: dict[str, Any],
    seed: int,
    n_items: int,
    batch_size: int,
    make_loader: Callable[[list[list[int]], int], Iterable[dict]],
    loss_fn: Callable,
    out_dir: Path,
    device: torch.device,
    config_sha256: str = "",
    data_sha256: str = "",
    frozen_vision: bool = False,
    extra_metrics: dict[str, Any] | None = None,
    validate: Callable[[Any], dict[str, Any]] | None = None,
    save_best: Callable[[], None] | None = None,
    save_last: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Train and return the metrics dict (also written to out_dir/metrics.json).

    make_loader(index_batches, epoch) yields collated batches for those index lists; the epoch lets the training
    loader make per-epoch decisions such as the flip augmentation (a pure function of seed, epoch and image). The
    index lists of an epoch depend only on (seed, epoch), so a resumed run continues with the very batch it stopped at.
    tcfg keys: epochs, lr, weight_decay, lr_schedule (warmup_cosine | exponential), warmup_frac, lr_gamma,
    precision, grad_accum, grad_clip, max_steps, save_resume, save_every, resume, gradient_checkpointing.

    validate(model) runs after every completed epoch and returns a dict with 'selection_metric' (float or None;
    higher is better; the macro exact match on val). The history goes into metrics 'val_history'; the epoch with the
    strictly highest metric (earliest on ties) is 'best' and save_best() is called for it. save_last() is called when
    the run ends ok. Both the history and the best entry live in resume.pt, so a resumed run selects the same epoch.
    """
    from .data import make_batches

    out_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    prec_name, amp_dtype = resolve_precision(str(tcfg.get("precision", "auto")), device)
    frac = tcfg.get("gpu_memory_fraction")
    if frac and device.type == "cuda":
        # Windows lets CUDA spill into shared system memory (silently slow); a cap makes "does not fit" an OOM
        torch.cuda.set_per_process_memory_fraction(float(frac))
    model.to(device)
    if tcfg.get("gradient_checkpointing"):
        model.gradient_checkpointing_enable()
    model.train()
    if frozen_vision:
        model.vision_model.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        params, lr=float(tcfg["lr"]), weight_decay=float(tcfg.get("weight_decay", 0.01)), fused=device.type == "cuda"
    )  # fused: no foreach temporaries (matters on 6 GB)
    accum, epochs = int(tcfg.get("grad_accum", 1)), int(tcfg["epochs"])
    sched, sched_per_step = make_scheduler(opt, tcfg, epochs * steps_per_epoch(n_items, batch_size, accum))
    scaler = torch.amp.GradScaler("cuda", enabled=prec_name == "fp16")
    max_steps = tcfg.get("max_steps")
    clip = tcfg.get("grad_clip")
    st: dict[str, Any] = {
        "step": 0,
        "epoch": 0,
        "micro_in_epoch": 0,
        "losses": [],
        "step_s": [],
        "data_s": [],
        "pairs": [],
        "val_history": [],
        "best": None,
    }

    resume_path = out_dir / "resume.pt"
    if tcfg.get("resume") and resume_path.exists():
        ck = torch.load(resume_path, map_location="cpu", weights_only=True)
        if ck["config_sha256"] != config_sha256 or ck["data_sha256"] != data_sha256:
            raise RuntimeError("resume.pt was written with a different config or data manifest")
        named = dict(model.named_parameters())
        with torch.no_grad():
            for k, v in ck["trainable"].items():
                named[k].copy_(v)
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        st = ck["state"]
        st.setdefault("val_history", [])
        st.setdefault("best", None)
        torch.set_rng_state(ck["rng_cpu"])
        if ck.get("rng_py_np") is not None:
            set_py_np_rng_state(ck["rng_py_np"])
        if ck.get("rng_cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(ck["rng_cuda"])
        log.info("resumed at step %d (epoch %d, micro-batch %d)", st["step"], st["epoch"], st["micro_in_epoch"])

    def save_resume() -> None:
        trainable = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
        torch.save(
            {
                "trainable": trainable,
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "scaler": scaler.state_dict(),
                "state": st,
                "rng_cpu": torch.get_rng_state(),
                "rng_py_np": py_np_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "config_sha256": config_sha256,
                "data_sha256": data_sha256,
            },
            resume_path,
        )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    smi_peak = {"temp_c": 0.0, "mem_used_mib": 0.0}
    status, t_run = "ok", time.perf_counter()

    def sample_smi() -> None:
        s = gpu_stats()
        if s:
            smi_peak["temp_c"] = max(smi_peak["temp_c"], s["temp_c"])
            smi_peak["mem_used_mib"] = max(smi_peak["mem_used_mib"], s["mem_used_mib"])

    def run_validation() -> None:
        res = dict(validate(model))
        res["epoch"] = st["epoch"]
        st["val_history"].append(res)
        metric = res.get("selection_metric")
        if metric is not None and (st["best"] is None or metric > st["best"]["metric"]):
            st["best"] = {"metric": float(metric), "epoch": st["epoch"]}
            if save_best is not None:
                save_best()
        log.info("epoch %d val %s best %s", st["epoch"], res, st["best"])
        model.train()  # validate may leave eval mode on
        if frozen_vision:
            model.vision_model.eval()

    try:
        done = False
        while st["epoch"] < epochs and not done:
            batches = make_batches(n_items, batch_size, seed, st["epoch"])
            loader = iter(make_loader(batches[st["micro_in_epoch"] :], st["epoch"]))
            t_step = time.perf_counter()
            data_s, step_pairs, step_loss, micro = 0.0, 0, 0.0, 0
            while True:
                t0 = time.perf_counter()
                batch = next(loader, None)
                if batch is None:
                    break
                batch = _to_device(batch, device)
                data_s += time.perf_counter() - t0
                with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    loss = loss_fn(model, batch)
                gsize = group_size(st["micro_in_epoch"], len(batches), accum)  # the last group may be short
                scaler.scale(loss / gsize).backward()
                step_loss += float(loss.detach()) / gsize
                step_pairs += int(batch["n_pairs"])
                micro += 1
                st["micro_in_epoch"] += 1
                if micro < accum and st["micro_in_epoch"] < len(batches):
                    continue
                if clip:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(params, float(clip))
                scale_before = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                # fp16: a lowered loss scale means the GradScaler skipped opt.step() (inf/nan grads); skip the LR step too
                if sched_per_step and scaler.get_scale() >= scale_before:
                    sched.step()
                _sync(device)
                st["step"] += 1
                st["losses"].append(step_loss)
                st["step_s"].append(time.perf_counter() - t_step)
                st["data_s"].append(data_s)
                st["pairs"].append(step_pairs)
                if st["step"] % 5 == 0 or st["step"] == 1:
                    sample_smi()
                    log.info(
                        "step %d loss %.4f %.2fs/step pairs %d", st["step"], step_loss, st["step_s"][-1], step_pairs
                    )
                every = int(tcfg.get("save_every", 0) or 0)
                if every and st["step"] % every == 0 and tcfg.get("save_resume", True):
                    save_resume()
                micro, data_s, step_pairs, step_loss = 0, 0.0, 0, 0.0
                t_step = time.perf_counter()
                if max_steps and st["step"] >= int(max_steps):
                    done = True
                    break
            if not done or st["micro_in_epoch"] >= len(batches):
                if not sched_per_step:
                    sched.step()
                st["epoch"] += 1
                st["micro_in_epoch"] = 0
                if validate is not None:
                    run_validation()
                    if tcfg.get("save_resume", True):
                        save_resume()
    except torch.OutOfMemoryError as e:
        status = "oom"
        log.error("CUDA out of memory: %s", str(e).splitlines()[0])
    sample_smi()
    metrics = summarize(
        st,
        status=status,
        seed=seed,
        config_sha256=config_sha256,
        data_sha256=data_sha256,
        precision=prec_name,
        batch_size=batch_size,
        grad_accum=accum,
        frozen_vision=frozen_vision,
        wall_s=time.perf_counter() - t_run,
        smi_peak=smi_peak,
        device=device,
        n_trainable=sum(p.numel() for p in params),
    )
    metrics.update(extra_metrics or {})
    metrics["val_history"] = st["val_history"]
    metrics["best"] = st["best"]
    metrics["selection_metric"] = "macro exact match over question types on val"
    if status == "ok" and save_last is not None:
        save_last()
    if status == "ok" and tcfg.get("save_resume", True) and st["step"]:
        save_resume()
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    return metrics


def summarize(st: dict[str, Any], *, device: torch.device, smi_peak: dict[str, float], **fixed: Any) -> dict[str, Any]:
    steps = st["step_s"][WARMUP_STEPS:]
    pairs = st["pairs"][WARMUP_STEPS:]
    m: dict[str, Any] = dict(fixed)
    m.update(
        {
            "steps": st["step"],
            "epochs_done": st["epoch"],
            "pairs_total": sum(st["pairs"]),
            "loss_first": st["losses"][0] if st["losses"] else None,
            "loss_last": st["losses"][-1] if st["losses"] else None,
            "losses": st["losses"],
            "step_seconds": st["step_s"],
            "data_seconds": st["data_s"],
            "pairs_per_step": st["pairs"],
            "warmup_steps_excluded": WARMUP_STEPS,
        }
    )
    if steps:
        m.update(
            {
                "s_per_step": statistics.fmean(steps),
                "s_per_pair": sum(steps) / max(sum(pairs), 1),
                "pairs_per_s": sum(pairs) / sum(steps),
                "data_s_per_step": statistics.fmean(st["data_s"][WARMUP_STEPS:]),
            }
        )
    if device.type == "cuda":
        m.update(
            {
                "torch_max_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                "torch_max_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
                "nvidia_smi_peak_temp_c": smi_peak["temp_c"],
                "nvidia_smi_peak_mem_used_mib": smi_peak["mem_used_mib"],
            }
        )
    return m
