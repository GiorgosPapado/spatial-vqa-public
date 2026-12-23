"""`train` command: resolve the recipe from the config, build model/data, run the loop, validate, checkpoint."""

from __future__ import annotations

import hashlib
import json
import logging
import random
import subprocess
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)
RECIPES = ("original_style", "optimized")
# train.* keys that control how a run is executed, not what it computes: a resume may change them
HASH_EXCLUDED_KEYS = frozenset(
    {"resume", "max_steps", "save_every", "save_resume", "num_workers", "gpu_memory_fraction"}
)
VAL_PROTOCOL = (
    "per-epoch val: greedy evaluation.generate (decoder starts from the model's bos, no padding), exact match from "
    "evaluation.metrics, selection by macro EM over question types. For optimized (grouped loss) this is the "
    "training decoder-start convention; for original_style the training labels start from [CLS] (loss.py) so the "
    "selection metric uses a different decoder start than that recipe trained with. Training is unchanged."
)
FULL_CONFIG_SECTIONS = ("relations", "detector", "depth", "qa")


def resolve_train_config(
    cfg: dict[str, Any], recipe: str | None = None, overrides: dict[str, Any] | None = None
) -> dict[str, Any]:
    """cfg['train'] without the 'recipes' table, overlaid with the chosen recipe's block and then `overrides`."""
    train = dict(cfg.get("train") or {})
    recipes = train.pop("recipes", {}) or {}
    name = recipe or train.get("recipe", "optimized")
    if name not in RECIPES:
        raise ValueError(f"unknown train.recipe {name!r}; choose one of {RECIPES}")
    out = {**train, **(recipes.get(name) or {}), **{k: v for k, v in (overrides or {}).items() if v is not None}}
    out["recipe"] = name
    return out


def hflip_p(tcfg: dict[str, Any]) -> float:
    """train.augment.hflip_p (0 when absent); raises outside [0, 1]."""
    p = float((tcfg.get("augment") or {}).get("hflip_p") or 0.0)
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"train.augment.hflip_p must be within [0, 1], got {p}")
    return p


def hashed_train_config(tcfg: dict[str, Any]) -> dict[str, Any]:
    """tcfg without the run-control keys, which may change between a run and its resume. `augment` is left out when
    hflip_p is 0 or absent (so the hashes of runs made before the augmentation existed do not change); otherwise it is
    included together with MIRROR_VERSION."""
    from .augment import MIRROR_VERSION

    out = {k: v for k, v in tcfg.items() if k not in HASH_EXCLUDED_KEYS and k != "augment"}
    p = hflip_p(tcfg)
    aug = {k: v for k, v in (tcfg.get("augment") or {}).items() if k != "hflip_p"}  # any other key stays hashed
    if p > 0:
        aug.update(hflip_p=p, mirror_version=MIRROR_VERSION)
    if aug:
        out["augment"] = aug
    return out


def config_sha256(tcfg: dict[str, Any], seed: int, model_name: str, revision: str | None = None) -> str:
    """Resume hash. Includes LOSS_VERSION so a resume.pt from a different loss definition is refused."""
    from .loss import LOSS_VERSION

    parts: dict[str, Any] = {
        "train": hashed_train_config(tcfg),
        "seed": seed,
        "model": model_name,
        "loss_version": LOSS_VERSION,
    }
    if revision:  # left out when unset, so hashes of runs without a pinned revision do not change
        parts["model_revision"] = revision
    blob = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def full_config_sha256(
    cfg: dict[str, Any], tcfg: dict[str, Any], seed: int, model_name: str, revision: str | None = None
) -> str:
    """Provenance hash over the train config (run-control keys left out) and the label-pipeline sections."""
    from ..pipeline import pipeline_config

    parts = {k: cfg.get(k) for k in FULL_CONFIG_SECTIONS}
    parts["qa"] = pipeline_config(cfg)["qa"]  # unique_ignore 'none' is left out, as in the labels hash
    if revision:
        parts["model_revision"] = revision
    blob = json.dumps(
        {"train": hashed_train_config(tcfg), "seed": seed, "model": model_name, **parts}, sort_keys=True, default=str
    )
    return hashlib.sha256(blob.encode()).hexdigest()


def _git(args: list[str], cwd: Path | None) -> str | None:
    """stdout of a git command run in cwd (default: the current directory), None on any failure."""
    try:
        out = subprocess.run(
            ["git", *args], capture_output=True, text=True, timeout=10, check=True, cwd=cwd or Path.cwd()
        )
        return out.stdout
    except (OSError, subprocess.SubprocessError):
        return None


def git_commit(cwd: Path | None = None) -> str | None:
    """HEAD commit of the repo at cwd (default: the current directory), or None outside git / without git."""
    out = _git(["rev-parse", "HEAD"], cwd)
    return (out.strip() or None) if out is not None else None


def git_dirty(cwd: Path | None = None) -> bool | None:
    """True when the working tree has uncommitted changes (the commit then does not describe the code), None if
    unknown."""
    out = _git(["status", "--porcelain"], cwd)
    return None if out is None else bool(out.strip())


def check_caps(tok: Any, qa: list[dict], q_cap: int, a_cap: int, label: str) -> dict[str, Any]:
    """Refuse (never silently truncate) when a question or answer is longer than its token cap."""
    from .data import check_truncation

    trunc = check_truncation(tok, qa, q_cap, a_cap)
    if trunc["q_over_cap"] or trunc["a_over_cap"]:
        raise ValueError(f"truncation would occur with the configured caps ({label}): {trunc}")
    log.info(
        "%s token lengths max: question %d answer %d (caps %d/%d), no truncation",
        label,
        trunc["q_max"],
        trunc["a_max"],
        q_cap,
        a_cap,
    )
    return trunc


def _loaders(tcfg, tokenizer, image_processor, qa, images_dir, seed=0, flip_counts=None):
    """Returns (dataset, batch size in items, make_loader) for the recipe. make_loader(index_batches, epoch) is the
    TRAINING loader: with train.augment.hflip_p > 0 each image is mirrored per flip_for(seed, epoch, image_id, p) (the
    same decision for all its pairs). flip_counts, when given, collects {epoch: {"items": n, "flipped": k}} for the
    items (images, or pairs for original_style) this process loaded (a mid-epoch resume counts only the remaining ones)."""
    import torch

    from .augment import flip_for
    from .data import ImageDataset, PairDataset, grouped_collate, original_collate

    p = hflip_p(tcfg)
    workers = int(tcfg.get("num_workers", 0))
    if tcfg["recipe"] == "original_style":
        ds = PairDataset(qa, images_dir, image_processor)
        collate, bs = original_collate(tokenizer, int(tcfg.get("q_len", 250))), int(tcfg["batch_size"])
    else:
        ds = ImageDataset(qa, images_dir, image_processor)
        collate = grouped_collate(tokenizer, int(tcfg["q_cap"]), int(tcfg["a_cap"]))
        bs = int(tcfg["images_per_batch"])

    def make_loader(index_batches, epoch=0):
        if p > 0:
            index_batches = [[(i, flip_for(seed, epoch, ds.image_id(i), p)) for i in b] for b in index_batches]
            if flip_counts is not None:
                c = flip_counts.setdefault(str(epoch), {"items": 0, "flipped": 0})
                c["items"] += sum(len(b) for b in index_batches)
                c["flipped"] += sum(f for b in index_batches for _, f in b)
        return torch.utils.data.DataLoader(ds, batch_sampler=index_batches, collate_fn=collate, num_workers=workers)

    return ds, bs, make_loader


def cap_val_images(vqa: list[dict], max_images: int | None, seed: int) -> list[dict]:
    """Deterministic sample of at most max_images val images (all their pairs); None or large enough: unchanged."""
    ids = sorted({str(r["image_id"]) for r in vqa})
    if not max_images or len(ids) <= int(max_images):
        return vqa
    keep = set(random.Random(seed * 1_000_003 + 29).sample(ids, int(max_images)))
    return [r for r in vqa if str(r["image_id"]) in keep]


def _save(model: Any, processor: Any, path: Path) -> None:
    model.save_pretrained(path)
    processor.save_pretrained(path)


def _make_validator(tcfg, processor, vqa, val_images_dir, device, seed):
    """validate(model) -> val loss (answer tokens) and exact match from greedy generation (evaluation.generate,
    evaluation.metrics). selection_metric is the macro EM over question types; val only, never test."""
    import torch

    from ..evaluation.generate import generate_answers
    from ..evaluation.metrics import score
    from . import loop
    from .data import ImageDataset, grouped_collate, make_batches
    from .loss import grouped_loss

    q_cap, a_cap = int(tcfg.get("q_cap", 32)), int(tcfg.get("a_cap", 32))
    vds = ImageDataset(vqa, val_images_dir, processor.image_processor)
    vcol = grouped_collate(processor.tokenizer, q_cap, a_cap)
    vbatches = make_batches(len(vds), int(tcfg.get("images_per_batch", 4)), seed, 0, shuffle=False)
    prec_name, amp = loop.resolve_precision(str(tcfg.get("precision", "auto")), device)
    items = [(val_images_dir / f"{r['image_id']}.jpg", r["question"]) for r in vqa]

    def validate(model: Any) -> dict[str, Any]:
        loader = torch.utils.data.DataLoader(vds, batch_sampler=vbatches, collate_fn=vcol)
        res = loop.evaluate(model, loader, lambda m, b: grouped_loss(m, b, True), device, amp)
        model.eval()
        with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
            preds = generate_answers(model, processor, items, device, q_cap=q_cap, max_new_tokens=a_cap)
        sc = score(vqa, preds, n_boot=0, seed=seed)
        return {
            "val_loss": res["loss"],
            "val_pairs": res["pairs"],
            "macro_em": sc["macro"]["em"],
            "micro_em": sc["micro"]["em"],
            "em_per_type": {k: v["em"] for k, v in sc["per_type"].items()},
            "selection_metric": sc["macro"]["em"],
            "precision": prec_name,  # autocast precision of the loss and of generation in this validation
        }

    return validate


def train(
    cfg: dict[str, Any],
    data_root: Path,
    *,
    data_dir: Path | list[Path],
    images_dir: Path | list[Path],
    out_dir: Path,
    val_data_dir: Path | None = None,
    val_images_dir: Path | None = None,
    recipe: str | None = None,
    overrides: dict[str, Any] | None = None,
    manifests: dict[str, Path | list[Path]] | None = None,
    exclude_lists: list[Path] | None = None,
) -> dict[str, Any]:
    """data_dir / images_dir: one prepare-data folder and its images, or matching lists of several. exclude_lists:
    near-duplicate lists whose train images are left out (val is not touched)."""
    import torch
    from transformers import BlipForQuestionAnswering, BlipProcessor

    from ..data.near_dup import check_addon_lists
    from ..data.qa import check_same_label_version
    from . import loop
    from .augment import MIRROR_VERSION, mirror_pair
    from .data import read_qa, read_train_sources
    from .loss import LOSS_VERSION, grouped_loss
    from .mix import cap_question_mix

    tcfg = resolve_train_config(cfg, recipe, overrides)
    seed = int(tcfg.get("seed") if tcfg.get("seed") is not None else cfg.get("seed", 42))
    model_name = (cfg.get("model") or {}).get("name")
    cache = str(data_root / "weights" / "hf")
    revision = (cfg.get("model") or {}).get("revision")  # commit SHA; None = latest (not reproducible)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    original = tcfg["recipe"] == "original_style"
    frozen = bool(tcfg.get("freeze_vision", not original))

    if (val_data_dir is None) != (val_images_dir is None):
        raise ValueError("give both --val-data and --val-images, or neither")
    processor = BlipProcessor.from_pretrained(model_name, cache_dir=cache, revision=revision)
    tok = processor.tokenizer
    if isinstance(data_dir, list) and len(data_dir) > 1:  # add-on folders: held-out duplicates must be out
        subsets = (manifests or {}).get("train") or []
        check_addon_lists(exclude_lists or [], subsets if isinstance(subsets, list) else [subsets], data_root)
    sources = read_train_sources(data_dir, images_dir, exclude_lists or [])
    qa, images_dir = sources.qa, sources.images_dir
    if not qa:
        raise ValueError(f"no QA pairs in {data_dir}")
    check_same_label_version({"train": qa})
    p_flip = hflip_p(tcfg)  # validates the range before any model is loaded
    q_cap_tr = int(tcfg.get("q_len", 250)) if original else int(tcfg["q_cap"])
    a_cap_tr = tok.model_max_length if original else int(tcfg["a_cap"])
    trunc = check_caps(tok, qa, q_cap_tr, a_cap_tr, "train")
    if p_flip > 0:  # mirrored texts must fit as well ("left"/"right" are single tokens, but check, do not assume)
        trunc["train_mirrored"] = check_caps(tok, [mirror_pair(r) for r in qa], q_cap_tr, a_cap_tr, "train mirrored")
    vqa = full_val = None
    disjoint: list[str] = []
    if val_data_dir is not None and val_images_dir is not None:
        vqa = read_qa(val_data_dir)  # validation uses the grouped collate with these caps, whatever the recipe
        full_val = vqa
        check_same_label_version({"train": qa, "val": full_val})  # before any model is loaded
        vqa = cap_val_images(vqa, tcfg.get("val_max_images"), seed)
        trunc["val"] = check_caps(tok, vqa, int(tcfg.get("q_cap", 32)), int(tcfg.get("a_cap", 32)), "val")

    if vqa is not None or manifests:
        from ..evaluation.run import check_disjoint

        rows = {"train": qa, **({"val": full_val} if full_val is not None else {})}
        disjoint = check_disjoint(rows, manifests or {})  # raises on overlap, wrong or missing split labels
    mix = None
    if tcfg.get("qa_mix"):  # train only: val and test are never touched
        qa, mix = cap_question_mix(qa, float(tcfg["qa_mix"].get("min_spatial_frac", 0.5)), seed)
        log.info("question mix: %s -> %s", mix["before"], mix["after"])

    model = BlipForQuestionAnswering.from_pretrained(model_name, cache_dir=cache, revision=revision)
    if frozen:
        for p in model.vision_model.parameters():
            p.requires_grad_(False)
    flip_counts: dict[str, Any] = {}
    ds, bs, make_loader = _loaders(tcfg, tok, processor.image_processor, qa, images_dir, seed, flip_counts)
    if original:

        def loss_fn(m, b):
            return m(
                input_ids=b["input_ids"],
                pixel_values=b["pixel_values"],
                attention_mask=b["attention_mask"],
                labels=b["labels"],
            ).loss.mean()
    else:

        def loss_fn(m, b):
            return grouped_loss(m, b, frozen)

    data_sha = sources.data_sha256
    cfg_sha = config_sha256(tcfg, seed, model_name, revision)
    extra = {
        "recipe": tcfg["recipe"],
        "model": model_name,
        "truncation_check": trunc,
        "n_images": len({r["image_id"] for r in qa}),
        "n_qa_pairs": len(qa),
        "qa_mix": mix,
        # filled while training (same dict object); flips apply to the training loader only
        "augment": {"hflip_p": p_flip, "mirror_version": MIRROR_VERSION, "flips_per_epoch": flip_counts},
        "val_max_images": tcfg.get("val_max_images"),
        "val_n_images": len({r["image_id"] for r in vqa}) if vqa is not None else None,
        "val_n_pairs": len(vqa) if vqa is not None else None,
        "val_protocol": VAL_PROTOCOL if vqa is not None else None,
        "disjointness_checked": disjoint,
        "gradient_checkpointing": bool(tcfg.get("gradient_checkpointing")),
        "train_config": tcfg,
        "loss_version": LOSS_VERSION,
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
        "full_config_sha256": full_config_sha256(cfg, tcfg, seed, model_name, revision),
        "model_revision": revision,
    }
    if sources.info:  # several data folders or an exclusion list
        extra["train_sources"] = sources.info
    validate = save_best = None
    if vqa is not None and val_images_dir is not None:
        validate = _make_validator(tcfg, processor, vqa, val_images_dir, device, seed)

        def save_best() -> None:
            _save(model, processor, out_dir / "checkpoint_best")

    metrics = loop.fit(
        model,
        tcfg=tcfg,
        seed=seed,
        n_items=len(ds),
        batch_size=bs,
        make_loader=make_loader,
        loss_fn=loss_fn,
        out_dir=out_dir,
        device=device,
        config_sha256=cfg_sha,
        data_sha256=data_sha,
        frozen_vision=frozen,
        extra_metrics=extra,
        validate=validate,
        save_best=save_best,
        save_last=lambda: _save(model, processor, out_dir / "checkpoint_last"),
    )
    if metrics["status"] != "ok":
        return metrics

    ck = out_dir / "checkpoint_last"
    metrics["checkpoint_bytes"] = sum(f.stat().st_size for f in ck.rglob("*") if f.is_file())
    resume = out_dir / "resume.pt"
    metrics["resume_state_bytes"] = resume.stat().st_size if resume.exists() else 0
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    return metrics
