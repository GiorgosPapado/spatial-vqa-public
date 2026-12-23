"""Linear probe (P6 step 1): is left/right order decodable from FROZEN BLIP vision tokens pooled in GIVEN boxes?

Items are object pairs (A, B) from the stored meta/<id>.json of train images (fit) and val images (score). Only
rule-decidable pairs: a left/right relation in the stored (rule) relations, so horizontally separated and at similar
depth, and two class names each unique in the image. Label: is A left of B. Which object is A is drawn at random
(seeded), half each way. Feature sets, one linear classifier each:

  box_pooled                  mean patch token inside box A, concatenated with that inside box B   (main)
  box_pooled_other_image      the same boxes and labels, tokens of another image of the split      (position only)
  class_names                 one-hot of the two class names only: what the label prior gives      (control)
  box_pooled_shuffled_labels  box_pooled fitted on shuffled train labels, several seeds            (control)
  image_mean_and_names        mean of all patch tokens + class names, no box information           (control)

The tokens carry position embeddings, so box positions alone can solve the task. The verdict is therefore on the
PAIRED difference box_pooled minus box_pooled_other_image, not on the distance from chance.

Train and val only: images of a test manifest are refused. The vision model and image processor are injected;
nothing loads at import time."""

from __future__ import annotations

import csv
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, NamedTuple, Sequence

import torch

from ..data.qa import scene_names
from ..data.qa_answer import scene_from_meta
from ..data.relations import Scene
from ..training.data import _load_pixels, read_qa
from .flip_diag import check_val_only
from .metrics import bootstrap_ci
from .provenance import digest_files, provenance, provenance_lines
from .run import manifest_keys

FEATURE_SETS = (
    "box_pooled",
    "box_pooled_other_image",
    "class_names",
    "box_pooled_shuffled_labels",
    "image_mean_and_names",
)
MAIN, POSITION_ONLY = FEATURE_SETS[:2]
ADDS_NOTHING = "image content adds no measurable order information beyond box position"
ADDS = "content adds over position"
CAVEATS = (
    "Position embeddings alone can produce a positive result: box_pooled can be well above 50% with no image content "
    "at all (see box_pooled_other_image). Accuracy above chance is not the criterion.",
    "The boxes are given to the probe and NOT to the VQA model (it gets the two names only). Even a positive "
    "difference does not show that the model can find the named objects, or that it can use the information.",
    "Only rule-decidable pairs: horizontally separated, at similar depth, both uniquely named. Nothing is shown "
    "about other pairs.",
    "Labels are the rule labels (box geometry from the detector), not human ground truth.",
)


@dataclass(frozen=True)
class ProbeConfig:
    seed: int = 42
    n_train_pairs: int = 4000
    n_val_pairs: int = 1000
    n_boot: int = 1000
    tune_frac: float = 0.2  # share of train IMAGES used to choose the regularisation
    lambdas: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
    batch_size: int = 16
    max_iter: int = 200
    n_shuffles: int = 5  # seeds of the shuffled-label control

    def __post_init__(self) -> None:  # fails before any model load or feature extraction
        if bad := [k for k in ("n_boot", "n_shuffles", "batch_size") if getattr(self, k) < 1]:
            raise ValueError(f"{', '.join(bad)} must be at least 1 (--bootstrap is n_boot)")


class Pair(NamedTuple):
    image_id: str
    a: str
    b: str
    a_box: tuple[float, ...]
    b_box: tuple[float, ...]
    width: int
    height: int
    a_left: bool


class Split(NamedTuple):
    data_dir: Path
    images_dir: Path


def scene_pairs(scene: Scene, image_id: str) -> list[Pair]:
    """Every (left, right) pair of the stored relations whose two class names are each unique in the image."""
    _, unique = scene_names(scene)
    box = {o.uid: tuple(o.box) for o in scene.used}
    found = sorted({(r.subj, r.obj) for r in scene.relations if r.rel == "left"})
    return [
        Pair(image_id, unique[s], unique[o], box[s], box[o], scene.width, scene.height, True)
        for s, o in found
        if s in unique and o in unique and unique[s] != unique[o]
    ]


def sample_pairs(candidates: list[Pair], cap: int, seed: int) -> list[Pair]:
    """At most `cap` pairs in seeded random order; A and B are swapped in half of them, so the labels are balanced."""
    rng = random.Random(seed)
    picked = rng.sample(candidates, min(cap, len(candidates)))
    swapped = set(rng.sample(range(len(picked)), len(picked) // 2))
    return [
        p._replace(a=p.b, b=p.a, a_box=p.b_box, b_box=p.a_box, a_left=False) if i in swapped else p
        for i, p in enumerate(picked)
    ]


def _image_ids(data_dir: Path) -> list[str]:
    with open(Path(data_dir) / "meta_index.csv", encoding="utf-8", newline="") as fh:
        return sorted(row["image_id"] for row in csv.DictReader(fh))


def checked_ids(data_dir: Path, split: str, test_manifests: Sequence[Path]) -> list[str]:
    """Image ids of a train or val folder. Test images are refused from the ids alone, BEFORE any label is read;
    then every qa row must carry the expected split."""
    if not test_manifests:
        raise ValueError("probe-lr requires a test manifest (the disjointness check always runs)")
    ids = _image_ids(data_dir)
    if hit := sorted(set(ids) & manifest_keys([Path(m) for m in test_manifests])):
        raise PermissionError(f"probe-lr refuses {len(hit)} images listed in a test manifest, e.g. {hit[:3]}")
    rows = read_qa(Path(data_dir))
    if split == "val":
        for manifest in test_manifests:
            check_val_only(rows, split, Path(manifest), who="probe-lr")
    elif labels := {str(r.get("split")) for r in rows} - {split}:
        raise PermissionError(f"probe-lr refuses qa rows whose split is not '{split}' (found {sorted(labels)})")
    return ids


def load_pairs(data_dir: Path, ids: list[str], cap: int, seed: int) -> list[Pair]:
    candidates: list[Pair] = []
    for image_id in ids:
        meta = json.loads((Path(data_dir) / "meta" / f"{image_id}.json").read_text(encoding="utf-8"))
        candidates += scene_pairs(scene_from_meta(meta), image_id)
    if not candidates:
        raise ValueError(f"no left/right pair of uniquely named objects in {data_dir}")
    return sample_pairs(candidates, cap, seed)


def box_weights(box: Sequence[float], width: int, height: int, grid: int) -> torch.Tensor:
    """Weight of every patch (row-major, sum 1): the area of the box inside the patch. The processor resizes the
    whole image to a square (no crop, no padding), so each axis maps linearly onto the grid."""

    def axis(lo: float, hi: float, size: int) -> torch.Tensor:
        a = min(max(lo / size * grid, 0.0), float(grid))
        b = min(max(hi / size * grid, 0.0), float(grid))
        cells = torch.arange(grid, dtype=torch.float32)
        cover = (torch.clamp(cells + 1, max=b) - torch.clamp(cells, min=a)).clamp(min=0)
        if cover.sum() <= 0:  # empty box: the patch at its position
            cover[min(int(a), grid - 1)] = 1.0
        return cover

    w = torch.outer(axis(box[1], box[3], height), axis(box[0], box[2], width))
    return (w / w.sum()).flatten()


def check_processor(image_processor: Any) -> None:
    """box_weights assumes a plain resize: refuse a processor that crops, or pads beyond the resized image.
    The BLIP processor has do_pad set with no pad_size: it pads to the largest resized image, which is a no-op."""
    pad_size = getattr(image_processor, "pad_size", None) if getattr(image_processor, "do_pad", False) else None
    crop = getattr(image_processor, "do_center_crop", False)
    if crop or (pad_size and dict(pad_size) != dict(image_processor.size)):
        what = "do_center_crop" if crop else f"pad_size {dict(pad_size)}"
        raise ValueError(f"the image processor has {what}: boxes cannot be mapped onto the patch grid")


def _image_pixels(image_processor: Any, images_dir: Path, image_id: str, pair: Pair) -> torch.Tensor:
    from PIL import Image

    with Image.open(Path(images_dir) / f"{image_id}.jpg") as im:
        size = im.size
    if size != (pair.width, pair.height):
        raise ValueError(f"image {image_id} is {size}, its meta says {(pair.width, pair.height)}: wrong images folder?")
    return _load_pixels(image_processor, Path(images_dir), image_id)


def donor_images(pairs: list[Pair], seed: int) -> dict[str, str]:
    """image -> another image of the same pairs, never itself: one seeded cycle through all of them."""
    ids = sorted({p.image_id for p in pairs})
    if len(ids) < 2:
        raise ValueError("need pairs from at least 2 images for the other-image control")
    random.Random(seed).shuffle(ids)
    return dict(zip(ids, ids[1:] + ids[:1], strict=True))


def _box_pool(pair: Pair, image_tokens: torch.Tensor, grid: int) -> torch.Tensor:
    """Tokens pooled inside box A, then box B. The patches follow the PAIR's image size, whosever tokens these are."""
    weights = torch.stack([box_weights(b, pair.width, pair.height, grid) for b in (pair.a_box, pair.b_box)])
    return (weights @ image_tokens).flatten().clone()


class Features(NamedTuple):
    box: torch.Tensor  # [n, 2H]
    other: torch.Tensor  # [n, 2H], same boxes, donor image's tokens
    mean: torch.Tensor  # [n, H]


def extract_features(
    pairs: list[Pair],
    images_dir: Path,
    vision_model: Any,
    image_processor: Any,
    device: torch.device,
    donors: dict[str, str],
    batch_size: int = 16,
) -> Features:
    """Features on the CPU. One vision pass per image (donors are among the same images); CLS is left out."""
    check_processor(image_processor)
    by_image: dict[str, list[int]] = {}
    borrowers: dict[str, list[int]] = {}
    for i, p in enumerate(pairs):
        by_image.setdefault(p.image_id, []).append(i)
        borrowers.setdefault(donors[p.image_id], []).append(i)
    ids = sorted(by_image)
    boxed: list[torch.Tensor] = [torch.empty(0)] * len(pairs)
    other: list[torch.Tensor] = [torch.empty(0)] * len(pairs)
    mean: list[torch.Tensor] = [torch.empty(0)] * len(pairs)
    for start in range(0, len(ids), batch_size):
        chunk = ids[start : start + batch_size]
        pixels = [_image_pixels(image_processor, images_dir, x, pairs[by_image[x][0]]) for x in chunk]
        with torch.inference_mode():
            out = vision_model(pixel_values=torch.stack(pixels).to(device))
        tokens = out.last_hidden_state[:, 1:].float().cpu()
        grid = math.isqrt(tokens.shape[1])
        if grid * grid != tokens.shape[1]:
            raise ValueError(f"{tokens.shape[1]} patch tokens do not form a square grid")
        for image_tokens, image_id in zip(tokens, chunk, strict=True):
            for i in by_image[image_id]:
                boxed[i] = _box_pool(pairs[i], image_tokens, grid)
                mean[i] = image_tokens.mean(0).clone()
            for i in borrowers.get(image_id, []):
                other[i] = _box_pool(pairs[i], image_tokens, grid)
    return Features(torch.stack(boxed), torch.stack(other), torch.stack(mean))


def name_one_hot(pairs: list[Pair], vocab: dict[str, int]) -> torch.Tensor:
    """[n, 2V]: class of A, then class of B. A class not seen in train stays all zero."""
    out = torch.zeros(len(pairs), 2 * len(vocab))
    for i, p in enumerate(pairs):
        for offset, name in ((0, p.a), (len(vocab), p.b)):
            if name in vocab:
                out[i, offset + vocab[name]] = 1.0
    return out


def fit_logistic(x: torch.Tensor, y: torch.Tensor, lam: float, max_iter: int) -> tuple[torch.Tensor, torch.Tensor]:
    """L2-regularised logistic regression (bias not penalised), full-batch LBFGS from zero: deterministic."""
    w = torch.zeros(x.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x @ w + b, y) + lam * w.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach(), b.detach()


def tune_mask(pairs: list[Pair], frac: float, seed: int) -> torch.Tensor:
    """True for the train pairs whose image is in the regularisation split (split by image, seeded)."""
    ids = sorted({p.image_id for p in pairs})
    if len(ids) < 2:
        raise ValueError("need train pairs from at least 2 images to choose the regularisation")
    held = set(random.Random(seed).sample(ids, min(max(1, round(frac * len(ids))), len(ids) - 1)))
    return torch.tensor([p.image_id in held for p in pairs])


def _standardise(train: torch.Tensor, val: torch.Tensor, n_dense: int) -> tuple[torch.Tensor, torch.Tensor]:
    """z-score the first n_dense columns with train statistics; one-hot columns are left as they are."""
    if n_dense == 0:
        return train, val
    mu, sd = train[:, :n_dense].mean(0), train[:, :n_dense].std(0, correction=0)
    sd = torch.where(sd > 1e-6, sd, torch.ones_like(sd))
    train, val = train.clone(), val.clone()
    for x in (train, val):
        x[:, :n_dense] = (x[:, :n_dense] - mu) / sd / math.sqrt(n_dense)  # comparable to one-hot scale
    return train, val


def fit_and_predict(
    x_train: torch.Tensor, y_train: torch.Tensor, held: torch.Tensor, x_val: torch.Tensor, n_dense: int,
    cfg: ProbeConfig,
) -> tuple[torch.Tensor, float]:  # fmt: skip
    """Choose lambda on the held-out part of TRAIN (ties: stronger), refit on all train, predict val."""
    x_train, x_val = _standardise(x_train, x_val, n_dense)
    y = y_train.float()

    def held_accuracy(lam: float) -> float:
        w, b = fit_logistic(x_train[~held], y[~held], lam, cfg.max_iter)
        return float(((x_train[held] @ w + b > 0) == y_train[held]).float().mean())

    best = max(sorted(cfg.lambdas, reverse=True), key=held_accuracy)
    w, b = fit_logistic(x_train, y, best, cfg.max_iter)
    return x_val @ w + b > 0, best


def image_ci(pairs: list[Pair], values: list[int], n_boot: int, seed: int) -> tuple[float, list[float]]:
    """Mean of one integer per pair and its image-bootstrap 95% CI. The resamples depend only on (images, seed), so
    a difference of two predictions passed as -1/0/1 gives the PAIRED CI."""
    counts: dict[str, dict[str, list[int]]] = {}
    for p, value in zip(pairs, values, strict=True):
        cell = counts.setdefault(p.image_id, {}).setdefault("type:left_right", [0, 0])
        cell[0] += value
        cell[1] += 1
    return sum(values) / len(values), bootstrap_ci(counts, n_boot, seed)["micro"]


def _correct(pairs: list[Pair], predicted: torch.Tensor) -> list[int]:
    return [int(pred == p.a_left) for p, pred in zip(pairs, predicted.tolist(), strict=True)]


def verdict(difference_ci95: list[float]) -> str:
    """On main minus position-only: only a CI wholly above 0 counts."""
    return ADDS if difference_ci95[0] > 0 else ADDS_NOTHING


def _shuffled_entry(
    val: list[Pair], y: torch.Tensor, x_train: torch.Tensor, x_val: torch.Tensor, held: torch.Tensor, cfg: ProbeConfig
) -> dict[str, Any]:
    """The shuffled-label control over cfg.n_shuffles seeds: mean accuracy, range and every run."""
    runs = []
    for seed in range(cfg.seed, cfg.seed + cfg.n_shuffles):
        shuffled = y[torch.randperm(len(y), generator=torch.Generator().manual_seed(seed))]
        predicted, lam = fit_and_predict(x_train, shuffled, held, x_val, x_train.shape[1], cfg)
        accuracy, ci95 = image_ci(val, _correct(val, predicted), cfg.n_boot, cfg.seed)
        runs.append({"seed": seed, "accuracy": accuracy, "ci95": ci95, "lambda": lam})
    accuracies = [r["accuracy"] for r in runs]
    return {
        "accuracy": sum(accuracies) / len(runs),
        "range": [min(accuracies), max(accuracies)],
        "runs": runs,
        "n_features": x_train.shape[1],
    }


def evaluate_features(
    train: list[Pair], val: list[Pair], train_feats: Features, val_feats: Features, cfg: ProbeConfig
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """(accuracy of every feature set on val, paired difference main minus position-only)."""
    vocab = {name: i for i, name in enumerate(sorted({n for p in train for n in (p.a, p.b)}))}
    names = (name_one_hot(train, vocab), name_one_hot(val, vocab))
    y = torch.tensor([p.a_left for p in train])
    held = tune_mask(train, cfg.tune_frac, cfg.seed)
    sets = {
        MAIN: (train_feats.box, val_feats.box, train_feats.box.shape[1]),
        POSITION_ONLY: (train_feats.other, val_feats.other, train_feats.other.shape[1]),
        "class_names": (names[0], names[1], 0),
        "image_mean_and_names": (
            torch.cat([train_feats.mean, names[0]], 1),
            torch.cat([val_feats.mean, names[1]], 1),
            train_feats.mean.shape[1],
        ),
    }
    out, correct = {}, {}
    for key in FEATURE_SETS:
        if key == "box_pooled_shuffled_labels":
            out[key] = _shuffled_entry(val, y, train_feats.box, val_feats.box, held, cfg)
            continue
        x_train, x_val, n_dense = sets[key]
        predicted, lam = fit_and_predict(x_train, y, held, x_val, n_dense, cfg)
        correct[key] = _correct(val, predicted)
        accuracy, ci95 = image_ci(val, correct[key], cfg.n_boot, cfg.seed)
        out[key] = {"accuracy": accuracy, "ci95": ci95, "lambda": lam, "n_features": x_train.shape[1]}
    gain = [m - o for m, o in zip(correct[MAIN], correct[POSITION_ONLY], strict=True)]
    mean_gain, gain_ci = image_ci(val, gain, cfg.n_boot, cfg.seed)
    return out, {"of": f"{MAIN} minus {POSITION_ONLY}", "difference": mean_gain, "ci95": gain_ci}


def _counts(pairs: list[Pair]) -> dict[str, int]:
    return {
        "pairs": len(pairs),
        "images": len({p.image_id for p in pairs}),
        "a_left_true": sum(p.a_left for p in pairs),
    }


def render_report(report: dict[str, Any]) -> str:
    n = report["n"]
    lines = [
        "# Left/right order decodable from frozen BLIP vision tokens pooled in given boxes",
        "",
        "Only rule-decidable pairs (horizontally separated, similar depth, uniquely named).",
        f"Model `{report['model']}` revision `{report['revision']}`, seed {report['seed']}.",
        f"Fit: {n['train']['pairs']} pairs from {n['train']['images']} train images. "
        f"Score: {n['val']['pairs']} pairs from {n['val']['images']} val images. Test split not used.",
        "",
        "| Features | Val accuracy | 95% CI (image bootstrap) | lambda |",
        "|---|---|---|---|",
    ]
    for key, r in report["results"].items():
        if runs := r.get("runs"):
            lo, hi = r["range"]
            lines.append(f"| {key} | {r['accuracy']:.3f} (mean) | range {lo:.3f} to {hi:.3f}, {len(runs)} seeds | - |")
        else:
            ci = f"{r['ci95'][0]:.3f} to {r['ci95'][1]:.3f}"
            lines.append(f"| {key} | {r['accuracy']:.3f} | {ci} | {r['lambda']:g} |")
    d = report["difference"]
    lines += [
        "",
        f"{MAIN} minus {POSITION_ONLY}: {d['difference']:+.3f}, paired image-bootstrap 95% CI "
        f"{d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f}.",
        "",
        f"Verdict: **{report['verdict']}** (only a CI wholly above 0 counts).",
        "",
    ]
    lines += [f"- {c}" for c in CAVEATS]
    return "\n".join(lines + provenance_lines(report["provenance"])) + "\n"


def _provenance(
    splits: dict[str, Split], pairs: dict[str, list[Pair]], manifests: Sequence[Path], data_root: Path | None,
    params: dict[str, Any],
) -> dict[str, Any]:  # fmt: skip
    files, digests = [Path(m) for m in manifests], {}
    for name, split in splits.items():
        files += [Path(split.data_dir) / f for f in ("meta_index.csv", "qa.jsonl")]
        ids = {p.image_id for p in pairs[name]}
        digests[f"{name} meta of used images"] = digest_files(Path(split.data_dir) / "meta" / f"{i}.json" for i in ids)
        digests[f"{name} used images"] = digest_files(Path(split.images_dir) / f"{i}.jpg" for i in ids)
    return provenance(files, params, data_root, digests)


def run_probe(
    *,
    train: Split,
    val: Split,
    test_manifests: Sequence[Path],
    vision_model: Any,
    image_processor: Any,
    model_id: str,
    revision: str | None,
    out_json: Path,
    report_md: Path,
    device: torch.device,
    cfg: ProbeConfig | None = None,
    data_root: Path | None = None,
) -> dict[str, Any]:
    """Writes `out_json` and `report_md` (never over an existing file) and returns the report."""
    cfg = cfg or ProbeConfig()
    if existing := [str(p) for p in (out_json, report_md) if Path(p).exists()]:
        raise FileExistsError(f"{existing} exists: a probe result is never overwritten")
    splits = {"train": train, "val": val}
    ids = {k: checked_ids(s.data_dir, k, test_manifests) for k, s in splits.items()}
    if shared := set(ids["train"]) & set(ids["val"]):
        raise ValueError(f"train and val folders share {len(shared)} images, e.g. {sorted(shared)[:3]}")
    caps = {"train": cfg.n_train_pairs, "val": cfg.n_val_pairs}
    pairs = {k: load_pairs(s.data_dir, ids[k], caps[k], cfg.seed) for k, s in splits.items()}
    vision_model = vision_model.to(device).eval()
    donors = {k: donor_images(v, cfg.seed) for k, v in pairs.items()}
    feats = {
        k: extract_features(pairs[k], s.images_dir, vision_model, image_processor, device, donors[k], cfg.batch_size)
        for k, s in splits.items()
    }
    results, difference = evaluate_features(pairs["train"], pairs["val"], feats["train"], feats["val"], cfg)
    params = {**asdict(cfg), "model": model_id, "revision": revision, "device": str(device)}
    report = {
        "model": model_id,
        "revision": revision,
        "seed": cfg.seed,
        "n": {k: _counts(v) for k, v in pairs.items()},
        "results": results,
        "difference": difference,
        "verdict": verdict(difference["ci95"]),
        "caveats": list(CAVEATS),
        "provenance": _provenance(splits, pairs, test_manifests, data_root, params),
    }
    for path, text in ((out_json, json.dumps(report, indent=1) + "\n"), (report_md, render_report(report))):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(text, encoding="utf-8", newline="\n")
    return report
