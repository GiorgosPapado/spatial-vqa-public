# Training handover: spatial VQA (BLIP) on another PC

Originally written 2026-12-12 for a PC move; **rewritten at the top on 2026-12-18**. The sections from "Status at handover (2026-12-12)" down are history and partly stale (they still say no model exists); this top section is current.

## Current state (2026-12-18)

**A model is trained and the test set has been scored once.** Chosen model: `C:\data\spatial\runs\full\checkpoint_best` (BLIP, frozen vision, 5 epochs, best epoch 4). Val macro exact match 0.509; **test macro 0.545 (95% CI 0.520-0.573)**, scored once, never used for a choice. All numbers are agreement with the rule-generated labels, not real-world accuracy. Full tables: `docs/evaluation/results-2026-12-18.md`. Weights are outside git and **not backed up yet**: copy `checkpoint_best` and `metrics.json` to private storage.

**Known limitation: left/right is at chance** (test yes_no left 0.47, right 0.50; `where` left/right 0.00), while above/below/front/behind yes_no are 0.89-0.99. Not a label problem (0/8,302 left/right relations disagree with the box centres; 10-image hand check recorded in `docs/DATA_CARD.md`). Three fixes were tried on val, 1 epoch each, none moved it: flip augmentation (frozen), unfrozen vision, both. The mirror diagnostic shows answers change on a mirrored image in only 10-20% of left/right cases (should be about 100%). Decision (user, 2026-12-18): do not fix it in the model; answer left/right questions with the rule pipeline instead (the router below).

Flip augmentation (`docs/plans/flip-augmentation.md`) and the left/right rule router (`docs/plans/leftright-router.md`) are on `main`.

**`runs\unfrozen_full` finished (2026-12-18):** vision encoder unfrozen, 5 epochs, `images_per_batch=1`, `grad_accum=4`, no flip. Best val macro 0.471 (epoch 4), against `full` 0.509, so `full` stays the chosen model. `evaluate`/`flip-diag` were not run on it (training-log numbers only); recorded in `docs/evaluation/results-2026-12-18.md`. Do **not** rescore test; `evaluate` refuses a second test scoring without `--force`.

Run folders under `C:\data\spatial\runs`: `smoke`/`pilot` (1 epoch, frozen), `full` (chosen), `unfrozen_pilot`, `flip_gate`, `flip_unfrozen` (1-epoch experiments), `unfrozen_full` (finished, not chosen). Labels: `work\qa_train` (44,485 pairs over 6,212 of 18,570 images), `qa_val` (6,853 pairs, 890 images), `qa_test` (2,366 pairs, 339 images). Label yield is low by design (incomplete scenes, few objects).

## Status at handover (2026-12-12, later the same day)

Branch `pre-training-fixes` (pushed to origin; commit `0dab151` has all 14 fixes from `docs/PRE_TRAINING_FIXES.md`, built per `docs/plans/pre-training-fixes.md`). CPU tests: 153 passed, ruff clean. **Not run, still open:** any GPU or real-model run, `mypy` (no config), the real-BLIP parity test (`pytest -m slow tests/test_training_loss.py`), the fp16 scheduler-skip path (needs CUDA).

**Done on the training PC (RTX 3060 12 GB), data root `C:\data\spatial`, venv `.venv` (Python 3.12):**
- Pinned stack installed and checked: torch 2.14.1+cu126, transformers 5.22.2, `torch.cuda.is_available()` true. The pins resolve and install here (torchvision 0.29.1). `constraints/ml-cu126.txt` is still the dry-run version, replace it with `pip freeze` output.
- COCO annotations downloaded and extracted (`annotations_trainval2014.zip` sha256 031296BB...3BF009).
- `select-subset`: 18,570 train of 35,610 eligible (same count as the old PC) and 2,000 val of 17,289 eligible.
- `select-test`: 1,000 test images from a pool of 15,289, seed 42, written to `C:\data\spatial\splits\test_val2014.json`. **Not yet committed** (the repo has no `splits/` folder; commit a copy, and use the same file in `spatial-captioning`).
- Image fetch **done**: train 18,570/18,570 (2.8 GB), val 2,000/2,000 (305 MB), test 1,000/1,000 (157 MB); no failures, empty stderr. Each folder has `images_sha256.json`. Test manifest sha256 starts `b30cd24477a432f5`.

**Fixes made while fetching (committed in `e9685de`, in `scripts/fetch_images.py`):** `https://images.cocodataset.org` serves a certificate for another host, so every https request failed certificate verification (the script retried and wrote nothing). The script now uses the path-style S3 URL `https://s3.amazonaws.com/images.cocodataset.org/...`, which has a valid certificate (certificate checks stay on). It also downloads with 16 threads (about 18 images/s; sequential was about 1.2/s). Port both to `spatial-captioning`.

**2026-12-13 update (training PC):** real-BLIP parity test now passes (3/3 for both `bos` and `cls`); the old test compared teacher-forced argmax on the *gold* answer with free generation, which diverges whenever the model is wrong, so it now feeds generate's own tokens back. Probe `prepare-data --limit 50` (train) took 142 s (detect 28 s, depth 113 s, peak GPU 2.5 GiB), so about 2.8 s/image: roughly 14 h for train, 1.6 h for val, 0.8 h for test. Of 50 images only 3 were complete scenes and 17 had samples (113 records: 53% yes_no, 32% where, few count/what). Hand check so far 2 of 10 images: clock/truck correct; a rider on a scooter is labelled "behind the motorcycle" (overlapping rider/vehicle pairs are a known weak spot). The remaining 8 images, and the `DATA_CARD.md` entry, are still to do. `mypy` and the fp16 CUDA scheduler path are still not run. `constraints/ml-cu126.txt` is still the dry-run version.

**2026-12-18 update: training finished, test scored once.** Chosen model `runs\full\checkpoint_best` (frozen, 5 epochs, best epoch 4). Test macro EM 0.545 (CI 0.520-0.573), val 0.509; left/right is at chance and three attempts to fix it failed (flip augmentation, unfrozen encoder, both). Full numbers and the decision are in `docs/evaluation/results-2026-12-18.md`. Flip augmentation is implemented (`train.augment.hflip_p`, default 0; `flip-diag` command) and stays off. Steps 2-6 below are done; step 7 (port to `spatial-captioning`) and the housekeeping (commit, back up the checkpoint, `pip freeze` into the constraints file) are not.

**Next steps, in order (not done unless marked above):**
1. Images are fetched (see above); nothing to do. `scripts\fetch_images.py --root C:\data\spatial` re-run only fetches what is missing.
2. Phase 2 gate: `prepare-data --limit 50` on train with `--subset` and `--split`, then `qa-stats`, then hand-check 10 images and record the result in `docs/DATA_CARD.md`. Judge the 1.5 m `depth_diff`, `min_score` 0.6 and the container rule (applied to all class pairs) before the full run; change them in `configs/default.yaml` and bump `RULES_VERSION` if you do.
3. Full `prepare-data` for train, val and test into separate `work\qa_*` folders (commands below). Duration for about 20k images is unmeasured.
4. `qa-stats` on `qa_train`; check the question mix (spatial questions must be at least half of training pairs; the cap is `train.qa_mix.min_spatial_frac`).
5. 1-epoch pilot (command below), then decide epochs from per-epoch val. `--val-max-images` style cap: `train.val_max_images` (default none) if validation is slow.
6. Score the test set once with `evaluate --split test --allow-test --test-manifest ...` at the very end.
7. Port the changes to `spatial-captioning`: `relations.py`, `subset.py`, `assemble.py`, `depth.py`, `scripts/fetch_images.py`, the same test manifest (port notes are in the Phase 3 and 6 reports; `git diff 0dab151^ 0dab151 -- <file>` is the patch).

**Decisions made by default (planner recommendations, not confirmed by the owner):** container rule for all class pairs; `n_test` 1000, seed 42; `original_style` stays a faithful copy (decoder starts from [CLS], while validation uses bos `generate`; recorded in metrics as `val_protocol`); LR warmup + cosine per step for `optimized`; model selection by val macro exact match; mid-epoch resume is exact only at epoch boundaries; `what_relation` gated on complete scenes, `where`/`yes_no` carry a `complete` flag.

## Decide before the full run

1. **Label rules (applied, still to be validated).** Rule version 2 is in `configs/default.yaml`: `depth_diff` 1.5, `min_score` 0.6, container rule 0.8. The 50-image run and the 10-image hand check (step 2 above) have **not** been done.
2. **Test set (tooling done, manifest drawn).** Scored once at the end; never used for selection.
3. **Recipe.** Recommended: `optimized` with the vision encoder frozen; unfreeze only if evaluation shows it helps.

## Setup (Windows, Python 3.12, NVIDIA GPU)

```powershell
git clone https://github.com/GiorgosPapado/spatial-vqa-public.git; cd spatial-vqa-public
py -3.12 -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -c constraints/ml-cu126.txt -e ".[dev,ml]" --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple
python -m pytest -q -m "not slow and not gpu"
$env:SPATIAL_DATA_ROOT = "C:\data\spatial"   # outside git
python -m spvqa info
```

The `ml` extra pins exact versions (`pyproject.toml`); `constraints/ml-cu126.txt` repeats them and pins the rest. The pins come from the old PC's venv, with one correction: `torchvision==0.29.0` does not resolve against `torch==2.14.1` (pip `ResolutionImpossible` in a dry run on 2026-12-12), `0.29.1` does. The set was resolved with `pip install --dry-run` on CPython 3.13 only, **not installed and not run on Python 3.12 or on this PC**. After the first real install, replace the constraints file with `pip freeze` output.

Hugging Face downloads are pinned to commit SHAs: `model.revision` (BLIP) and `depth.revision` (ZoeDepth) in `configs/default.yaml` (heads on 2026-12-12; `null` means latest). The depth revision is part of the `prepare-data` config hash.

## Data (all public, re-downloaded)

1. Download `http://images.cocodataset.org/annotations/annotations_trainval2014.zip` and put `instances_train2014.json` and `instances_val2014.json` in `$SPATIAL_DATA_ROOT\annotations\`.
2. `python -m spvqa select-subset` writes `work\subset_train.json` (old PC: 18,570 of 20,000 requested) and `subset_val.json`. `python -m spvqa select-test --train-subset ... --out $env:SPATIAL_DATA_ROOT\splits\test_val2014.json` draws the held-out test manifest from val2014, minus the val subset.
3. Fetch only the listed images (about 160 KB each, about 3-4 GB, estimate). Each split gets its own folder (`images\train2014`, `val2014`, `test2014`), so no flat folder can leak test images into training:

```powershell
python scripts\fetch_images.py --root $env:SPATIAL_DATA_ROOT
```

The script uses https only, a timeout per request, bounded retries with backoff, refuses a body whose length differs from `Content-Length`, runs PIL `verify()` on every image, and writes `images_sha256.json` into each folder. It exits non-zero and lists the failed files; re-running fetches only what is missing. It was tested offline with a fake opener and then run for real on 2026-12-12 (all 21,570 images fetched, using the S3 host described above).

4. Prepare labels (detector + depth, GPU; duration for 20k images not measured, try `--limit 50` first). Always pass `--subset` and `--split` so only the listed images are labelled and each record carries its split:

```powershell
python -m spvqa prepare-data --images $env:SPATIAL_DATA_ROOT\images\train2014 --subset $env:SPATIAL_DATA_ROOT\work\subset_train.json --split train --out $env:SPATIAL_DATA_ROOT\work\qa_train
python -m spvqa prepare-data --images $env:SPATIAL_DATA_ROOT\images\val2014 --subset $env:SPATIAL_DATA_ROOT\work\subset_val.json --split val --out $env:SPATIAL_DATA_ROOT\work\qa_val
python -m spvqa prepare-data --images $env:SPATIAL_DATA_ROOT\images\test2014 --subset $env:SPATIAL_DATA_ROOT\splits\test_val2014.json --split test --out $env:SPATIAL_DATA_ROOT\work\qa_test
python -m spvqa qa-stats --data $env:SPATIAL_DATA_ROOT\work\qa_train
```

`prepare-data` resumes: re-run the same command after an interruption. An image counts as done when `meta\<id>.json` exists (it is written last, atomically, and holds the config hash and that image's QA samples). Done images are not analysed again; `qa.jsonl` and `meta_index.csv` are rebuilt in sorted image order, so a resumed run is byte-identical to an uninterrupted one. If the config (detector, depth incl. revision, relations, qa, seed) changed, it refuses with an error: use a new `--out`. An `--out` folder written before this change has no hash and is refused too. `prepare_data.manifest.json` lists the sha256 of the subset file and of `images_sha256.json` (when present) under `inputs`, and `outputs_sha256` of every output.

Every QA record has `language: "en"` (synthetic English labels, rule based, never translated).

Keep `depth.dtype: fp32` (fp16 gave NaN or metre-level errors).

## Train

Smoke first, then full. **On 6 GB, 2 images per batch ran out of memory.** The run that worked used `images_per_batch=1`, `grad_accum=4`, frozen vision, fp16.

```powershell
python -m spvqa train --data $env:SPATIAL_DATA_ROOT\work\qa_train --images $env:SPATIAL_DATA_ROOT\images\train2014 `
  --val-data $env:SPATIAL_DATA_ROOT\work\qa_val --val-images $env:SPATIAL_DATA_ROOT\images\val2014 `
  --out $env:SPATIAL_DATA_ROOT\runs\smoke --recipe optimized --set images_per_batch=1 --set grad_accum=4 --max-steps 8
```

For the full run use a new `--out`, drop `--max-steps`, add `--set epochs=<n> --set save_every=200`, and `--resume` after an interruption. With more VRAM, raise `images_per_batch`. Exact equivalence with an uninterrupted run holds at epoch boundaries only (see docs/EVAL.md); `model.revision` is recorded in metrics and the resume hash.

Old time estimate on the RTX 3060 Laptop (not measured): 2-3 h total with a shared vision pass and frozen encoder; 15-30 h for a full fine-tune.

## After training

`evaluate` and `infer` exist now (see `docs/EVAL.md`); `export-onnx` is still a stub. Evaluation reports per-relation exact match with bootstrap CIs over images, against always-"right" and majority-answer baselines, plus a small hand-checked set. Report agreement with the rules, never real-world accuracy.

## Keep the model

Weights never go in git. The result is `<out>\checkpoint_best\` (best validation metric), `<out>\checkpoint_last\` (end of training) plus `metrics.json`: back that folder up to a drive or private storage. Commit only the metrics and the config hash. COCO image terms and the base-model licences are still to be verified before any publication.
