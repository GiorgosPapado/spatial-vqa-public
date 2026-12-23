# Training handover: spatial VQA (BLIP) on another PC

Originally written 2026-12-12 for a PC move; **rewritten at the top on 2026-12-18**. The sections from "Status at handover (2026-12-12)" down are history and partly stale (they still say no model exists); this top section is current.

## Current state (2026-12-18)

**A model is trained; test v1 and test v2 have each been scored once** (latest: `docs/evaluation/results-2026-12-23.md`, macro 0.525 on test v2). Chosen model: `C:\data\spatial\runs\full\checkpoint_best` (BLIP, frozen vision, 5 epochs, best epoch 4). Val macro exact match 0.509; **test macro 0.545 (95% CI 0.520-0.573)**, scored once, never used for a choice. All numbers are agreement with the rule-generated labels, not real-world accuracy. Full tables: `docs/evaluation/results-2026-12-18.md`. Weights are outside git and **not backed up yet**: copy `checkpoint_best` and `metrics.json` to private storage.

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

## Handover 2026-12-21: image recovery and rule relaxation

For whoever continues (possibly another PC or session). Written 2026-12-21 as planning only; **updated 2026-12-23: R0, P1 and R1 are done; R1 was rejected by its hand check, so R2 is not applied** (see the phase table). Earlier plan phases: **P0 is done** (`docs/evaluation/headroom-val-2026-12-22.md`), and **P2 is dropped by its gate** (order-only share 0.0018 < 0.05). All of this is uncommitted. Full plan: `docs/plans/reach-070-macro-em.md`, section "2026-12-21 update: recover images and relax rules" (read it first). Sibling plan: `../spatial-captioning/docs/plans/accuracy-improvement.md`, section "2026-12-21 update: recover images from filter 1". Paths below are relative to `$SPATIAL_DATA_ROOT` (set it yourself; it is shared by both repos).

### Current state (MEASURED unless marked)
- COCO 2014 annotations: train 82,783 / val 40,504 images. Filters reject 47,173 / 23,215 (first failing rule: instance_count 23,524 / 11,595; too_crowded 9,441 / 4,520; near_full_image_box 6,246 / 3,183; has_crowd_annotation 6,232 / 3,051; min_resolution 1,730 / 866). Eligible: **35,610 / 17,289**.
- Selected: **18,570** train (requested 20,000) and **2,000** val subset; test v1 = 1,000 drawn, 339 labelled with pairs. The greedy skipped 14,119 (`multiset_cap`) + 2,921 (`duplicate_layout`) = 17,040 = 35,610 - 18,570 (so `n_train` was not the limit).
- Labels (train): **6,212 of 18,570** images have at least one QA pair (44,485 pairs); **12,358 are empty**; **1,718 are complete scenes** (nothing dropped). Of the 12,358 empty images, 11,280 have relations and 283 are complete, with a median of 6 dropped detections beyond the 4 kept (these three figures were measured earlier on 2026-12-21 and not re-checked in the plan's last pass: MEASURED (reported)). Val: 890 images / 6,853 pairs; test v1: 339 / 2,366.
- Main cause of empty images: the class name must be unique among all detections, dropped ones included (`where`, yes/no), and what_is_there, count and what_relation need a complete scene.
- A shared **raw detection cache** exists (written by spatial-captioning): `work/raw/torchvision_maskrcnn_v2_hf_zoedepth_nyu_kitti/`, 21,570 JSON files (18,570 + 2,000 + 1,000), one `config_sha256` in all of them, `raw_version` 1, every detection with score >= 0.35 with box, area, depth, score. The earlier plan text that said no such cache exists was wrong and has been corrected. Not verified: that spatial-vqa's own `qa_*/meta` objects equal these raw records.
- Model results are unchanged: `runs/full` test macro EM 0.545 (test v1, scored once; never re-score). Left/right is at chance (hypothesis: the model learns class priors, not geometry; not tested).

### Decisions (owner, 2026-12-21; details in the plan)
- D1 `max_instances` 10 for new train images (test v2 and val stay at 6). D2 no GPU time limit, phases resumable and cheapest first. D3 left/right relaxation experiment is in (yield lever, not an accuracy fix; the conservative rule stays the test definition). D4 both uniqueness relaxation and `max_instances`; detect only images not already labelled. D5 start with floor 0.6 (ignore `low_score` drops), hand-check bar 0.9. D6 relabel all images under the new version. D7 VQA-only `QA_FORMAT_VERSION`; shared `RULES_VERSION` stays 2.
- D8 add-on selection: existing selection fixed, new images added, `n_train` as large as the data allows. D9 (store dropped boxes in meta) is no longer needed: the raw records have them. D10 one shared detect+depth pass. D11 test v2 drawn before the new selection under the old filter. D12 (owner judges hand checks) **superseded by D18**. D13 thresholds and version names: planner's choice. D14 the owner approves phase by phase.
- D15 test v2 = one shared manifest of 2,500 images for both repos (the captioning plan's 2,000 is superseded). D16 for new images the multiset cap and layout dedup are fully OFF. D17 spatial-captioning builds the shared selection file and runs the single GPU pass from the venv that wrote the raw cache; spatial-vqa builds labels from the raw records. D18 the assistant is the single judge for both hand checks (100 pairs each, bar 0.9); every number is labelled "AI single judge, by eye, no inter-rater check", never ground truth. D19 val slice 500 images, salt `val_mi10`; no `person` cap (check the histogram); a detector re-run for a floor below 0.6 is decided after R1/R4.

### Phases (R0, P1 and R1 done; R1 rejected; R2 not applied)
| Phase | What | CPU / GPU | Status |
|---|---|---|---|
| R0 | annotation + meta diagnosis, raw-record reader, per-relation prior baseline | CPU | DONE 2026-12-23 (`docs/evaluation/recovery-diagnosis-2026-12-23.md`; raw records = meta on all train and val images) |
| P1 | test v2 manifest (2,500, old filter, before R3) | CPU (labelling later, GPU) | DONE 2026-12-23: manifest drawn, images fetched (`docs/evaluation/test-v2-preregistration.md`; excludes both test v1 manifests). Still open before scoring: raw labelling pass (`work/cap_test2`, completion not checked here), `relabel --source raw`, near-duplicate check |
| R1 | uniqueness relaxation on val (`qa.unique_ignore`, floors from the raw records), AI hand check | CPU | DONE 2026-12-23, REJECTED: hand check 51/100, bar 0.9 (`docs/evaluation/uniqueness-r1-handcheck-2026-12-23.md`); `qa.unique_ignore` stays `none`, format "1" stays |
| R2 | relabel all train from meta/raw under the new version | CPU | NOT APPLIED (R1 rejected) |
| R3 | add-on selection, val slice, disjointness, histograms | CPU (code) | DONE 2026-12-23: 19,316 added, 500-image val slice (`docs/evaluation/addon-selection-r3-2026-12-23.md`); perceptual-hash pass (`near-dup`) done for the pilot 200 only, open for the rest |
| R4 | fetch + label new images only (pilot 200 first); run from spatial-captioning | GPU (NEEDS-HARDWARE) + network | DONE 2026-12-23: 6,186 of 19,316 new train images have questions (43,805 samples), val slice 57 of 500 (360); `near-dup` on all new images excluded 2 (`manifests\spvqa_near_dup_train_addon.json`, sha256 `934bba2c…`) |
| R5 | left/right relaxation experiment `lr-relax-1`, AI hand check | CPU | DONE 2026-12-23, NOT ADOPTED: hand check 81/100 (`docs/evaluation/lr-relax-r5-handcheck-2026-12-23.md`); `relations.py` unchanged |
| R6 | retrain and compare on val (current vs +add-on) | GPU | DONE 2026-12-23, add-on NOT ADOPTED: val macro 0.482 against 0.509 (`docs/evaluation/addon-training-r6-2026-12-23.md`) |

Plan P5-P7 (2026-12-23): P5 has nothing to test (`blip-vqa-capfilt-large` has the same 790 weight tensors as `blip-vqa-base`).
P6 probe run (`docs/evaluation/probe-lr-2026-12-23.md`); paired mirror training not run. P7: seeds 42/43/44 give val
macro 0.507 / 0.514 / 0.503; pre-registration filled; decoding settings tried on val, greedy kept (`docs/evaluation/decoding-val-2026-12-23.md`).
**Test v2 scored once on 2026-12-23: macro 0.525 (95% CI 0.508-0.541), mean of three seeds.** The 0.71 target was not reached.
Results: `docs/evaluation/results-2026-12-23.md`. Test v1 and v2 are both spent. Nothing from this branch is committed.

### R4 commands (not run; PowerShell)

Selection files (R3, new, in `work\`): `spvqa_addon_train_mi10.json` (19,316), `spvqa_addon_train_mi10_pilot200.json`
(its first 200, a seeded random sample), `spvqa_val_mi10.json` (500). They are not the captioning plan's
`subset_train_mi10.json`; the image set is the add-on only (no base images). Wait until no other `prepare-data` run
uses the raw cache. Keep every folder below new: never point `--test-folder` or `--out` at an existing one.

```powershell
# start in the spatial-vqa repo root; spatial-captioning is its sibling folder
$VQA = (Get-Location).Path; $CAP = Join-Path $VQA "..\spatial-captioning"
$R = "C:\data\spatial"; $env:SPATIAL_DATA_ROOT = $R
# 1. pilot, in spatial-vqa (--splits test is only the script's flag for a manifest and folder of your choice)
Set-Location $VQA
.venv\Scripts\python.exe scripts\fetch_images.py --root $R --splits test --test-manifest $R\work\spvqa_addon_train_mi10_pilot200.json --test-folder $R\images\train2014_mi10_pilot200
# 2. pilot labelling, in ..\spatial-captioning with ITS venv (it wrote the raw cache)
Set-Location $CAP
.venv\Scripts\python.exe -m spcap prepare-data --images $R\images\train2014_mi10_pilot200 --subset $R\work\spvqa_addon_train_mi10_pilot200.json --split train --out $R\work\cap_train_mi10_pilot200
# 3. pilot yield, in spatial-vqa
Set-Location $VQA
.venv\Scripts\python.exe -m spvqa relabel --source raw --subset $R\work\spvqa_addon_train_mi10_pilot200.json --split train --out $R\work\qa_train_mi10_pilot200 --test-manifest $R\splits\test_val2014.json --test-manifest $R\manifests\test_val2014.json --test-manifest $R\manifests\test2_val2014.json
$pilot = $LASTEXITCODE   # the full run below starts only if this is 0
```

Record s/image, GPU peak and yield. Then the full run (the pilot's raw records are reused, its 200 images are fetched
again). It does nothing unless `$pilot` is 0 in the same shell:

```powershell
if ($pilot -eq 0) {
  # spatial-vqa
  Set-Location $VQA
  .venv\Scripts\python.exe scripts\fetch_images.py --root $R --splits test --test-manifest $R\work\spvqa_addon_train_mi10.json --test-folder $R\images\train2014_mi10
  .venv\Scripts\python.exe scripts\fetch_images.py --root $R --splits test --test-manifest $R\work\spvqa_val_mi10.json --test-folder $R\images\val2014_mi10
  # spatial-captioning
  Set-Location $CAP
  .venv\Scripts\python.exe -m spcap prepare-data --images $R\images\train2014_mi10 --subset $R\work\spvqa_addon_train_mi10.json --split train --out $R\work\cap_train_mi10_add
  .venv\Scripts\python.exe -m spcap prepare-data --images $R\images\val2014_mi10 --subset $R\work\spvqa_val_mi10.json --split val --out $R\work\cap_val_mi10
  Set-Location $VQA
} else { Write-Error "pilot relabel did not exit 0: full run not started" }
# then, in spatial-vqa: the relabel command of step 3 with the full manifest (--out $R\work\qa_train_mi10_add), and for
# the slice --subset $R\work\spvqa_val_mi10.json --split val --out $R\work\qa_val_mi10
```

Before training, once ALL add-on and slice images are fetched (CPU): the near-duplicate pass. Hits leave the training
add-on; the held-out image stays. Only the pilot's 200 images are checked so far
(`manifests\spvqa_near_dup_train_addon_pilot200.json`, 0 hits).

```powershell
Set-Location $VQA
.venv\Scripts\python.exe -m spvqa near-dup --drop train $R\work\spvqa_addon_train_mi10.json $R\images\train2014_mi10 `
  --against $R\manifests\test2_val2014.json $R\images\test2_val2014 --against $R\splits\test_val2014.json $R\images\test2014 `
  --against $R\manifests\test_val2014.json $R\images\val2014 --against $R\work\subset_val.json $R\images\val2014 `
  --against $R\work\spvqa_val_mi10.json $R\images\val2014_mi10 --out $R\manifests\spvqa_near_dup_train_addon.json
```

Training on base + add-on (R6, NEEDS-HARDWARE): repeat `--data` and `--images` in the same order, and pass the list
and both manifests; `evaluate` takes the same folders as `--train-data`, the list as `--train-exclude-list`:

```powershell
.venv\Scripts\python.exe -m spvqa train --data $R\work\qa_train --images $R\images\train2014 `
  --data $R\work\qa_train_mi10_add --images $R\images\train2014_mi10 `
  --exclude-list $R\manifests\spvqa_near_dup_train_addon.json `
  --train-subset $R\work\subset_train.json --train-subset $R\work\spvqa_addon_train_mi10.json `
  --val-data $R\work\qa_val --val-images $R\images\val2014 --out <new run folder> --recipe optimized `
  --set images_per_batch=1 --set grad_accum=4 --set epochs=5 --set save_every=200
```
(`default.yaml` has `epochs: 1`; without `--set epochs=5` the run stops after one epoch.)

### First steps for R0 (CPU, no GPU, read-only on data)
1. Confirm the environment: set `SPATIAL_DATA_ROOT`, use the repo `.venv` interpreter, run `.venv\Scripts\python.exe -m pytest -q -m "not slow and not gpu"` (last known: 299 passed on 2026-12-18; re-check) and `git status` (the 2026-12-18 uncommitted tree may still be uncommitted).
2. Read `work/subset_report.md`, `work/subset_train.json`, `work/qa_train/meta_index.csv`; re-check the table above and the 12,358 / 11,280 / 283 figures.
3. Write the raw-record reader (read-only; check `raw_version` and one `config_sha256`), compare 200 images' raw objects with `qa_train/meta` (uid, label, box, score) and report mismatches before using the raw records for anything else.
4. Then the rest of R0 per the plan: split `instance_count` rejects (< 2 vs 7..12), dry-run selection at `max_instances` 10 with D16, yield per instance count, same-class detections by score band, per-relation prior baseline on val. Write `docs/evaluation/recovery-diagnosis-<date>.md`.
5. Get the owner's approval before starting R1 (D14).

### Must not be done
- Do not touch, inspect answers of, or score test v1 or test v2 until the very end (P7). Test v1 is never re-scored (`evaluate` would need `--force`). Test v2 is drawn before R3, under `max_instances` 6, and its sha256 recorded.
- Never overwrite the shared `work/subset_train.json`, `work/subset_val.json`, the raw cache or the shared near-duplicate exclusion list (`manifests/exclude_near_duplicates.json`). New files only; the old `work/qa_*` folders stay untouched (check sha256 before and after).
- Any rule change gets a new version; never mix label versions in one training set; old results are not comparable with retrained ones on a new version. The shared `relations.py` is not changed without coordinating with spatial-captioning.
- Do not delete or recompute the shared raw cache: if `RawCache.read` raises a hash mismatch, stop and use the venv that wrote it. No concurrent GPU runs on the shared root.
- Do not present hand-check numbers as ground truth, and do not report a hybrid number as accuracy.

### Cross-repo dependencies
- Shared selection file (`work/subset_train_mi10.json`, per the captioning plan): one writer (spatial-captioning), the other checks its sha256.
- Shared raw cache and one GPU pass (new images only), from the venv that wrote the cache (torch 2.14.1, torchvision 0.29.1, transformers 5.22.2, per the captioning plan; unverified here).
- Shared test v2 manifest (2,500 images; for the captioning plan owner: its 2,000 is superseded) and shared val slice (500, salt `val_mi10`).
- Shared `relations.py` / rule thresholds: R5 and the captioning Phase 7 must use the same thresholds; names differ (`RULES_VERSION` 3 here, `v3-lr1` there), record the mapping in both DATA_CARDs.

### Open items
- Who writes the selection file is decided (spatial-captioning); still to agree: that this repo's `select-subset --exclude-manifest` (if built) matches it exactly.
- Closed by R0: spatial-vqa meta equals the raw records on all 18,570 train and 2,000 val images (no test records opened). The cache hash is pinned in `raw_cache.config_sha256` (`configs/default.yaml`).
- R0 rerun (read-only, under a minute): `python -m spvqa diagnose-recovery --test-manifest splits/test_val2014.json` with `SPATIAL_DATA_ROOT` set.
- Detector re-run for a floor below 0.6: decide after R1/R4 (may be unnecessary).
- Labelling speed: 2.8 s/image here vs about 2.5 images/s in the captioning handover (not reconciled). Free disk and raw-cache size not checked.
- The sentence "The labels are not the cause" in `docs/evaluation/results-2026-12-18.md` rests on a self-consistency check (0 of 8,302 left/right relations disagree with box centres); reword in R6. Older open items (back up `runs/full/checkpoint_best`, commit, `pip freeze`) from the 2026-12-18 section still stand.

### How to verify
- Every phase: `make lint`, `make test-unit`, `git diff --check` (the Makefile targets were not run in earlier sessions; if missing, say so). Router parity (`rules-check`) must stay 1.0 under every uniqueness setting. `assert_disjoint` over train / val / test v1 / test v2 / val slice. sha256 of the shared files unchanged before and after. `qa-stats` before/after against 6,212 images / 44,485 pairs. GPU steps are NEEDS-HARDWARE until run on the GPU PC.
