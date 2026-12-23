# Test v2: split record and pre-registration

Drawn 2026-12-23, before any P2+ model work. **Test v2 was scored on 2026-12-23 and is spent: do not score it again.** Paths are relative to `$SPATIAL_DATA_ROOT`.

## Manifest (shared with spatial-captioning, owner decision D15)

| Item | Value |
|---|---|
| File | `manifests/test2_val2014.json` (the name spatial-captioning's plan uses) |
| sha256 | `d798019b7d15cfb566983f46b2e189d70a0d1beffbc2df71190a02156b29beff` |
| Images | 2,500 val2014, simple random sample, seed 42 |
| Pool | 13,361 = 17,289 eligible - 2,000 val subset - 1,928 test v1 images |
| Filters | as for test v1, `max_instances` 6 (recorded in the manifest as `filter_config`) |
| Annotations sha256 | `e1b4d1bc54906827b1a029981b1c77f2088bd4462569b7615db7929070c3ab47` |

Do not draw it again, in either repo: another method or seed gives other images. (spatial-captioning's planned `--salt test2` ordering was not used; its 2,000-image figure is superseded.)

## Excluded sets

There are **two different** 1,000-image "test v1" manifests with the same file name. They share 72 image ids. Both are excluded, and both count as spent.

| Manifest | sha256 | Note |
|---|---|---|
| `splits/test_val2014.json` | `b30cd24477a432f5fa4c8380df101131e75c63521afb899ff5bec05c8d697731` | spatial-vqa; same bytes as the repo's `splits/` copy; has the scored marker (2026-12-18) |
| `manifests/test_val2014.json` | `cb6cdb444a944b1266bac1fcd3a9d838183d723ec23c5673604e5bf964475334` | spatial-captioning; scored 2026-12-18 according to its handover |
| `work/subset_val.json` | `e6335ac36a7cffd770a1ea6953eb5854b5f54950f51a0c79bccbdd6b2478db41` | val subset |

Also checked: no id or file name shared with `work/subset_train.json` (train2014 by construction). Not checked: near-duplicate (perceptual hash) overlap of test v2 with train, val or test v1. Later selections (the add-on train selection and the `val_mi10` slice) must exclude this manifest; spatial-captioning's default `test_manifest` still points at its v1 file.

Command:

```powershell
$R = $env:SPATIAL_DATA_ROOT
python -m spvqa select-test --n-test 2500 --seed 42 --train-subset $R\work\subset_train.json `
  --exclude-manifest $R\splits\test_val2014.json --exclude-manifest $R\manifests\test_val2014.json `
  --out $R\manifests\test2_val2014.json
```

## Images

2,500 of 2,500 fetched on 2026-12-23 into `images/test2_val2014` (400 MB), a new folder so that `images/test2014` is untouched. `images_sha256.json` there has sha256 `4b8d82acffe3c01ab41dc642885d4987c1a934ea00749fa852edff176de5ef4b`.

```powershell
python scripts\fetch_images.py --root $R --splits test --test-manifest $R\manifests\test2_val2014.json --test-folder $R\images\test2_val2014
```

## Labelling

Only counts may be inspected, never answers or answer statistics. There is **one** detector and depth pass (D17); spatial-vqa runs no second one.

### 1. Raw records (GPU)

Shared pass (owner decisions D10, D17): run from the spatial-captioning repo with the venv that wrote the raw cache, with no other GPU job or `prepare-data` running on the shared raw folder. It writes the raw detector and depth records that both repos use.

```powershell
.\.venv\Scripts\python.exe -m spcap prepare-data --images $R\images\test2_val2014 --subset $R\manifests\test2_val2014.json --split test --out $R\work\cap_test2
```

### 2. spatial-vqa labels (CPU, from the raw records)

Format "1" (`qa.unique_ignore: none`, the default; R1 was rejected, see `uniqueness-r1-handcheck-2026-12-23.md`):

```powershell
python -m spvqa relabel --source raw --subset $R\manifests\test2_val2014.json --split test --unique-ignore none --out $R\work\qa_test2
```

It reads the shared raw records only (pinned `raw_cache.config_sha256`) and prints only the image count. The output `prepare_data.manifest.json` also records sample counts: counts only, do not open `qa.jsonl` or `meta/`.

Both steps ran on 2026-12-23 (2,500 images each; no captions, answers or statistics were opened). Label files in `work/qa_test2`:

| File | sha256 |
|---|---|
| `qa.jsonl` | `788e12feb4d6854eed950044fccec070110c4343c2f7ec2cb53e9acb4b9141dc` |
| `meta_index.csv` | `55f7ad1f8766c41dd2d1d072c01a7e8c66f3143e3ae7db5e856541f94bef6514` |
| `prepare_data.manifest.json` | `b15d8f0d620aaf327b0df5cef360bd10b75c6ef675f336702c0b5ea2f7ae8201` |

## Near-duplicate check (required before scoring)

A perceptual-hash (pHash) check of test v2 against train, val and both test v1 manifests must run before scoring. **Pre-registered:** every test v2 image with a hit is excluded from scoring, for every checkpoint. The method, the threshold and the excluded image ids (with the sha256 of that list) are recorded here before scoring; the manifest is not redrawn.

### Method and threshold (fixed 2026-12-23, before any hash of a test v2 image was compared)

`python -m spvqa near-dup` (`src/spvqa/data/near_dup.py`): the hash of spatial-captioning's `spcap dedup` (64-bit pHash: grayscale, 32x32 bilinear, 2-D DCT, 8x8 block, median without DC), list version `phash64-v1`. A hit is **Hamming distance <= 6 of 64 bits**. The same rule applies to the train exclusion (new add-on images against every held-out set; there the add-on image leaves train and the held-out image stays).

Why 6 (measured on train2014 only, seed 42): on 500 images, JPEG quality 40 and half-size copies stay within distance 2 (all of them), a 2% crop on every side within 6 in 86% (within 8: 97%); among 172,413,165 pairs of different train images 19 are within 6, 27 within 8, 82 within 10. 6 is also the value the shared captioning list uses. A false hit only removes an image. Not caught: mirrored images, stronger crops, heavy colour edits.

### Result (run 2026-12-23; image hashes only, no captions, answers or statistics)

Test v2 (2,500) against `work/subset_train.json` (18,570), `work/subset_val.json` (2,000), `splits/test_val2014.json` (1,000) and `manifests/test_val2014.json` (1,000): **1 image excluded from scoring**, image id 578492 (`COCO_val2014_000000578492.jpg`), distance 0 to train image 388662. Scored: 2,499 images at most (those with labels).

| List | sha256 |
|---|---|
| `manifests/spvqa_near_dup_test2_val2014.json` | `6a1347b2a27b791808c54b5c773a70c18f9a079e1a7976f46621d71bcb19fb97` |
| `manifests/spvqa_near_dup_train_addon_pilot200.json` (train side, first 200 add-on images only; 0 hits) | `3bf2eac28a173f70c3cd88f42b1a34bc0c1639a961221cd801991f2ad464ea92` |

The train-side check of all add-on images against every held-out set ran later on 2026-12-23 (2 excluded, `manifests/spvqa_near_dup_train_addon.json`). The add-on was not adopted, so no scored checkpoint trained on it.

### Applying it

Test v2 is scored **only** via `$SPATIAL_DATA_ROOT\manifests\test2_val2014.json`, never through a copy or another path: the scored marker and the exclusion list live next to that file. `evaluate` also refuses a test list whose threshold is not 6 or that was not compared against `subset_train`, `subset_val` and both test v1 manifests.

`evaluate --split test ... --exclude-list $R\manifests\spvqa_near_dup_test2_val2014.json`. The list is refused if it was built from another test manifest, and test v2 cannot be scored without it while that file sits next to the manifest.

## Pre-registration (fill in and commit before scoring)

Filled 2026-12-23, before any scoring of test v2. No change tried on val beat the existing recipe (canonical order dropped, R1, R5 and the add-on rejected, `capfilt-large` identical in weights to the base model), so the baseline and the final model are the **same recipe**: `optimized`, frozen vision encoder, 5 epochs, original training data (data sha256 `1f85ada4ce1f0ab33c5a7bb7192d071cf5fb2e303bfee2a785d06556433bd7f0`). Three seeds of it are scored.

- Checkpoints (`model.safetensors` sha256, train config sha256, val macro):

| Path | Seed | sha256 | config_sha256 | val |
|---|---|---|---|---|
| `runs/full/checkpoint_best` | 42 | `590ffa1ec4159927f41730b270a9464f810348239e15f26bde7dff057041d5db` | `9b13e5c070468eb546f22511936cdd28aac1eca3c1401cb27244e4f2576e06d4` | 0.507 |
| `runs/p7_s43/checkpoint_best` | 43 | `c789eacc0e3e8ef2b69064a05801d9c6c0f3ef1a09820111dd29dce1d221fa3c` | `9b809e29114890d0149fdcd409a231b9637946df500efb6ab055a7bd46acce68` | 0.514 |
| `runs/p7_s44/checkpoint_best` | 44 | `5e394729215494b922d8ff3cf41c7c8ec1fc8b603d36a0379c9fbad7a11dbe68` | `f62635b71937c3ddeaef36029d136763883937e60ee049f211939efd925c83de` | 0.503 |

- **Headline: the mean of the three seeds**, with each seed and its CI listed. No seed is picked after seeing test v2.
- Label version: `RULES_VERSION` 2, `QA_FORMAT_VERSION` "1", labels config sha256 `6088d3139495f4b07a021f78f2f18a126a4a2a23197d0cd8d7110b3b6ac36935` (same for `qa_val` and `qa_test2`).
- Primary metric: macro exact match over the question types, image-bootstrap 95% CI.
- Additional, reported separately and never in place of the primary: exact match per type and per relation, clause and item F1, count MAE, baselines, and the share of pairs about left/right or 'where' with the model's score on the rest (the plan's wording B).
- Greedy decoding, `evaluate`'s default (no `--num-beams`, `--length-penalty` or `--end-bias`). Eight settings were tried on val on 2026-12-23 and none beat greedy (`decoding-val-2026-12-23.md`). Any other decoding setting is not part of this scoring.
- How several checkpoints are scored in one use of the split: one `evaluate` call with `--checkpoint` repeated, on the same rows and baselines; results are written only after every one is scored, and the marker records one use listing all of them
- Near-duplicate exclusion: hits are excluded. Method, threshold, excluded id and list sha256: recorded in the section above
- Scored: once, last. **Scored 2026-12-23** (`results-2026-12-23.md`). This line was edited afterwards; the file's sha256 before scoring is in `$SPATIAL_DATA_ROOT/runs/test_v2_provenance.json`.

### Scoring command

On `cuda`, batch size 16. `$env:SPATIAL_DATA_ROOT` set. The same command ran on val (without the test flags) on 2026-12-23. `<out>` is `$R\runs\test_v2_scoring`, a new folder.

```powershell
$R = $env:SPATIAL_DATA_ROOT
.\.venv\Scripts\python.exe -m spvqa evaluate --split test --allow-test `
  --checkpoint $R\runs\full\checkpoint_best --checkpoint $R\runs\p7_s43\checkpoint_best --checkpoint $R\runs\p7_s44\checkpoint_best `
  --data $R\work\qa_test2 --images $R\images\test2_val2014 --train-data $R\work\qa_train `
  --train-subset $R\work\subset_train.json --val-subset $R\work\subset_val.json `
  --test-manifest $R\manifests\test2_val2014.json --exclude-list $R\manifests\spvqa_near_dup_test2_val2014.json `
  --device cuda --batch-size 16 --bootstrap 1000 --out $R\runs\test_v2_scoring
```

Before the run, the label files, images, checkpoints, manifest and exclusion list are hashed and compared with this record, and the git commit and uncommitted files are saved with those hashes in `$R\runs\test_v2_provenance.json`.

### Aggregation

`scripts/aggregate_seeds.py` reads the per-checkpoint folders (`eval.json`, `predictions_<split>.jsonl`) of the one `evaluate` call and writes `aggregate_<split>.json` next to them (aggregates only: no rows, questions or answers). It fails if the folders do not hold the same row set, or if a seed's recomputed macro differs from its `eval.json`.

- Primary: mean over the three seeds of macro exact match. 95% CI: image bootstrap, 1,000 resamples, seed 42; each draw resamples images once, computes every seed's macro on that draw, then averages. Each seed's own value and CI (from `eval.json`) are listed. The CI covers image sampling, not seed-to-seed variation.
- Means over seeds: micro, per-type and per-relation exact match, clause F1, item F1, count MAE (predictions without a number are left out of the MAE; their number, `n_unparsable`, is listed beside it).
- Wording B: N = scored pairs; K = pairs where the question parser (`qa_parse.parse`) gives `left_right` or `qtype == 'where'`; P = K / N; Z = the model's exact match on the other N - K pairs, mean over seeds. Headline Z is macro (over the question types left among those pairs); micro is listed too.
- Baselines do not depend on the seed: they are read from any seed's `eval.json`.

```powershell
python scripts\aggregate_seeds.py <out>\full-checkpoint_best <out>\p7_s43-checkpoint_best <out>\p7_s44-checkpoint_best --split test
```

`<out>` is the `--out` folder of that `evaluate` call.
