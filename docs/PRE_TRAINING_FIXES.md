# Pre-training fixes: spatial-vqa

Historical review from before the first training run. "The handover" below is a working note that has been removed; what is still valid is in [TRAINING.md](TRAINING.md) and [DECISIONS.md](DECISIONS.md).

Written 2026-12-12 from a static review of branch `training-handover` (`py_compile` passed on `training/*.py` and `cli.py`; pytest not run). Line numbers are from that commit; re-check before editing. Work on a new branch off `training-handover`. The sibling repo `spatial-captioning` shares the data code (`subset.py`, `detect.py`, `depth.py`, `relations.py`, `assemble.py`); keep fixes to shared code identical in both, and see its `docs/PRE_TRAINING_FIXES.md`.

## Context

- Training PC (this one): **RTX 3060 12 GB** (Ampere, bf16 OK), 63 GB RAM, Ryzen 7 7700X, ~155 GB free on C:, `core.autocrlf=false`.
- Data: COCO 2014, public. One data root for both spatial repos (`SPATIAL_DATA_ROOT`):
  1. Annotations (253 MB): http://images.cocodataset.org/annotations/annotations_trainval2014.zip; put `instances_train2014.json`, `instances_val2014.json` in `<root>\annotations\`.
  2. `python -m spvqa select-subset` (seeded; chose 18,570 train images on the old PC).
  3. Fetch only those images (~3-4 GB, estimated) with `scripts/fetch_images.py` (after fix 6).
  4. `prepare-data` per split into separate output folders. Labels are regenerated with Mask R-CNN + ZoeDepth; they will not match the old YOLO-based pairs (original notebooks only in `_archive/` on the old PC). Do not compare numbers with the old pipeline.

## Owner decisions (2026-12-12)

Label rules and test-set design delegated to the fixer ("whatever you find best"). Decisions below.

| Topic | Decision |
|---|---|
| Label rules | Apply the four rule fixes listed in the handover, including raising front/behind `depth_diff` from 0.8 to the data card's suggested 1.5 m. Then run `prepare-data --limit 50`, tabulate relation and question-type frequencies, hand-check 10 images, and only then run the full ~20k images. |
| Test set | Random (iid) sample from eligible val2014 images **not** in the val subset, written once to a committed test manifest (image ids + seed), asserted disjoint from train and val like `subset.py:assert_disjoint`. Same procedure, seed and ids in `spatial-captioning`. Scored once, at the end. |
| Question mix | Tabulate type/answer distribution on the full `qa.jsonl`; cap count and "What is there?" questions so spatial questions are at least half of the training pairs; always report metrics per question type. |
| First run | A 1-epoch pilot once `evaluate` exists, then decide epochs from per-epoch val. |

## Fix before training

1. **`--resume` is always rejected** (`cli.py:108`, `training/run.py:20-30,92`, `loop.py:~95`): `resume=True` lands in `tcfg`, `config_sha256(tcfg)` changes, resume raises "written with a different config". Exclude run-control keys (`resume`, `max_steps`, `save_every`) from the hash; add a CLI-level resume test (the unit test at `tests/test_training_loop.py:42` hand-feeds the hash and misses this).
2. **Build `evaluate` (and `infer`)** (`cli.py:6-10` are stubs): exact match with answer normalisation, per question type, with a question-only / majority-answer baseline and bootstrap CIs. Without it a run cannot be judged.
3. **Test-set tooling** per the decision above, before the final `prepare-data`.
4. **First decoder token parity (suspected)**: `training/loss.py:42` feeds `answer_ids` starting with [CLS] (101); BLIP generation likely starts from bos/[DEC] (30522). Add a test: on a few training pairs, `generate` output vs teacher-forced argmax must agree; if they differ, use bos as the first decoder token in the loss.
5. **Apply and validate the label rules** (decision above) in `configs/default.yaml` (`depth_diff: 0.8`, `min_score: 0.45` today) and record the rule version in every QA record.

## Should fix

6. `fetch_images.py` (in the handover): check `Content-Length` before promoting `.part`, retry with backoff, use https, run PIL `verify()` on each image, and write a sha256 manifest of the downloaded images (COCO publishes no per-image hashes). Move it into `scripts/` instead of the doc.
7. `prepare-data` resume (`data/assemble.py:~150-170`): skip images whose per-image meta exists, write `qa.jsonl` incrementally, and hash the inputs (`subset_*.json`, image manifest) in the data manifest.
8. Per-epoch validation and best-checkpoint by val metric (`loop.py:~150-165` saves only at the end; never select on test). Resume files should include everything needed to continue.
9. `training/run.py:~104`: run `check_truncation` on val (and test), not only train (`a_cap` 32).
10. LR schedule: `ExponentialLR` steps per epoch, so with `epochs=1` the LR is constant and `lr_gamma` is inert. Add warmup + per-step schedule, or document.
11. Short last accumulation group is scaled by `1/accum` (`loop.py:~130`): scale by the actual group size.
12. Provenance: record git commit and the full config hash (including relations/detector config) in `metrics.json`. Pin the `ml` extra (versions only in the handover's pip line today; check that `torch==2.14.1` and `transformers==5.22.2` resolve) and add a lockfile/constraints file.
13. Incomplete scenes: "Where is X?" and yes/no questions are still emitted when `scene.complete` is false (only "What is there?"/count are gated). Either gate them too or add a `complete` flag to each record and filter at training time.
14. Docs: `configs/default.yaml:27` references missing `docs/TRAINING_SMOKE.md`; README still calls `prepare-data`/`train` stubs. Add `language: en` to records (synthetic English labels).

## Not verified

pytest; `relations.py` correctness and the 46% front/behind rate (measured in the sibling repo's review, same code); detector/depth modules; real VRAM and time; COCO and model licences.
