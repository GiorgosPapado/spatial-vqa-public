## Plan: pre-training-fixes (spatial-vqa)

Full form: it changes the label rules, the loss, the evaluation protocol, the split design and the data contract (`qa.jsonl`, manifests, `resume.pt`).
Source: `docs/PRE_TRAINING_FIXES.md` (fixes 1-14 and owner decisions). Branch `pre-training-fixes` off `training-handover`. I re-checked the line numbers against the code on 2026-12-12. pytest has not been run.

### Objective
Make the first real training run trustworthy. Resume has to work. Training and generation have to agree on the first decoder token. The labels follow the agreed rules and carry a version. There is a test set that never touches val, and an `evaluate` command can judge a run. Data preparation has to be resumable and traceable. After that comes the 1-epoch pilot.

### Framing
Decision supported: whether the fine-tuned BLIP reproduces the rule-based spatial labels well enough to keep training (pilot, then the epoch count). Unit: one QA pair, with bootstrap resampling over images. Target: rule-derived answers at `rule_version` (agreement with the rules, not real-world truth). Primary metric: normalised exact match per question type plus a macro average over types. Baselines: majority answer per type, and question-only (most frequent train answer for the same question string). Splits: train2014 subset for training, val2014 subset for model selection, and an iid val2014 test manifest disjoint from both, scored once. Language: English synthetic labels (`language: en`). Platforms: CPU for everything except the full data and training runs, which need the RTX 3060 12 GB.

### Re-checked code facts (differences from the doc)
- Fix 1: `cli.py:108` puts `resume` in the overrides. `run.py:22` merges them into `tcfg` and `run.py:97` hashes `tcfg`. `loop.py:116-119` compares the hashes. Confirmed.
- Fix 4: in `loss.py:42`, `answer_ids` comes straight from the tokenizer and starts with [CLS]. HF `generate` starts from `text_config.bos_token_id`. The decoder shifts labels internally, so only the first input token is wrong. HF `forward` (the `original_style` recipe, `run.py:89-91`) has the same pattern. Also check whether the HF decoder loss applies label smoothing 0.1, and record what you find in the loss docstring.
- Fix 8: `loop.py:211-213` saves resume state only at the end. `run.py:107-117` computes val loss once, after training.
- Fix 9: `run.py:76-79`, train only. Fix 10: `loop.py:107` and `loop.py:199`. Fix 11: `loop.py:167-168`.
- Extra 1: `loop.py:117` calls `torch.load(weights_only=False)`. The code-quality rule requires `True`.
- Extra 2: `from_pretrained` at `run.py:71,83` and `depth.py:93,95` has no `revision=` pin.
- Extra 3, a test-leak risk: `cli.py:93` globs every `*.jpg` in `--images`. If test images land in the `val2014` folder, `prepare-data` for val would label them too. Phase 3 adds a `--subset` filter.
- Extra 4: there is no mypy config and no `make typecheck`. Ruff runs at a lenient gate. So mypy is reported as not run, not as passing.
- Extra 5: `tests/test_cli.py:7` expects `evaluate` and `infer` to be stubs. That expectation changes on purpose in Phase 4.

### Shared code with spatial-captioning (must stay byte-identical apart from the package name)
`data/relations.py` (container rule, `RULES_VERSION`), `data/assemble.py` (resume, input hashing, `split`/`language`/`rule_version` plumbing), `data/subset.py` (test manifest, 3-way disjoint check), `data/depth.py` (revision pin), `lineage.py` if touched, `scripts/fetch_images.py`, and the committed test manifest `splits/test_val2014.json` (same seed and ids). `qa.py` belongs to this repo only. Its sibling counterpart is `captions.py`, which needs the same completeness reasoning. Every shared-code phase ends with a diff against `../spatial-captioning/src/spcap/...`. The sibling gets the same edit in its own session; this plan does not write to the sibling.

### Contracts touched
There is no `contracts/` directory. `docs/DATA_CARD.md`, `docs/EVAL.md` and `docs/MODEL_CARD.md` serve as the contracts (see open question 8).
- Data: each `qa.jsonl` record gains `rule_version`, `language: "en"`, `complete` and `split`. The prepare-data manifest gains `inputs` (subset json and image sha256 manifest) and a per-image config hash for resume. A new committed test manifest is added.
- Model/run: `metrics.json` gains `git_commit`, `full_config_sha256` (train + relations + detector + depth + qa), val history, best epoch and per-type metrics. `resume.pt` gains best-val state and the python/numpy RNG state, and loads with `weights_only=True`. `resume.pt` files from before this change will not resume, which is acceptable because no real run exists yet.
- Eval: new `eval.json` schema. Results are recorded in `docs/evaluation/`.

### Implementation order
Each phase is one `mlforge:developer` call. Every phase must load the `code-quality` rule, the `testing` skill and `backend-conventions/references/ml-pipelines.md`. All phases run on CPU with tiny BLIP or fake detector/depth backends unless a step is marked NEEDS-HARDWARE.

**Phase 1: training correctness (fixes 1, 4, 9, 10, 11, part of 12, extra 1)**
Skills: `computer-vision` → `training-and-evaluation.md`. Files: `cli.py`, `training/run.py`, `training/loop.py`, `training/loss.py`, `configs/default.yaml`, `tests/test_training_loop.py`, `tests/test_training_loss.py`, new `tests/test_train_cli.py`.
- `config_sha256` leaves out the run-control keys (`resume`, `max_steps`, `save_every`, `save_resume`, `num_workers`, `gpu_memory_fraction`) through a named constant.
- In the grouped loss, the first decoder input token becomes `bos_token_id`. Labels stay unchanged and position 0 is ignored by the shift.
- A per-step LR schedule (warmup + decay), chosen by config (open question 3). The old epoch-wise ExponentialLR stays selectable.
- The short final accumulation group is scaled by its real size.
- `check_truncation` also runs on val (and test when given).
- `metrics.json` gets `git_commit` (subprocess with a timeout; `null` outside git) and `full_config_sha256`.
- `torch.load(..., weights_only=True)`.

Acceptance:
- [ ] A CLI-level test runs `train --max-steps 2`, then `train --resume` with tiny BLIP and a monkeypatched `from_pretrained`. The second run continues and does not raise.
- [ ] Changing `lr` still makes resume refuse.
- [ ] Parity test on tiny BLIP: teacher-forced argmax from the grouped loss path equals greedy `generate` for an overfit pair. The test fails if the first token is [CLS].
- [ ] Slow test (`-m slow`, real `Salesforce/blip-vqa-base`, CPU, network): the same check on 3 real pairs. Record the before/after result in the report.
- [ ] Unit test: the LR changes per optimizer step and the warmup reaches the peak LR. `epochs=1` no longer gives a constant LR.
- [ ] Unit test: a 5-micro-batch epoch with `accum=2` gives the same gradient as a direct mean over the last group.
- [ ] Existing resume-equivalence test still passes. `make lint` and `make test-unit` are clean.

**Phase 2: label rules, rule version, completeness (fixes 5, 13, part of 14)**
Skills: `computer-vision` → `framing-and-data.md`. Files: `data/relations.py` (shared), `data/qa.py`, `data/assemble.py` (shared, record fields only), `configs/default.yaml`, new `cli.py qa-stats` subcommand (or `scripts/qa_stats.py`), `tests/test_relations.py`, `tests/test_qa.py`, `docs/DATA_CARD.md`.
- Config changes: `depth_diff: 1.5` and `min_score: 0.6`.
- Container rule: suppress left/right/above/below for a pair when intersection-over-smaller-box ≥ `contain_iom` (default 0.8, open question 2). It goes in `relations_of`, not `directed_relations`, so `subset.py` geometry tags and existing subsets stay unchanged.
- `RULES_VERSION` constant in `relations.py`.
- Records gain `rule_version`, `language: "en"` and `complete`.
- `what_relation` is gated on `scene.complete`, because a dropped object could also satisfy the relation and make the answer ambiguous. `where` and `yes_no` stay but carry the `complete` flag (open question 5).
- `qa-stats` tabulates relation, question-type and answer frequencies and the complete/incomplete counts from a prepare-data folder. It is used at 50 images and again at full scale.

Acceptance:
- [ ] Known-answer tests for each rule change:
  - a 1.2 m depth gap gives no behind/front; 1.6 m does;
  - a 0.5-score detection is dropped;
  - a cup inside a table box gives no left/right;
  - accepted and rejected cases for each.
- [ ] Every record has the 4 new fields.
- [ ] Incomplete scenes emit no `what_relation`, `what_is_there` or `count_*`.
- [ ] `qa-stats` on a fixture folder gives the expected table.
- [ ] `relations.py` and `assemble.py` diffs are recorded for porting to the sibling.
- [ ] NEEDS-HARDWARE (GPU, real models): `prepare-data --limit 50`, then `qa-stats`, then a 10-image hand check recorded in `docs/DATA_CARD.md`. This is a manual gate before any full run.

**Phase 3: test-set tooling (fix 3, extra 3)**
Skills: `computer-vision` → `framing-and-data.md`. Files: `data/subset.py` (shared), `cli.py` (`select-test`, `prepare-data --subset/--split`), `data/assemble.py` (shared: `split` field), new `splits/test_val2014.json` (committed), `tests/test_subset.py`, `tests/test_cli.py`.
- `select_test`: seeded iid sample of `n_test` ids from the eligible `candidates_from_coco` val2014 pool, minus the val subset.
- `assert_disjoint` is generalised to N named splits. It runs in `select-test`, in `prepare-data` and at train/evaluate start.
- `prepare-data --subset <json>` keeps only the listed file names and records the subset json in `inputs`.

Acceptance:
- [ ] On a synthetic COCO fixture: the same seed gives the same ids, and the test set is disjoint from val.
- [ ] An overlapping train/val/test fixture raises an error that names the split pair.
- [ ] `prepare-data --subset` on a folder with extra images labels only the listed ones.
- [ ] The manifest records seed, n, source annotation sha256 and ids.
- [ ] Generating the real manifest needs `instances_val2014.json` (data, CPU). If the annotations are not on hand, mark it NEEDS-DATA.

**Phase 4: evaluate and infer (fix 2)**
Skills: `computer-vision` → `training-and-evaluation.md`, `inference-and-serving.md`. Files: new `src/spvqa/evaluation/{metrics.py,generate.py}`, `cli.py` (`evaluate`, `infer`; `export-onnx` stays a stub), `tests/test_evaluation.py`, `tests/test_cli.py` (stub expectation changes: evaluate/infer no longer stubs, export-onnx still a stub), `docs/EVAL.md`.
- Answer normalisation: lowercase, trim, drop the trailing period, collapse whitespace.
- Batched greedy `generate` with explicit device selection and CPU fallback.
- Per-type and macro exact match, plus per relation for `what_relation`, `where` and `yes_no`.
- Majority and question-only baselines fitted on train `qa.jsonl`.
- Seeded image-level bootstrap 95% CIs, 1000 resamples.
- Results split by `complete`.
- `eval.json` goes into the run dir.
- A test-split guard: `--split test` refuses if `test_scored.json` exists, unless `--force`. Each use is logged.
- `infer --checkpoint --image --question` prints the answer.

Acceptance:
- [ ] Normalisation table test with accepted and rejected pairs.
- [ ] Baselines and bootstrap on a fixed fixture match hand-computed values within tolerance.
- [ ] End-to-end `evaluate` on tiny BLIP with a 3-image fixture writes `eval.json` with per-type keys.
- [ ] Second test scoring is refused.
- [ ] CPU smoke test of `infer`.

**Phase 5: training integration (fix 8, question mix)**
Skills: `computer-vision` → `training-and-evaluation.md`. Files: `training/loop.py` (split `fit` first if it exceeds the function budget, as a behaviour-preserving step of its own), `training/run.py`, `training/data.py`, `configs/default.yaml`, tests.
- Per-epoch val runs through Phase 4's evaluator (macro EM; selection metric is open question 6) plus val loss.
- `checkpoint_best/` is kept by the val metric and `checkpoint_last/` at the end. Test data is never touched.
- `resume.pt` carries best metric, val history and the python/numpy RNG state.
- `train.qa_mix.min_spatial_frac: 0.5`: seeded downsampling of `what_is_there`/`count_*` in train only. Before and after type counts go into metrics.
- Train/val/test disjointness is asserted at start (it needs the subset jsons, or the image ids from the `qa.jsonl` files).

Acceptance:
- [ ] On tiny BLIP over 2 epochs: val history has 2 entries and the best checkpoint matches the argmax.
- [ ] Resume after epoch 1 gives the same final metrics and the same best epoch as an uninterrupted run.
- [ ] Mix test: the spatial fraction is ≥ 0.5 and stable for a given seed. Val and test are left untouched.

**Phase 6: data fetch, prepare-data resume, provenance, docs (fixes 6, 7, rest of 12, rest of 14, extra 2)**
Skills: none domain-specific. Load the `docker` rule for the dependency pins. Files: new `scripts/fetch_images.py` (shared), `data/assemble.py` (shared), `data/depth.py` (shared, `revision=`), `training/run.py` (`revision=`), `configs/default.yaml` (`model.revision`, `depth.revision`), `pyproject.toml`, new `constraints/ml-cu126.txt`, `README.md`, `docs/TRAINING_HANDOVER.md`, `docs/MODEL_CARD.md`, tests.
- `fetch_images.py`:
  - https, with a timeout on every request;
  - bounded retries with backoff;
  - Content-Length check before promoting `.part`;
  - PIL `verify()` on each image;
  - writes `images_sha256.json`;
  - covers the train, val and test manifests, each in its own folder.
- `assemble` resume:
  - skip images whose `meta/<id>.json` exists and whose stored config hash matches;
  - write per-image samples, and build `qa.jsonl` in sorted order;
  - a config mismatch refuses to resume.
- Pins: exact versions in the `ml` extra plus the constraints file.
- Docs:
  - fix the `TRAINING_SMOKE.md` reference at `default.yaml:27`;
  - README lists the real commands;
  - the handover covers the new flow.

Acceptance:
- [ ] Fetch tests with a fake HTTP opener cover: a truncated body is rejected, retries stop at the maximum, and a corrupt JPEG is rejected.
- [ ] An interrupted-then-resumed `assemble` with fake backends gives a `qa.jsonl` and digest identical to an uninterrupted run.
- [ ] The manifest lists the input hashes.
- [ ] NEEDS-HARDWARE/network: confirm that `torch==2.14.1` and `transformers==5.22.2` resolve on the training PC, generate the constraints with `pip freeze`, and look up the HF revision SHAs.

**Operational runbook after the code (all NEEDS-HARDWARE, RTX 3060)**
1. Run `prepare-data` for train, val and test, each with `--subset`.
2. Run `qa-stats` on the full set and confirm the mix cap.
3. Run a 1-epoch pilot with per-epoch val.
4. Run `evaluate` on val. Record the results in `docs/evaluation/`.
5. Decide the epoch count.
6. Score the test set once, at the end.

### Risks
- Fix 4 changes the loss, so loss numbers before and after are not comparable. Mitigation: record it in metrics with `loss_version`, and treat no earlier result as a baseline (none exists).
- Shared-code drift with spatial-captioning. Mitigation: phase-end diffs and an identical `RULES_VERSION` in both repos.
- A label rule change shrinks front/behind (46% → about 35% of pairs at 1.5 m) and the min_score change drops objects. Mitigation: the 50-image gate and `qa-stats`.
- Test leakage through the flat image folder. Mitigation: `--subset` plus disjointness asserts at every stage.
- Per-epoch generation on about 20k val pairs adds minutes per epoch. Mitigation: a `val_max_images` option, seeded and fixed across epochs.
- A per-step schedule tied to the total step count means extending a finished 1-epoch pilot by resume is not a true continuation (open question 4).

### Reviews
- Phases 1-5: `mlforge:ml-systems-reviewer` (CV/training row).
- Phase 6: `mlforge:platform-engineer` (dependency pins, network script).
- `mlforge:adversarial-reviewer` optionally on Phases 1 and 2 together (loss and labels, consequential and hard to undo after a full run).
- Run `/mlforge:portability-check` for CPU/CUDA selection in `evaluate`/`infer`.

### Open questions
1. Fix 4: should `original_style` (HF forward, which also starts from [CLS]) stay as a faithful reproduction of the original, or get the bos fix too? Recommendation: leave it and document it.
2. Container rule: is intersection-over-smaller-box ≥ 0.8 for all class pairs acceptable, or should it be limited to a support-class list (table, bed, couch, ...)? Also confirm `min_score` 0.6 and `depth_diff` 1.5.
3. LR schedule: linear warmup (about 3% of steps) + cosine to 0, or warmup + constant, or keep ExponentialLR and only document it? Recommendation: warmup + cosine.
4. Pilot: a separate fresh 1-epoch run, with the full run started fresh afterwards (recommended), or must the full run extend the pilot by resume? The second option forces a constant or epoch-wise schedule, and changing `epochs` changes the hash.
5. Completeness: gate `what_relation` and only flag `where`/`yes_no` (recommended), or gate all relation questions on `complete`?
6. Question mix: is "spatial ≥ 50%" right, counting `what_relation`, `where` and `yes_no` as spatial? Should model selection use macro EM over all types or spatial-only EM?
7. Test set size: `n_test` = 1000 (handover suggestion)? Is the seed the top-level 42?
8. Contracts: keep `DATA_CARD`/`EVAL`/`MODEL_CARD` as the contracts, or create `contracts/` from templates? Recommendation: keep the docs, since this is a single private repo.
9. Should `num_workers` and `gpu_memory_fraction` also be left out of the resume hash? Recommendation: yes.

On approval, the `mlforge:developer` agent builds this one phase at a time.
