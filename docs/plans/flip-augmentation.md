## Plan: flip-augmentation (spatial-vqa)

Full form: it changes the training data pipeline and the resume/provenance hashes, it adds a label transform (left/right text swap) and it needs a retrain judged against a recorded baseline.
Branch `pre-training-fixes`. Code facts re-checked on 2026-12-13. Nothing has been run for this plan.

### Objective
The `full` run (optimized, frozen vision, 5 epochs, `checkpoint_best`, val macro EM 0.509 [0.489, 0.527]) is at chance on left/right: `yes_no:left` 0.506, `yes_no:right` 0.487, `where:left` 0.000, `where:right` 0.001, while `yes_no` above/below/front/behind reach 0.92-0.97 (`C:/data/spatial/runs/full/eval_val/eval.json`). The flip diagnostic shows the answer changes on a mirrored image in only 11.0% (left) and 15.75% (right) of yes/no cases, where it should be about 100%; above/below/behind/front change in 1-2.3%, as they should. Labels match the box geometry (0/8302 inconsistent), and 1 unfrozen epoch did not help. So the model ignores horizontal position. Add an opt-in horizontal-flip augmentation that mirrors the image and swaps left/right in the text, so every image is seen in both orientations with opposite answers. Then retrain and judge the result against the `full` run.

### Framing
Decision supported: whether the flip-trained model replaces `full` as the current best checkpoint. Unit: one QA pair, with bootstrap over images. Target: rule labels at `RULES_VERSION` "2" (labels on disk do not change). Primary metrics: `yes_no:left`/`yes_no:right` EM and the flip-diagnostic `answer_changed_on_flip`. Guard metrics: macro EM and the non-left/right relations. Baseline: the `full` run's `eval.json` and `flip_diag.json` (same val set, 6,853 pairs over 890 images). Split: val only. **The test split is not touched.** Language: en. Platform: CPU for the code and tests; the retrain needs the RTX 3060 (NEEDS-HARDWARE).

### Design decisions (recommendations)
1. **Text swap.** Swap `to the left of` and `to the right of` (the `PHRASE` values in `relations.py`) simultaneously, through one regex `\b([Tt])o the (left|right) of\b`. Keep the original capitalisation of `T`/`t`, and keep punctuation and the trailing period as they are. Apply it to the question and the answer of every pair of a flipped image:
   - `yes_no`: the question swaps (`Is the cup to the left of the bowl?` becomes `...to the right of...`) and the answer `Yes.`/`No.` stays. This is correct for the mirrored image.
   - `what_relation`: the **question** swaps (`What is to the left of the X?`). The answer is an object, so it stays.
   - `where`: the question stays and the answer swaps per clause (`To the left of the person and below the person.` becomes `To the right of the person and below the person.`). Mixed answers swap both ways at once, never sequentially.
   - `count_*` and `what_is_there` stay unchanged.
   - Fail loudly: after the swap, any remaining standalone `left` or `right` word (case-insensitive, `\b`) raises `ValueError`. This catches template drift such as `left of` or `LEFT`. Words like `light`, `bright` and `upright` are never touched.
   - `mirror_text` is an involution. A constant `MIRROR_VERSION = 1` is recorded in metrics.
2. **The swap equals the rules on a mirrored image.** `directed_relations` uses strict inequalities on the centre and the box edges. Under x → W−x, `right` becomes `left` exactly. `dx`, `dy`, depth, `contained`, the object selection and the clause order (left/right come before above in `RELATIONS`, and the obj/uid order does not change) all stay the same. A test proves this (Phase 1). Depth is not recomputed on the mirrored image. The label is defined as "the original label, mirrored"; record this in `DATA_CARD.md`.
3. **Per image, random per epoch, p = 0.5** (recommended) rather than always adding a flipped copy. `flip_for(seed, epoch, image_id, p)` is a pure function: sha256 of `f"{seed}:{epoch}:{image_id}"` mapped to [0,1) and compared with p. It uses no RNG state, so it does not depend on worker count or batch position, and a resume mid-epoch or at an epoch boundary sees identical flips. All pairs of an image get the same decision, because the key is the image and not the pair; this also makes `original_style`/`PairDataset` consistent for free. The cost is zero extra compute (about 2 h for 5 epochs, as before). Over 5 epochs about 97% of images are seen in both orientations. A "paired" mode (original and flipped copy in the same batch, the strongest counterfactual signal) doubles the vision and text passes (about 4 h). It is kept as a fallback only if the gate in Phase 3 fails (open question 2).
4. **Where it happens.** Only in the training loader built by `run._loaders`. `loop.fit` calls `make_loader(index_batches, epoch)` (new `epoch` argument; `loop.py:278`). `run._loaders` maps each index to `(i, flip)`, and the datasets' `__getitem__` accept `int | (int, bool)`. The flip is done in `data._load_pixels` with PIL `Image.Transpose.FLIP_LEFT_RIGHT` **before** the image processor, the same as `flip_diag.py`. The texts are swapped in `__getitem__` before collate. `_make_validator`, `evaluation/*`, `infer` and `evaluate` build their own datasets or inputs and stay unflipped. A test spies on this.
5. **No feature caching exists.** `loss.encode_images` runs the frozen vision model under `no_grad` on every batch (`loss.py:43-48`); nothing caches image features on disk or in memory (checked with grep). A flipped image therefore simply gets its own vision pass. If a feature cache is ever added, it must key on `(image_id, flipped)`. Note this in the `loss.py` docstring.
6. **Config.** `train.augment: {hflip_p: 0.0}` in `configs/default.yaml` (off). `hashed_train_config` drops `augment` when `hflip_p` is 0 or absent (the same pattern as `model_revision` in `config_sha256`). The `full` run's `config_sha256` and `full_config_sha256` therefore do not change, and its `resume.pt` still resumes. Any p > 0 changes both hashes. Values outside [0,1] raise.
7. **Caps.** With flip on, `check_caps` also runs over the mirrored train texts (`left`/`right` are single tokens, but check rather than assume).
8. **Unchanged:** the `complete` flag, `qa_mix` (it runs before the flip, and types do not change), val and test, `evaluate`/`infer`, and the labels on disk (`qa.jsonl`, `RULES_VERSION`). Shared code with spatial-captioning (`relations.py`) is not edited; the new code imports `PHRASE`.

### Reuse audit
- Reuse: `relations.PHRASE`/`INVERSE`, `relations.relations_of` and `qa.build_qa` (for the mirror-consistency test), `data.ImageDataset`/`PairDataset`/`_load_pixels`, `run._loaders`/`hashed_train_config`/`config_sha256`/`full_config_sha256`, `loop.fit`, `evaluation.generate.{load_checkpoint,generate_answers,resolve_device}`, and `tests/tiny_blip.py` with the fixtures in `tests/test_train_cli.py`/`test_train_val_cli.py`.
- Nothing exists for the text mirror or for flip-decision code: new `training/augment.py`. The flip diagnostic exists only in the session scratchpad and will be lost, so it is moved into the repo.

### File structure
```
src/spvqa/training/augment.py        new: MIRROR_VERSION, mirror_text, mirror_pair, flip_for
src/spvqa/training/data.py           modify: datasets accept (i, flip); _load_pixels(flip=)
src/spvqa/training/run.py            modify: _loaders(epoch-aware), hash rule for augment, caps, metrics
src/spvqa/training/loop.py           modify: make_loader(index_batches, epoch); docstring
src/spvqa/training/loss.py           modify: docstring only (no feature cache; key note)
src/spvqa/evaluation/flip_diag.py    new: flip diagnostic as a function (from the scratchpad script)
src/spvqa/cli.py                     modify: `flip-diag` subcommand (val only; refuses split=test)
configs/default.yaml                 modify: train.augment.hflip_p: 0.0
tests/test_augment.py                new: swap table, involution, rules-mirror consistency, flip_for
tests/test_training_data.py          modify: flipped item pixels/texts; val never flipped
tests/test_train_cli.py              modify: tiny-BLIP CLI run with hflip_p, hash rules, resume
tests/test_flip_diag.py              new: tiny-BLIP diag writes the schema
docs/EVAL.md, docs/DATA_CARD.md, docs/MODEL_CARD.md   modify: protocol, label-mirroring note
docs/evaluation/flip-augmentation.md new (runbook step): results vs the full run
```

### Data flow
qa.jsonl (unchanged) → qa_mix (train) → `make_batches(seed, epoch)` → `(i, flip_for(seed, epoch, image_id, p))` → `__getitem__`: PIL flip + `mirror_pair` on every QA of the image → grouped collate → `grouped_loss` (fresh vision pass). Val/eval: unchanged path, never flipped.

### Contracts touched
No `contracts/` directory; the docs act as the contracts. Data: none on disk. Model/run: `metrics.json` gains `augment: {hflip_p, mirror_version}` and a flip count per epoch; the hashes change only when p > 0. Eval: a new `flip_diag.json` schema (the keys of the scratchpad script plus `checkpoint`, `seed`, `n_per_relation`, `split: "val"`).

### Implementation order
Each phase is one `mlforge:developer` call. Every phase loads the `code-quality` rule, the `testing` skill, `backend-conventions/references/ml-pipelines.md` and `computer-vision` → `training-and-evaluation.md`. Phase 1 also loads `framing-and-data.md` (the Augmentation section). Everything runs on CPU with tiny BLIP.

**Phase 1: text mirror, flip decision, diagnostic in repo.** Files: `training/augment.py`, `evaluation/flip_diag.py`, `cli.py`, `tests/test_augment.py`, `tests/test_flip_diag.py`, `docs/EVAL.md`.
- [ ] Known-answer table (accepted): the 4 left/right templates above. The mixed `To the left of the bowl and to the right of the cup.` gives `To the right of the bowl and to the left of the cup.`, and `Above the plate and to the right of the cup.` gives `Above the plate and to the left of the cup.`.
- [ ] Unchanged: `Yes.`, `No.`, `A cup.`, `2.`, `What is there?`, `Where is the traffic light?`, `Is the cup above the bowl?`.
- [ ] Rejected (raise): `Is the cup left of the bowl?`, `TO THE LEFT OF THE BOWL.`, `the right side`.
- [ ] Involution: `mirror_text(mirror_text(s)) == s` over every text in the fixture QA.
- [ ] Rules consistency: for synthetic scenes, mirror the boxes (x → W−x). `relations_of(mirrored)` equals the original with left↔right swapped. `where` and `what_relation` records of `build_qa(mirrored)` equal `mirror_pair` of the original records. Every mirrored `yes_no` record is true under the mirrored relations.
- [ ] `flip_for` is deterministic, depends on epoch and image, does not depend on call order, and has a flip rate within ±0.03 of p over 10k ids; p=0 never flips, p=1 always flips.
- [ ] `flip-diag` on tiny BLIP writes `flip_diag.json` with the schema; `--split test` or a test-manifest path is refused.
- [ ] NEEDS-HARDWARE: `flip-diag` on `runs/full/checkpoint_best` (seed 42, n 400) reproduces the scratchpad numbers (left 0.11, right 0.1575), allowing GPU nondeterminism of ±0.01.

**Phase 2: training integration.** Files: `training/{data,run,loop,loss}.py`, `configs/default.yaml`, `tests/test_training_data.py`, `tests/test_train_cli.py`, `tests/test_training_loop.py`, `docs/DATA_CARD.md`, `docs/MODEL_CARD.md`.
- [ ] A flipped item's pixels equal the processor output of the PIL-mirrored image; its texts equal `mirror_pair`; an unflipped item is byte-equal to the current output.
- [ ] With `hflip_p=1.0`, a spy on `_load_pixels` shows that the validator and `evaluate` never request a flip.
- [ ] Hashes: the default config (augment absent or 0) gives the same `config_sha256`/`full_config_sha256` as before the change (a golden value computed from the current code is committed in the test); p=0.5 differs; p=1.5 raises.
- [ ] Tiny-BLIP CLI: `train --set augment.hflip_p=0.5 --max-steps 2`, then `--resume`, completes. The resume-equivalence test passes with p=0.5 at an epoch boundary. Changing p refuses the resume.
- [ ] metrics record `augment` and the flip counts per epoch. The existing 153+ tests pass, `make lint` is clean, mypy is reported as not run (no config).

**Phase 3: retrain and evaluate (runbook, NEEDS-HARDWARE, RTX 3060).**
1. Gate run (about 25 min): `optimized`, frozen vision, `epochs=1`, `hflip_p=0.5`, `images_per_batch=2`, `grad_accum=2`, new `--out runs/flip_e1`. Run `flip-diag`. If `answer_changed_on_flip` for left/right is below 0.3, stop and bring the result back to planning (paired mode or unfreeze); do not run step 2.
2. Full run with the same settings as `full` except `hflip_p=0.5`: 5 epochs, new `--out runs/flip`, about 2 h.
3. `evaluate --split val` (batch 16, `checkpoint_best`), `flip-diag`. Write `docs/evaluation/flip-augmentation.md` with a side-by-side table against `full`.

Acceptance (all on val, `checkpoint_best`):
- [ ] `answer_changed_on_flip` ≥ 0.8 for both `to the left of` and `to the right of`.
- [ ] `answer_changed_on_flip` ≤ 0.05 for above/below/behind/in front of.
- [ ] `yes_no:left` and `yes_no:right` EM: the lower 95% CI bound is ≥ 0.60 (from 0.51/0.49).
- [ ] `where:left`/`where:right` EM > 0 with the CI excluding 0. This is reported, not a gate, because `where` is 0.10 overall (compound answers).
- [ ] Macro EM ≥ 0.489 (`full` − 0.02).
- [ ] Each of `yes_no` above/below/front/behind, `what_relation:*` and `count_class` drops by at most 0.02 (point estimate). Any larger drop is listed, with its CI.

### Risks
- Flip may not be enough if the frozen ViT features plus the text encoder cannot carry horizontal position. Mitigation: the 1-epoch gate, then paired mode or unfreezing as planned fallbacks, not ad-hoc changes.
- A silent text-swap bug teaches wrong labels. Mitigation: simultaneous regex, raise on stray left/right, the rules-consistency test, and the involution test.
- Reproducibility of old runs. Mitigation: `augment` stays out of the hash when off (golden-hash test).
- Mirrored real-world asymmetries (text, driving side) do not affect these question types. Depth is not re-estimated on the mirror image (noted in `DATA_CARD.md`).
- Val leakage through augmentation. Mitigation: the flip exists only in the train loader, covered by the spy test.

### Reviews
`mlforge:ml-systems-reviewer` on Phases 1-2 (training pipeline, label transform, hashes). No portability check is needed: no device-selection change.

### Not run / not verified by this plan
No code exists yet and no tests have been run. The numbers above are copied from `eval.json` and the scratchpad `flip_diag.json`; they were not re-measured. Not verified: that `full`'s `resume.pt` hash is unaffected (the Phase 2 golden test covers it), GPU determinism of the diagnostic, the actual runtime of the retrain, and mypy (no config). The test split stays unscored.

### Open questions
1. Is p = 0.5 random per image per epoch acceptable, rather than always adding a flipped copy?
2. If the gate fails: try paired mode (about 2x time) or unfreeze the vision encoder with flips first? Recommendation: paired mode.
3. Are the acceptance thresholds right: ≥ 0.8 change-on-flip, yes_no left/right lower CI ≥ 0.60, and at most 0.02 regression?
4. Should the diagnostic be a CLI subcommand (`flip-diag`, recommended) or `scripts/flip_diag.py`?
5. Should the retrain stay frozen-vision to isolate the effect (recommended), with unfrozen only as the fallback?
6. Is the config name `train.augment.hflip_p` fine?

On approval, the `mlforge:developer` agent builds this one phase at a time.
