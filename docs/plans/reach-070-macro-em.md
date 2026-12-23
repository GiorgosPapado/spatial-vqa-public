## Plan: reach-070-macro-em (spatial-vqa)

Full form: it changes the label format (a new version), the evaluation protocol (a new frozen test split, extra metrics) and the model and data scale, and it needs to decide honestly how to report the results. Written 2026-12-19 from the docs and code on `readme-results` (68de25b). **Nothing here has been run.** All targets are ESTIMATE unless marked MEASURED.

**Update 2026-12-21:** see "2026-12-21 update: recover images and relax rules" at the end (where the COCO images are lost, the class-uniqueness relaxation, `max_instances`, the left/right rule analysis, owner decisions). It corrects the P4 assumption that all 35,610 eligible train images can be reached by raising `n_train`.

### Objective
Raise the headline **test macro exact match (EM) from 0.545 to at least 0.71** (+30% relative; 0.545 x 1.3 = 0.709, called "the 0.70 goal"), and report the result so that it can be defended. Two kinds of improvement are kept apart throughout and are never added together:
- **(A) Model-only.** BLIP answers every question. This is learned agreement with the rule labels, and it is the only number that can carry the 0.70 goal.
- **(B) Hybrid / by construction.** The rules answer some questions (`infer --route auto`). On those rows the answer equals the label by construction (parity 1.0), so a hybrid EM is **not accuracy**. It is always reported split by answer source and next to the hand check.

**Bottom line (ESTIMATE):** no *likely* model-only combination reaches 0.71. The best likely case is about 0.63. Model-only 0.71 needs the optimistic case **and** a working left/right fix in the model, which failed 4 times. The hybrid reaches about 0.77-0.81 at once, but much of that is the tautology, so it is never a headline accuracy.

### Framing
Decision supported: which checkpoint and which label format to report. Unit: one QA pair, with a bootstrap over images. Target: the rule labels (`RULES_VERSION` 2 relations; a new **QA format version** if Phase 2 is approved). Primary metric: macro EM over 6 types (each type weighs 1/6; +0.16 macro needs +0.98 summed over types). Additional metrics, never replacing EM: clause/item F1 and count MAE. Baselines: majority per type 0.279, question-only 0.301, `full` 0.545 (test v1). Splits: all choices on **val only**. The final score is on a **new frozen test v2**, scored once (see Evaluation validity). Language: en (synthetic labels, never translated). Platform: CPU for code and tests; training and labelling on the RTX 3060 12 GB (NEEDS-HARDWARE).

### Headroom table (test v1 per type MEASURED; everything else ESTIMATE)
| Type (test n) | Now MEASURED | Main levers | Cons. | Likely | Optim. |
|---|---|---|---|---|---|
| count_class (298) | 0.84 | more data, large model | 0.84 | 0.86 | 0.88 |
| count_total (158) | 0.53 | more data, large model | 0.55 | 0.60 | 0.68 |
| what_is_there (158) | 0.32 | canonical item order (P2), data | 0.40 | 0.50 | 0.62 |
| what_relation (213) | 0.76 | data, large model; left/right part at chance | 0.77 | 0.80 | 0.86* |
| where (575) | 0.10 | canonical clause order (P2); left/right clauses cap it | 0.15 | 0.25 | 0.45* |
| yes_no (964) | 0.73 | left/right only (others 0.89-0.99) | 0.73 | 0.75 | 0.86* |
| **Macro, model-only (A)** | **0.545** | | **0.573** | **0.627** | **0.725** |

*The optimistic column assumes a model left/right fix (P6) reaching about 0.75 on left/right. Without it: optimistic what_relation 0.80, where 0.30, yes_no 0.76, so macro **0.673**. So: **model-only 0.71 is reachable only in the optimistic case with a working left/right fix.** Plan for 0.60-0.65.

Hybrid (B), `rules_route: leftright`. The rule share is MEASURED on val routing (44% of yes_no and 44% of what_relation go to rules, 100% of where). Model accuracy on the non-left/right rows is ESTIMATE (~0.95 yes_no, ~0.88 what_relation):
| | count_class | count_total | what_is_there | what_relation | where | yes_no | Macro |
|---|---|---|---|---|---|---|---|
| Today's model + router | 0.84 | 0.53 | 0.32 | ~0.93 | 1.00 by constr. | ~0.97 | **~0.765** |
| Likely model + router | 0.86 | 0.60 | 0.50 | ~0.93 | 1.00 by constr. | ~0.98 | **~0.81** |
| Route counts/what_is_there to rules too | 1.00 | 1.00 | 1.00 | ... | ... | ... | ~1.0, meaningless |

Routing count/what_is_there to rules is therefore **rejected as a scoring lever**: it pushes hybrid EM towards 1.0 tautologically and proves nothing. It can be an inference option later, reported like the other rule rows.

**Reporting wording (to use verbatim):**
- A: "Model-only (BLIP answers every question): macro exact match X [95% CI a-b] against rule-generated labels (QA format vN) on test v2 (n images, scored once). Previous: 0.545 on test v1, labels v2; the label format and the test split differ, see the same-recipe baseline Y on test v2."
- B: "Hybrid `infer`: K of N test v2 pairs (P%) are about left/right or 'where' and are answered by the labelling rules themselves, so they match the labels by construction (not a measure of accuracy). The model scores Z on the remaining pairs. In a hand check, rule answers were correct in 31 of 40 cases (0.78, 95% CI 0.63-0.88; the errors came from the detector, one AI judge)." Never write "hybrid accuracy 0.81" or put a combined number in a headline.

### Levers considered
- **Canonical answer order (label change, P2).** Highest value. `where` clauses are ordered by detector uid and then relation (`relations_of` sort), and the 3-clause cut uses that same order. `what_is_there` items follow mask-area order (`select_objects`). Neither order can be seen in the image, so strict EM punishes correct content. Fix it at the label: sort clauses by (`RELATIONS` index, anchor name) **before** the cut, and sort items by display name. The model then learns a deterministic order and EM stays strict. CPU only: QA is rebuilt from the stored `meta/<id>.json` (`scene_from_meta`), with no re-detection. yes_no/count/what_relation records stay byte-identical (same rng call order; tested).
- **An order-insensitive or partial-credit metric** (clause-set F1 for where, item F1 for what_is_there, count MAE). **Additional only**: reported in its own section, never counted toward the 0.70 goal, and EM stays the headline. On val it also measures how much of the error is order alone (P0).
- **More labelled training images (P4).** The yield is 6,212/18,570 (33%). `select-subset` found 35,610 eligible train2014 images; using all of them adds about 17,000 images, about 5,700 labelled, about 1.9x data. Cost: about 2.6 GB disk, about 13 h of labelling (2.8 s/image, MEASURED on the 50-image probe), training about 1.5 h. Gain likely +0.01-0.04 macro (ESTIMATE). Relaxing the subset filters (`max_instances` 6) is a further, separate decision.
- **Label rule or yield changes** (`min_score`, `n_big_items`, `require_relations`). (Corrected 2026-12-21: the shared raw cache keeps all detections, so many object-selection changes need no GPU; see the update section.) In spatial-vqa's meta, dropped objects are stored without boxes or depth, so object-selection changes that the raw records cannot answer need **full GPU re-labelling** of all splits plus `RULES_VERSION` 3 in the shared `relations.py` (spatial-captioning!). They also change the test labels. Not recommended in this plan (open question 6). P0 only diagnoses the yield from meta.
- **`blip-vqa-capfilt-large` (P5).** The ViT-L vision encoder stays frozen. VRAM, size and licence are unverified: `full` peaked at 8.1 GiB at `images_per_batch=2`, and large needs a `--max-steps 8` probe at 1-2 images per batch. Pin `model.revision`. Gain +0.00-0.05 (ESTIMATE).
- **Left/right in the model (P6, research, stop rule).** (1) A linear probe: do the frozen vision tokens encode the horizontal order of the two named boxes? (2) Only if they do: paired original+mirror batches with a consistency term (about 4 h for 5 epochs), using the flip-plan gate (`answer_changed_on_flip` ≥ 0.3 after 1 epoch, else stop). A dedicated left/right head is listed but not planned: it bypasses generation and is close to a rule.
- **Selection and noise.** Val macro CI is about ±0.02, so differences below about 0.02 are not resolvable. 3 seeds of the final recipe (P7); epoch 4 was the val peak, so more epochs are not a lever.

### Evaluation validity
- Test v1 (339 images) was scored once on 2026-12-18. **It is not re-scored** (that would need `--force`, a second use). A v3-format relabel of v1 would also change its answers.
- **Recommended: test v2.** Draw a new manifest from the val2014 pool minus the val subset **and minus test v1** (`select-test` needs an exclude option; the pool was 15,289). Use n = 2,500 images, which gives about 850 labelled images and about 6k pairs (ESTIMATE), so the CI is tighter than v1. Draw it, record its sha256 and commit it **before** any model work (P1). Label it with detector+depth once; QA text comes from meta in the frozen format. Only counts are inspected, no answers or stats.
- **Pre-registration** (`docs/evaluation/test-v2-preregistration.md`, before scoring): the exact checkpoints and metrics. Score (a) the same-recipe baseline on the final labels, (b) the final model chosen on val, (c) optionally `full` in v2 format, all in **one** scoring use. That needs `evaluate` to accept several checkpoints per use, or a documented `--force` per listed checkpoint (open question 4). The marker is per-manifest sha, so v2 gets its own marker.
- Every reported number has a bootstrap CI over images (existing `score`). Hybrid numbers are always split by source. Real-world accuracy only comes from a hand check: optionally 200 test v2 questions judged by the owner for model vs rules (open question 8).

### Reuse audit
- Reuse: `metrics.{normalise_answer,score,bootstrap_ci,Baselines}`; `qa.{scene_names,where_clauses,where_answer,build_qa}`; `qa_answer.scene_from_meta`; `rules_check` (val routing shares); `flip_diag.check_val_only`; `evaluation.run.{check_split_use,record_test_use,evaluate}`; `subset.select_test`; `training.augment` and `run._loaders` (paired mode); `predictions_val.jsonl` from `runs/full/eval_val` (P0 needs no GPU).
- Nothing exists for: error/headroom analysis, partial-credit metrics, relabel-from-meta, a QA format version, the test-manifest exclude, multi-checkpoint scoring, the vision probe.

### File structure
```
src/spvqa/evaluation/metrics.py      modify: add clause/item F1, count MAE as extra keys; EM untouched
src/spvqa/evaluation/analysis.py     new: val-only headroom report (order-only errors, left/right share in where, yield)
src/spvqa/data/qa.py                 modify: qa.answer_order legacy|canonical (+QA_FORMAT_VERSION); legacy byte-identical
src/spvqa/data/relabel.py            new: build qa.jsonl from meta/ under a new config hash and provenance
src/spvqa/training/augment.py        modify: re-canonicalise where after mirror_text (only if flips are used with canonical)
src/spvqa/data/subset.py, cli.py     modify: select-test --exclude-manifest; analyse, relabel; evaluate multi-checkpoint
src/spvqa/evaluation/probe.py        new (P6, optional): frozen-token left/right probe
configs/default.yaml                 modify: qa.answer_order (default legacy)
tests/...                            new/modify per phase; golden tests/golden/build_qa_v2.json stays byte-equal in legacy
docs/evaluation/*.md, EVAL.md, DATA_CARD.md, MODEL_CARD.md, README.md   modify per phase
```

### Contracts touched
No `contracts/` directory; the docs act as contracts. Data: a new QA format version (where/what_is_there order) recorded in every record and in the config hash. `RULES_VERSION` stays 2 (relations unchanged, shared file untouched). Eval: new metric keys, test v2 manifest, pre-registration file. Model: possibly a new base model id and revision. The inference path (`infer` router) follows the shared `where_answer` helper, so router parity must be re-run.

### Implementation order
All phases load the `code-quality` and `ml-python` rules, the `testing` skill, `backend-conventions/references/ml-pipelines.md` and `computer-vision` → `training-and-evaluation.md`. P2 also loads `framing-and-data.md`. Each phase ends with `make lint`, `make test-unit` and `git diff --check`; mypy is reported as not run (no config). No commits unless asked; weights and runs stay under `SPATIAL_DATA_ROOT`.

**P0: val headroom analysis + extra metrics (CPU, about 0.5 day).** Files: `metrics.py`, `analysis.py`, `cli.py`, tests.
- [ ] Known-answer tests for clause-set F1, item F1 and count MAE. Existing EM outputs are byte-identical (golden `eval.json` on a fixture).
- [ ] `analyse --data qa_val --predictions predictions_val.jsonl --test-manifest ...` refuses test rows. It reports, on val (MEASURED): order-only errors in where and what_is_there, the share of where answers with a left/right clause, set-EM, F1, the yield breakdown from meta (no relations / no used / solo), and the hybrid split by source (from `rules_check`). It writes `docs/evaluation/headroom-val-<date>.md`, which replaces ESTIMATE cells with val MEASURED values.
- [ ] Gate: if order-only errors are under 0.05 of where+what_is_there, drop P2 and replan.

**P1: test v2 manifest + protocol (CPU code; about 2 h GPU labelling, about 400 MB fetch).** Files: `subset.py`, `cli.py`, tests, pre-registration doc.
- [ ] `select-test --exclude-manifest test_val2014.json`: disjoint from val subset and v1 (test), seeded, sha256 recorded. Labelled with the current detector+depth; meta stored; no answers inspected.

**P2: canonical QA format (CPU, minutes to relabel).** Files: `qa.py`, `relabel.py`, `augment.py`, config, tests, DATA_CARD.
- [ ] `legacy` output is byte-identical to `build_qa_v2.json`. Under `canonical`, only where/what_is_there answers change, and the yes_no/count/what_relation records are byte-equal.
- [ ] The router parity property test passes under both orders. `rules-check` on relabelled val gives parity 1.0.
- [ ] `relabel` writes new folders for train/val/test v2 with a new config hash. The old `work/qa_*` folders are untouched.
- [ ] If flips are ever combined: `mirror_pair` of a canonical where answer equals the canonical answer of the mirrored scene (test).

**P3: same-recipe retrain on canonical labels (GPU, about 45 min per seed; 2 seeds).** Val eval. Acceptance: report val macro, per type and seed spread vs `full` 0.509. Expected where/what_is_there gain (ESTIMATE +0.10/+0.15).

**P4: more training data (GPU, about 13 h labelling + 1.5 h training; +2.6 GB).** `select-subset` with all eligible images (open question 5), fetch, `prepare-data`, relabel canonical, retrain. Acceptance: val macro ≥ P3 + 0.01 with a CI note; train/val/test disjointness check passes.

**P5: blip-vqa-capfilt-large (GPU; probe 10 min, run about 2-4 h ESTIMATE).** Licence and revision recorded first. Acceptance: peak VRAM under 11 GiB at the chosen batch, val macro vs P4 reported; kept only if better by ≥ 0.02.

**P6: left/right research (optional, GPU; probe about 1 h, paired run about 4 h).** Stop rule: the probe is at chance, or the 1-epoch `answer_changed_on_flip` is under 0.3. Then stop and keep left/right as a documented limitation.

**P7: final selection and single test scoring (GPU, about 3 x run time + 30 min).** 3 seeds of the best val recipe. Pre-register, then score test v2 once (baseline P3 recipe + final). Write `docs/evaluation/results-<date>.md` with the A and B sections and the wording above. Update the README.

### Risks
- Label-format change read as a model gain: mitigated by the P3 same-recipe baseline on the same labels and by the wording that names the format.
- Test reuse or peeking: v1 is frozen, v2 is drawn before work starts, pre-registration is required, and the marker is kept.
- Tautological hybrid number: always split by source; count/what_is_there routing rejected.
- Flip plus canonical order mismatch: test in P2; flips stay off unless P6 succeeds.
- Effects within noise (±0.02): seeds, and val decisions require ≥ 0.02.
- Large model OOM or slowness on 12 GB: probe first. Shared-file drift with spatial-captioning: `relations.py` is untouched.
- Disk: each base checkpoint is about 1.5 GB (ESTIMATE). Delete non-chosen checkpoints only with the owner's approval.

### Reviews
`mlforge:ml-systems-reviewer` on P0+P2 (metrics, label format, relabel provenance) and on P1/P7 (split protocol, pre-registration). No portability check (no device-selection change).

### Not verified
Every target except "Now". The test left/right share of yes_no (val-derived), model accuracy on non-left/right rows, the order-only error share, large-model VRAM, size and licence, labelling time for 17k images (extrapolated from 50), test v2 yield, seed variance, and whether the vision tokens carry left/right.

### Open questions
1. Is a **QA format change (canonical order)** acceptable, given that the headline then is on a new label format and is not directly comparable to 0.545? Recommended: yes, with the P3 same-recipe baseline.
2. Test v2 (new manifest, n = 2,500 drawn, recommended) or a documented second use of test v1?
3. Should a new `QA_FORMAT_VERSION` in `qa.py` be used, keeping `RULES_VERSION` 2 and the shared `relations.py` unchanged (recommended)?
4. Final scoring of several pre-registered checkpoints: build multi-checkpoint `evaluate` (recommended), or use documented `--force`?
5. More data: all 35,610 eligible images (about 13 h GPU) or also relax the subset filters?
6. Label rule or yield changes (RULES_VERSION 3, full re-labelling): out of scope (recommended) or in?
7. Run P5 (large model) and P6 (left/right research), or stop after P4 if val is near 0.62?
8. Owner hand check of about 200 test v2 answers to get a real-world number for model vs rules? Who judges?
9. Is 0.62-0.65 model-only plus the split hybrid report acceptable if 0.71 model-only is not reached?

On approval, the `mlforge:developer` agent builds this one phase at a time.

---

## 2026-12-21 update: recover images and relax rules

Added 2026-12-21 at the owner's request; the sections above are unchanged apart from the pointer at the top. **Nothing here has been run.** MEASURED = read from existing files under `$SPATIAL_DATA_ROOT/work` (`subset_report.md`, `qa_*/prepare_data.manifest.json`) and re-checked on 2026-12-21; "MEASURED (reported)" = measured earlier the same day from the same files, not re-checked here; everything else is ESTIMATE.

### Owner decisions (2026-12-21)
- D1: `subset.max_instances` ceiling = **10** (was 6).
- D2: GPU budget: **no limit** ("as long as it takes"). Phases stay resumable and ordered cheapest first; the R4 pilot still runs before the full labelling run.
- D3: the left/right relaxation experiment (R5) is **in**: yield plus hand-checked precision; the conservative rule stays the test definition.
- D4: both the uniqueness relaxation and the `max_instances` change; detect+depth-label only images not already labelled.
- D5 uniqueness floor: start with the meta-only rule (ignore `low_score` drops, floor 0.6). A lower floor or an overlap rule was thought to need a detector re-run; **corrected 2026-12-21: it can be computed from the raw records with no GPU** (see the cache correction below). Hand-check precision bar **0.9**.
- D6: relabel **all** images under the new version (not only the 12,358 empty ones).
- D7 version id: VQA-only `QA_FORMAT_VERSION` in `qa.py`; the shared `RULES_VERSION` stays 2.
- D8 selection: build the add-on selection code (`--exclude-manifest`, caps start from the existing selection) and relax `max_per_multiset` and the layout dedup for the new images. The existing selection stays fixed and new images are **added**. `n_train` as large as the data allows (no fixed target). `person` may exceed the 25% class cap.
- D9: store dropped boxes and scores in meta for the new labelling run (additive field). **Superseded in practice 2026-12-21 by the raw-cache correction below:** the shared raw records already hold every detection with box and score, for existing and new images, so no change to `scene_to_dict` / meta is needed; meta stays as is.
- D10: share the expanded image set and the GPU labelling with spatial-captioning: **one** detect+depth pass, each repo builds its own text from the shared raw records (see D17).
- D11 test v2: draw it **before** the new selection so it is excluded, under the **old** `max_instances` 6 filter for comparability with test v1. A small val slice of 7-10-object scenes may be added.
- D12 hand checks (R1, R5): the owner judges the final precision numbers (one judge, by eye). An AI may pre-screen candidates; its count is reported separately and labelled as such. **SUPERSEDED by D18 (2026-12-21).** Kept here for the record.
- D13 left/right thresholds and version name: planner's choice, recorded in R5.
- D14: the owner approves phase by phase; nothing starts until the owner says so.

Further owner decisions, 2026-12-21 (later the same day; they close the three questions that were open):
- D15 test v2: **one shared manifest of 2,500 images for both repos**, drawn **before** the new selection, under `max_instances` 6, excluding the val subset and test v1. spatial-captioning's plan had 2,000; that figure is superseded (the captioning plan owner is told through the handover).
- D16 for the new images the `max_per_multiset` cap and the layout dedup are fully **OFF** (not raised), matching the captioning plan (`max_per_multiset: null`, no layout dedup). This fixes the exact meaning of D8's "relax".
- D17 spatial-captioning builds the shared selection file and runs the single detect+depth GPU pass, from the venv that wrote the existing raw cache (so `config_sha256` matches). spatial-vqa builds its labels from those raw records (a new raw-record reader is needed here, see R0/R1/R4).
- D18 the assistant (an AI) is the **single judge for both hand checks** (R1 uniqueness, R5 left/right relaxation): 100 pairs each, precision bar 0.9. This **supersedes D12** ("owner judges"). Every hand-check number must be labelled "AI single judge, by eye, no inter-rater check" and is never presented as ground truth.
- D19 val slice of 7-10-object scenes: **500 images**, salt `val_mi10` (aligned with captioning); `person` share cap among added images: **none**, check the histogram after selection; a later detector re-run for a floor below 0.6: decide after R1/R4 (it may be unnecessary, see the correction below).

### Objective (update)
Get more labelled images and QA pairs without weakening the evaluation: (1) recover labelled images that currently give no pair, by relaxing the class-uniqueness rule from the cached meta (CPU); (2) admit busier COCO images (`max_instances` 10) and detect+depth-label **only** images not already in the train/val/test manifests (GPU, shared with spatial-captioning); (3) measure a looser left/right rule as a **data-yield lever**, not as a fix for the model's left/right accuracy. These are data levers for track (A). They do not change the 0.71 estimate above until R6 measures them on val.

### Where the images go (MEASURED)
| Stage | train2014 | val2014 |
|---|---|---|
| COCO 2014 images | 82,783 | 40,504 |
| Rejected by filters (first failing rule), total | 47,173 | 23,215 |
| - `instance_count` (2 <= anns with area >= 1% of image <= 6) | 23,524 | 11,595 |
| - `too_crowded` (> 12 anns of any size) | 9,441 | 4,520 |
| - `near_full_image_box` (> 80% of image) | 6,246 | 3,183 |
| - `has_crowd_annotation` | 6,232 | 3,051 |
| - `min_resolution` (< 320 px) | 1,730 | 866 |
| Eligible | 35,610 | 17,289 |
| Greedy skipped: `multiset_cap` / `duplicate_layout` | 14,119 / 2,921 | 0 / 92 |
| Selected (requested 20,000 / 2,000) | 18,570 | 2,000 val subset; test v1 = 1,000 drawn from the rest |
| Labelled images with >= 1 pair (pairs) | 6,212 (44,485) | val 890 (6,853); test v1 339 (2,366) |
| Complete scenes (nothing dropped) | 1,718 | val 325 |

- **Correction to P4 (MEASURED arithmetic):** 35,610 - 18,570 = 17,040 = 14,119 + 2,921 exactly. The train pool ran dry because of `max_per_multiset` (10) and the layout dedup, not `n_train`. D8 relaxes both for the new images.
- `instance_count` mixes < 2 (rightly dropped) and > 6 qualifying instances; the split is unknown. `too_crowded` is checked first, so every > 6 reject has <= 12 annotations. The relations use only the top `n_big_items` = 4, so > 6 is not needed by the rules.
- Train, MEASURED (reported): 12,358 labelled images give no pair; 11,280 of them have relations; only 283 of them are complete; incomplete images drop a median of 6 detections beyond the 4 kept.

### Why labelled images give no pair (read in `qa.py`, `qa_answer.py`, `relations.py`, `assemble.py`)
- The `incomplete` flag drops nothing by itself. Two rules empty an image: (a) what_is_there, count and what_relation need `scene.complete`; (b) `where` and yes/no need the class name to be unique among **all** detections, dropped ones included (`scene_names` / `seen_total`; inference applies the same rule in `qa_answer._resolve`). Busy scenes with a repeated class give nothing. Rule (a) is kept as is.
- **Cache (CORRECTED 2026-12-21; the earlier text said no raw cache exists).** `meta/<id>.json` (spatial-vqa's own output) keeps used objects with box, depth and score, but dropped detections only as (uid, label, reason: `low_score` | `big_box` | `not_top_n`). **However**, a raw detection cache exists under the shared data root, written by spatial-captioning: `$SPATIAL_DATA_ROOT/work/raw/torchvision_maskrcnn_v2_hf_zoedepth_nyu_kitti/`, **21,570** per-image JSON files (= 18,570 train + 2,000 val + 1,000 test; MEASURED 2026-12-21). Three files read (first, middle, last) plus a scan of all 21,570: each has `raw_version` (1), `image_id`, `config_sha256` (the same single value in all 21,570), `width`, `height`, `depth_stats`, `objects[{uid,label,box,area,depth,score}]`, `image_bytes`. It holds **every** detection the detector returned at score >= 0.35 (smallest score found 0.3500042), minus only the labels `N/A`/`__background__`, before any rule, with box, mask area, depth and score. (a) Uniqueness floors anywhere in [0.35, 0.6), and "same class and overlapping the anchor", can therefore be derived from the raw records with **no GPU**. (b) R0 and R1 may use them. What the version/hash bind (read in spatial-captioning `data/assemble.py` `RawCache` and `cli.py` `_raw_config`): `raw_version` = the raw record format (`RAW_VERSION` 1); `config_sha256` = sha256 of the detector and depth settings only (detector name, score_threshold, mask_threshold, weights tag, resolved device; the whole depth block incl. revision and device; library versions), **nothing about relations or captions**. `RawCache.read` raises if either differs, and `check_image` raises if the image's byte size or header width/height changed. `uid` = position in the detector output (the same uid as in meta if the same detector run was used). No spatial-vqa code reads this cache yet (`spvqa` has no `raw_version` handling): a small reader must be written (R0). Not verified: that spatial-vqa's own `qa_*/meta` objects are identical to these raw records (the two repos ran detection separately; same models and threshold are expected, not checked), so the first R0 step compares them on a sample.
- `not_top_n` drops have score >= 0.6 and are confident same-class detections. Ignoring them would create real ambiguity ("the cup" with two cups visible), so they keep counting.

### Left/right: what "0 of 8,302 disagree" means
- It is a **self-consistency check, not independent truth**. The labels come from the same box-centre inequality (`directed_relations`: `ax > bx`, centre distance / widths > `overlap` 0.325, `dy` < `far` 3.2, |depth diff| < `depth_close` 3.8, both box edges shifted, and no left/right when contained, iom >= 0.8). Only a code bug could make them disagree. The only independent evidence is the 10-image hand check (one judge). The sentence "The labels are not the cause" in `results-2026-12-18.md` rests on this and should be reworded in R6.
- The model is at chance (MEASURED): yes_no left 0.47 / right 0.50 on test; mirroring changes 11-16% of answers; frozen, unfrozen and hflip runs all about 0.5. Above/below uses the same rule on the y axis with the same boxes and scores 0.96-0.99, so box or rule noise of that kind cannot explain 0.5 alone: it is a **modelling problem, not label noise** (inference from the numbers, not a test).
- **Would relaxing the rule be better than the other options?** As a fix for left/right accuracy, no (ESTIMATE). More labels of a skill the model shows no sign of learning after 4 attempts are unlikely to move chance, and looser labels are less certain (overlapping objects, perspective, depth ordering, detector box errors). As a **yield lever** it may help: more left/right relations, so more `where` and yes/no pairs and more images with pairs. It is cheap to measure: relations of used objects can be recomputed from meta (boxes and depths are stored), CPU only.
- The conservative rule stays the **evaluation definition** (D3). Test numbers are always also reported on a fixed old-rule test subset.

### Hypotheses about the model (NOT measured in this repo)
- Above/below/front at 0.95-0.99 may partly be class priors (sky above, floor below), not geometry.
- Supporting evidence from the sibling project (MEASURED there, read 2026-12-21 in spatial-captioning `docs/PRE_TRAINING_PROGRESS_HANDOVER.md`): its model has val micro relation F1 0.082 vs 0.240 for the class-pair prior baseline (B1, given the gold object list), and "loses to the class-pair prior on both splits" (val and test). Per axis there: left-right 269 correct / 295 flipped (at chance), above-below 273 / 71, behind-front 161 / 65. Two different models trained on labels from the same rules show the same pattern, which points at class habits in the labels plus missing localisation, not at one architecture. Still a hypothesis until the per-relation prior baseline (R0) is compared on the same pairs.
- Untested: the per-relation text-only baseline (R0), a vision-token position probe (P6), paired original+mirror batches (P6).

### Phases (R0-R6; cheapest first; they replace P4; P0-P3 unchanged)
The owner approves each phase before it starts (D14). Same skills and rules as above (`computer-vision` → `framing-and-data.md` for R0-R5). Each phase ends with `make lint`, `make test-unit`, `git diff --check`. No commits unless asked. GPU phases resume per image (`meta/<id>.json` is the done-marker).

**R0: annotation and meta diagnosis (CPU, under 1 h ESTIMATE).** Files: `analysis.py` (or a `subset` report option), tests, `docs/evaluation/recovery-diagnosis-<date>.md`.
- [ ] Split `instance_count` rejects into < 2 and 7..12 (histogram) for train and val.
- [ ] Dry-run add-on selection at `max_instances` 10 with D8 relaxations: eligible, added, remaining skips; `person` share. No image fetched.
- [ ] Yield per qualifying-instance count (2..6) on labelled train (`subset_train.json` `n_instances` x `meta_index.csv` `n_samples`), to extrapolate 7-10; images whose only blocker is a `low_score` same-class drop (from meta).
- [ ] Per-relation question-only / class-pair prior baseline on val, compared with the model on the same pairs (hypothesis check above).
- [ ] Raw-record reader (D17): read `$SPATIAL_DATA_ROOT/work/raw/<detector>_<depth>/<image_id>.json` read-only, check `raw_version` and the single `config_sha256`; compare its objects with `qa_*/meta` objects on a sample (uid, label, box, score) and report any mismatch before using it. From the raw records (no GPU): for each labelled image count same-class detections by score band ([0.35,0.45), [0.45,0.6), >= 0.6) and by overlap with the anchor, i.e. how many images the uniqueness floors 0.6 / 0.5 / 0.45 / 0.35 would admit.

**P1 (moved before R3 by D11): test v2.** As in P1 above, drawn under the old `max_instances` 6 filter, excluding the val subset and test v1; sha256 recorded before R3.

**R1: uniqueness relaxation, val only (CPU).** Files: `qa.py` (option `qa.unique_ignore: none | low_score`, default `none`; `QA_FORMAT_VERSION`), `qa_answer.py` (same helper), relabel from meta (P2's `relabel.py` if built), config, tests, DATA_CARD.
- [ ] `none` is byte-identical to golden `build_qa_v2.json`; router parity property test passes for both settings; `rules-check` parity 1.0 on relabelled val.
- [ ] Version (D7, D13): `QA_FORMAT_VERSION` "2" = uniqueness ignores `low_score` drops ("1" = current behaviour); if P2's canonical order is added later it takes the next number. Written into every record and the config hash; old `work/qa_*` untouched.
- [ ] `qa-stats` on relabelled val vs 890 images / 6,853 pairs (MEASURED baseline): images with pairs, pairs per type.
- [ ] Floors below 0.6 (from the raw records, no GPU; D5 as corrected) are evaluated here as extra variants of `qa.unique_ignore`, each with its own admitted count; the detector re-run (D19) is only needed if a variant needs something the raw records lack.
- [ ] Hand check (D18): 100 newly admitted where/yes-no questions on val, seeded sample; criterion "exactly one such object visible and the answer is right"; judged by the assistant (AI single judge, by eye, no inter-rater check; never ground truth), precision with Wilson CI. Pass at >= 0.9 (D5).

**R2: apply to train (CPU, minutes).** Relabel all of `qa_train` from meta into a new folder (D6); `qa-stats` before/after (6,212 images / 44,485 pairs MEASURED before). Acceptance: counts recorded; old folders' sha256 unchanged.

**R3: add-on selection (CPU, code).** Files: `subset.py`, `cli.py`, config, tests.
- [ ] `max_instances: 10` in config (D1); for the new images only, `max_per_multiset` and the layout dedup are fully OFF and the `person` class cap does not apply (D8, D16). Per D17 spatial-captioning builds the one shared selection file (`work/subset_train_mi10.json`, per its plan); this repo reads it and checks its sha256, and its own `select-subset --exclude-manifest` code must give the same result if both are built (to be agreed, see open items in the handover).
- [ ] `select-subset --exclude-manifest` (old train, val, test v1, test v2) with caps starting from the existing selection; `n_train` unbounded (as many as pass).
- [ ] Val slice of 7-10-object scenes (D19): 500 images, salt `val_mi10`, from val2014 minus all manifests, reported as its own slice. `person` share among added images: no cap; check the histogram after selection.
- [ ] `assert_disjoint` over all splits and the existing near-duplicate exclusion pass; seeded; sha256 recorded; class, relation-geometry and instance-count histograms before vs after (`split_report`).

**R4: fetch + label new images only (GPU, NEEDS-HARDWARE, no budget cap per D2; shared with spatial-captioning per D10).** About 2.8 s/image (MEASURED on 50; spatial-captioning reports about 2.5 images/s with the GPU free, not reconciled); about 15.6 h and about 3 GB fetch per 20k images (ESTIMATE); the count is known after R3. Pilot 200 images first: s/image, yield, GPU peak. **Run by spatial-captioning (D17)** from the venv that wrote the existing raw cache; one pass, only images not already in the raw cache (21,570 cached). spatial-vqa does not run its own detection: it builds meta and QA from the new raw records (D9 is not needed; no change to shared `scene_to_dict` / meta). Existing images keep their cached labels. Acceptance: pilot numbers recorded before the full run; disjointness re-checked on labelled ids; `outputs_sha256` recorded.

**R5: left/right relaxation experiment (CPU + hand check; D3, D13).** Experiment tag `lr-relax-1`. From meta on val, one knob at a time and then combined: `overlap` 0.325 → 0.2, `contain_iom` 0.8 → 0.9, `depth_close` 3.8 → 5.0. The both-edges condition stays (no shared-code change). Report left/right pairs gained per image and images gaining a pair; hand-check 100 seeded newly admitted pairs (D18: AI single judge, by eye, no inter-rater check), bar 0.9. No training labels change unless the owner approves after the report. Adopting it needs a new relations version in the shared `relations.py`, coordinated with spatial-captioning. The report states it is not a left/right accuracy fix.

**R6: retrain and compare on val (GPU, about 45 min per seed now, 1.5-2x or more with more data, ESTIMATE).** Same recipe: current labels vs R2 vs R2+R4 (and R5 if adopted). Val macro with CI and per type, on the new labels and on the fixed old-rule val rows; the 7-10-object val slice reported separately. Train class and relation histograms before/after. Old results are not comparable with retrained ones on a new label version. Final test only via P7 (test v2, once); test v1 never re-scored. Docs: DATA_CARD, results wording fix.

### Success
- Yield: train images with >= 1 pair above 6,212 and pairs above 44,485 (MEASURED baseline); the size of the gain is not estimated until R0/R1.
- Hand-check precision >= 0.9 for newly admitted questions (R1) and left/right pairs (R5), CI reported, labelled "AI single judge, by eye, no inter-rater check" (D18).
- No test leakage: disjointness passes, test manifest sha256 unchanged, test v1 not re-scored, test v2 drawn before R3.
- Val macro on the old-rule val rows not worse than the current label set by more than 0.02.

### Risks (update)
- Admitted ambiguity: a `low_score` same-class drop can be a real second object. Mitigation: R1 hand check and the 0.9 bar.
- Busier images (7-10 instances) and the `person` exemption shift the class and relation mix (more persons, more incomplete scenes) and may yield less than 33%. Mitigation: R0 extrapolation, R4 pilot, histograms; test v2 stays on the old filter.
- Version mixing: every record carries its version; one version per training set.
- Inference path: `qa_answer` must use the same uniqueness helper, or router parity breaks; parity test and review.
- Shared files and the shared labelling run with spatial-captioning (`relations.py`, the raw cache, the selection file, test v2): no shared code changes for D9 any more; both repos' tests must pass; R5 adoption needs coordination.
- Raw-cache reuse: the raw hash binds only detector/depth settings and library versions. The new pass must run from the same venv, or `RawCache.read` raises (stop; never delete the shared cache). spatial-vqa meta objects may differ from the raw records (unverified; R0 compares a sample). The shared raw records contain every detection >= 0.35 incl. tiny or odd boxes, so a low floor can admit false "second objects": that is what the 0.9 hand check is for.
- Single-judge hand checks (one AI judge, by eye, no inter-rater check) are biased and small; report them as such, never as ground truth.
- GPU time and disk scale with the number of added images (unknown until R3).

### Not verified (update)
That spatial-vqa meta objects equal the shared raw records; the < 2 vs > 6 split of `instance_count`; how many images D8 adds; yield of 7-10-instance images; the gain of R1 and R5; precision of newly admitted labels; 2.8 s/image at scale; fetch size. The reported 12,358 / 11,280 / 283 / median-6 figures were not re-checked here (18,570, 6,212, 44,485, 1,718 and the captioning prior numbers were).

### Still open (update)
All three earlier questions are decided (2026-12-21): val slice 500 images (D19), no `person` cap (D19), the detector re-run is decided after R1/R4 and may be unnecessary because floors down to 0.35 come from the raw records (D19, correction above). Remaining open items (not owner questions): agree between the repos who writes `work/subset_train_mi10.json` (D17: spatial-captioning) and that spatial-vqa's `select-subset` code, if built, gives an identical result; check that spatial-vqa meta objects match the raw records (R0).

On the owner's approval of each phase, the `mlforge:developer` agent builds it, starting with R0.
