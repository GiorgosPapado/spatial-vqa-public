# Left/right router: rules-check on val (2026-12-18)

Plan: `docs/plans/leftright-router.md`, Phase 3. Everything below is **agreement with rule labels, not accuracy**: the
rule answers and the labels come from the same rules (`RULES_VERSION` "2") over the same stored scenes.

## What was run

`python -m spvqa rules-check --data C:/data/spatial/work/qa_val --test-manifest C:/data/spatial/splits/test_val2014.json --out C:/data/spatial/runs/rules_check`
CPU, no models, val split only (890 images, 6,853 rows; labels all `rule_version` 2). Output:
`C:/data/spatial/runs/rules_check/rules_check.json` (not committed). `pipeline_config_sha256`
`6088d3139495f4b07a021f78f2f18a126a4a2a23197d0cd8d7110b3b6ac36935`, `rules_route` `leftright`.

## Route counts by question type (`--route auto`, `leftright`)

| type | rules | model |
|---|---|---|
| where | 2,010 | 0 |
| yes_no | 1,395 | 1,765 |
| what_relation | 234 | 298 |
| count_class | 0 | 619 |
| count_total | 0 | 266 |
| what_is_there | 0 | 266 |

## Parity (implementation check, tautological)

3,639 rule-routed rows, 3,639 equal to the stored label, 0 missing meta files: **parity 1.0**. This shows the
inference code matches the label rules on the real val scenes. It says nothing about whether an answer is true of the
image.

## Rounding sensitivity

Relations recomputed from the rounded stored boxes and depths differ from the stored relations in 2 of 890 scenes
(4 of 8,644 stored relations).

## Coverage of left/right yes/no questions

38,904 questions: every ordered pair of different detected classes (dropped detections included) of each of the 890
val scenes, both left and right.

| outcome | count | share |
|---|---|---|
| answered (Yes or No) | 3,688 | 0.095 |
| no_relation_found | 3,836 | 0.099 |
| ambiguous | 13,602 | 0.350 |
| dropped | 17,778 | 0.457 |
| not_detected | 0 | 0.000 |

So the rules answer about one left/right question in ten about the objects detected in a scene, because most pairs involve a class
that was seen more than once or was dropped (`low_score`/`big_box`/`not_top_n`). The pairs are not weighted by how likely a
user is to ask them; this is not the share for questions a user would ask. `not_detected` is 0 by construction here
(only detected classes are paired); it occurs at inference for a class that is absent.

## Inference timing and memory (2026-12-18, RTX 3060, `runs/full/checkpoint_best`)

Small smoke measurement, not a benchmark: 5 val images (first 5 distinct images with a left/right yes/no question), one question each, one process with all backends kept loaded, routes run in the order model, rules, auto.

| | GPU (cuda) | CPU |
|---|---|---|
| model route, first call (BLIP load) | 16.3 s | 4.7 s |
| model route, later calls | 0.07-0.09 s | 0.40-0.42 s |
| rules route, first call (detector + depth load) | 2.8 s | 5.3 s |
| rules route, later calls | 0.31-0.57 s | 3.5-5.3 s |
| auto route (left/right goes to rules) | 0.30-0.54 s | 3.4-5.4 s |
| peak GPU memory, detector + depth + BLIP | 3,699 MiB allocated, 4,270 MiB reserved | n/a |

- All 15 auto/rules answers came from `source: rules`; the rules answers equalled the stored label on 5 of 5 images on both devices (CPU and GPU agree here). The model route matched the label on 4 of 5.
- Peak memory is from `torch.cuda.max_memory_allocated` in the one process; the first-call times include one-off weight loading and cuDNN warm-up.
- This is 5 questions, not the 200-image re-detection agreement.

## Hand check of 40 rule-route left/right answers (2026-12-18, val)

Judge: Claude (an AI model), looking at the images with the two queried boxes drawn on them. It is not the owner, and the images were viewed downscaled, so treat this as a first pass; the owner may want to re-judge the 9 flagged items. Method: 40 distinct val images drawn with seed 11 from images that have a left/right yes/no label, excluding the 10 images of the earlier label check; one question per image; answered by the full pipeline (Mask R-CNN + ZoeDepth + rules, RTX 3060, `--route rules`), not from stored meta. Judged against the image: were both boxes the named objects, and is the answer true?

| Verdict | n | Items |
|---|---|---|
| Correct (objects right, answer true) | 31 | 1, 2, 4, 5, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 20, 22, 23, 24, 25, 26, 27, 28, 29, 32, 33, 34, 35, 37, 38, 39 |
| Detector error (a queried box is not the named object) | 6 | 3 (bowl = a small bottle-like object), 6 ("knife" = table strip), 19 ("elephant" = a rock), 30 ("clock" = a chair), 36 ("sandwich" = a peeled fruit), 40 ("toilet" = an owl figure) |
| Unclear | 3 | 12 (dark "couch" at the edge), 21 ("car" = a sliver at the edge), 31 ("person" = a toy figure) |
| Rule error (objects right, geometry rule gives a wrong answer) | 0 | |

- Correct: 31/40 = 0.78 (Wilson 95% CI about 0.63-0.88); if the unclear items are counted as correct, 34/40 = 0.85. Detector errors: 6/40 = 0.15. Four of the six detector-error answers (3, 19, 36, 40) still happened to be consistent with the boxes; the answer is then "true" only about objects that are not what the question names.
- Agreement with labels: all 40 re-detected answers equal the stored label (40/40), so the pipeline reproduced the labels on this GPU. That is reproducibility, not accuracy.
- Reading: where the detector finds the right objects, the left/right rule was right every time (31/31 plus the unclear ones). The errors are the detector's. Small sample, one judge, rare classes (potted plant, handbag, clock) over-represented relative to people; do not quote 0.78 as the accuracy of the model on arbitrary questions.
- Per-image boxes and results: scratchpad `hc40/results.json` (not in the repo).

## NOT RUN

- Re-detection agreement on 200 seeded val images with the real detector and depth: not run (only the 5-image smoke above).
- Routed-to-model answers byte-equal to `evaluate`'s `predictions_val.jsonl` on real data: not run.
- An owner (human) re-judgement of the 40-answer hand check: the check above was judged by Claude only.
- The test split and `runs/full` were not touched.
