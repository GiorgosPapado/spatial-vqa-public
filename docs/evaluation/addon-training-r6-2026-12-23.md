# R6: training on the original images plus the add-on (val only, 2026-12-23)

**Decision: the add-on is not adopted.** Val macro exact match fell from 0.509 to 0.482. Later phases train on the
original data.

## Setup

One seed (42). Same recipe as `runs/full` (`optimized`, frozen vision encoder, fp16, 5 epochs, 4 images per optimizer
step), label format "1". `runs/r6_addon_s42` adds `qa_train_mi10_add` with near-duplicate list
`spvqa_near_dup_train_addon.json`.

| | `full` | `r6_addon_s42` |
|---|---|---|
| Training images with pairs | 6,212 | 12,398 |
| QA pairs | 44,485 | 88,290 |
| Best epoch (by val macro) | 4 | 1 |

## Result (`evaluate`, best checkpoint of each; image-bootstrap 95% CI)

| Set | pairs | `full` | with add-on |
|---|---|---|---|
| Val, macro over 6 types | 6,853 | 0.509 (0.489-0.527) | 0.482 (0.463-0.500) |
| Busy-scene slice `qa_val_mi10` (where, yes_no only) | 360 | 0.536 (0.483-0.598) | 0.481 (0.437-0.530) |

The intervals are not paired differences.

| Val type | pairs | `full` | with add-on |
|---|---|---|---|
| count_class | 619 | 0.822 | 0.855 |
| count_total | 266 | 0.496 | 0.462 |
| what_is_there | 266 | 0.162 | 0.109 |
| what_relation | 532 | 0.716 | 0.647 |
| where | 2,010 | 0.105 | 0.069 |
| yes_no | 3,160 | 0.750 | 0.753 |

## What was observed

- Teacher-forced val loss is **lower** with the add-on (best 0.348 against 0.387) while exact match is lower.
- Generated list answers are shorter. `what_is_there` averages 1.05 items with the add-on, 1.78 for `full`, 2.33 in
  the labels. `where` averages 1.00 and 1.09 clauses against 1.83.
- The add-on changes the training mix: its `what_is_there` lists are shorter (1.85 items against 2.31) and more
  numerous (3,895 against 1,435).

Likely explanation, **not tested**: the shorter lists and the flatter choice between ending and continuing make greedy
decoding stop early. Untested ideas: a decoding change chosen on val, or a different `qa_mix` for the add-on.

## Limits

One seed per arm (the plan treats differences under 0.02 as noise; this one is 0.026). The busy-scene slice has 57
images. Labels are detector-generated; see `labels-handcheck-current-2026-12-23.md`.
