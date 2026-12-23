# Stronger detector on the 100 hand-check questions (2026-12-23)

**Val only. One AI judge, by eye, no inter-rater check. Not ground truth.**

**Result: neither a stronger detector nor COCO's human annotations clearly makes the labels more often right.** The annotations give 1.5 times the where / yes_no labels, the only kind judged (see "Fresh sample"). Agreement between two detectors looks usable as a filter, not yet confirmed on a fresh sample.

## Setup

The 100 `where` / yes-no questions of `labels-handcheck-current-2026-12-23.md`, answered again with `facebook/mask2former-swin-large-coco-instance` at 800 px short edge. Depth model, relation rules, thresholds and answering rules are unchanged. Script: `scripts/detector_check.py`.

Control: the current detector (torchvision Mask R-CNN v2) through the same script reproduces all 100 stored answers.

## Coverage

| Mask2Former | Questions |
|---|---|
| answers | 60 (48 with the same answer, 12 different) |
| cannot answer | 40 (not detected 15, ambiguous 12, low score 8, not in top n 4, no relation 1) |

At the checkpoint's own 384 px input it answers 57.

## Blind re-judging of the 60 shared questions

Both detectors' images were shuffled, with no detector name or score, and judged together.

| Questions both answer (60) | strict | lenient |
|---|---|---|
| Mask R-CNN v2 | 41 (0.68) | 55 (0.92) |
| Mask2Former | 44 (0.73) | 57 (0.95) |

Strict: 3 questions fixed, none broken. Lenient: 3 fixed, 1 broken. Strict counts borderline class names and doubtful cases as fails.

**The difference is within the judge's own variation:** the same Mask R-CNN answers on these 60 had 47 passes in the earlier check and 41 here.

## The 40 questions Mask2Former cannot answer

In the earlier (not blind) check, 27 of them had failed and 13 had passed. So a second detector's silence is a useful warning sign.

| Filter: both detectors give the same answer | |
|---|---|
| Questions kept | 48 of 100 |
| Pass, blind re-judging (strict / lenient) | 37 / 46 of 48 (0.77 / 0.96) |
| Pass, earlier check (strict) | 41 of 48 |
| Passing questions lost, earlier check | 19 of 60 |

## COCO's human annotations instead of a detector

The same 100 questions with `instances_val2014.json` in place of the detector (`--detector coco`, score 1.0; depth and rules unchanged). A crowd region makes its class non-unique (the val subset has none; with crowds, count answers would be wrong).

It answers 68 of 100 (55 with the same answer as now, 13 different). The 68 annotation images were judged blind in a second round; for the current detector, 57 of the 68 verdicts are carried over from the first round and 11 were judged in the second:

| Same 68 questions | pass, strict | pass, lenient | clearly wrong |
|---|---|---|---|
| Mask R-CNN v2 (mostly first round) | 44 (0.65) | 63 (0.93) | 5 |
| COCO annotations (second round) | 49 (0.72) | 66 (0.97) | 2 |

**This is not evidence of a gain.** The two rows come mostly from different rounds, and the judge moves between rounds (47 against 41 passes on identical answers above). On the 11 questions judged side by side the two score the same (4 passes, 7 doubtful). The 17 doubtful cases for the annotations are mostly naming (a bun as "donut", a colander as "bowl"), which COCO's own annotators chose.

Of the 32 questions the annotations cannot answer, 7 had passed the earlier check and 25 had failed.

These questions were drawn from detector labels, so this was **not** a precision estimate for labels built from annotations. The fresh sample below is, and it does not repeat the gain.

## Fresh sample: labels built from the annotations

`scripts/coco_labels.py` built labels for the same 2,000 val images from the annotations (same depth model, rules and question generation).

| 2,000 val images | current labels | annotation labels |
|---|---|---|
| Images with at least one pair | 890 | 1,449 |
| Question-answer pairs | 6,853 | 14,943 |
| where + yes_no pairs | 5,170 | 7,654 |

Then 100 where / yes_no questions were drawn at random from each set (seed `42:fresh:<set>`, images of the earlier hand check excluded), mixed, drawn in the same style and judged without knowing the set. The verdicts were written down before the key was read.

| Fresh 100 each | current | annotations |
|---|---|---|
| Pass, strict (95% Wilson interval) | 56 (0.46-0.65) | 54 (0.44-0.63) |
| Pass, borderline allowed | 86 (0.78-0.91) | 88 (0.80-0.93) |
| Clearly wrong | 14 | 12 |
| where, strict | 15 of 31 | 18 of 41 |
| yes_no, strict | 41 of 69 | 36 of 59 |

**No measurable difference in how often a label is right.** The gain is coverage: 1.6 times the images and 1.5 times the where / yes_no pairs. All pairs grow 2.2 times, but 5,606 of the 8,090 added pairs are types nobody judged.

Compare only within this round. The same judge passed 72 of the current labels with borderline cases allowed in the first hand check and 86 here: the line between doubtful and wrong moved.

Not checked: count, what_is_there and yes_no_exist questions (annotators do not outline every instance, so these may be worse). Also open: `infer` would still use a detector while the training labels would not.

## Limits

- These 100 questions were drawn from the current detector's labels. They cannot show what Mask2Former would get right that the current detector never asked, so this is not a precision estimate for Mask2Former labels.
- The filter was noticed on this sample. Confirm it on new questions before relabelling.
- COCO-trained detectors have probably seen many of these val2014 images in training, both of them.
- Counts and `what_is_there` were not checked.
- Mask2Former scores are on a different scale from Mask R-CNN's; the thresholds (0.35 / 0.6) were not retuned.
- The library's instance post-processing was not used: it paints all masks into one map, so later objects erase earlier ones, and it assumes a square input. A first run with it gave 46-47 answers and was discarded.

Outputs: `$SPATIAL_DATA_ROOT/work/detector_check_maskrcnn`, `detector_check_v2_800`, `detector_check_blind` (sheets, key, `verdicts.csv`), `detector_check_coco`, `detector_check_blind_coco`, `qa_val_coco`, `handcheck_coco_labels_v1` (fresh sample: sheets, key, verdicts, sampling and scoring scripts, which are not in the repo). The Mask2Former runs did not record a checkpoint revision; the only local snapshot is `d8f2bced294e26108e73d48bb7a7094c9bc7c71d`.
