# Decision and experiment log

The reports in [evaluation/](evaluation/) and some code comments use short codes: R and P for experiments, D for
decisions. This page says what each one means and how it ended. All outcomes were judged on val, except the final test.

## Experiments

| Code | Question | Outcome |
|---|---|---|
| P0 | How much of the val error is only answer order? | 4 of 2,276 rows ([report](evaluation/headroom-val-2026-12-22.md)) |
| P1 | Draw a new test split (v2) before further model work | 2,500 images drawn ([record](evaluation/test-v2-preregistration.md)) |
| P2 | Put list answers in a fixed order | dropped: order-only share 0.0018, gate 0.05 |
| P5 | Use the larger BLIP weights | nothing to test: shared weights are identical to the base model |
| P6 | Do the vision features carry left/right order? | no evidence beyond box position ([probe](evaluation/probe-lr-2026-12-23.md)); paired mirror training not run |
| P7 | Three seeds, one test scoring | macro exact match 0.525 on test v2 ([results](evaluation/results-2026-12-23.md)) |
| R0 | Why do most labelled images give no question? | [diagnosis](evaluation/recovery-diagnosis-2026-12-23.md) |
| R1 | Ignore low-score detections when checking that a class name is unique | rejected: hand check 51/100, bar 0.9 ([report](evaluation/uniqueness-r1-handcheck-2026-12-23.md)) |
| R2 | Relabel the training images with R1 | not applied, because R1 was rejected |
| R3 | Select extra training images | 19,316 selected ([report](evaluation/addon-selection-r3-2026-12-23.md)) |
| R4 | Fetch and label the extra images | done; used only by R6 |
| R5 | Loosen the left/right rule to get more labels | not adopted: hand check 81/100, bar 0.9 ([report](evaluation/lr-relax-r5-handcheck-2026-12-23.md)) |
| R6 | Train with the extra images | not adopted: val macro 0.482 against 0.509 ([report](evaluation/addon-training-r6-2026-12-23.md)) |

P3 and P4 were replaced by R2 to R6. Before these, three changes were tried against left/right on 2026-12-18
(unfrozen vision encoder, flip augmentation, both). None worked, so `infer` answers left/right questions with the rules
([results](evaluation/results-2026-12-18.md), [router check](evaluation/leftright-router.md)).

## Decisions

| Code | Decision |
|---|---|
| D1 | Extra training images may have up to 10 qualifying objects. The main val set and test v2 stay at 6. |
| D3 | The looser left/right rule (R5) is an experiment about label yield. The conservative rule defines the test labels. |
| D5 | A hand check must reach a precision of 0.9 before a label change is adopted. |
| D7 | Question-format changes get their own version (`QA_FORMAT_VERSION`). The relation rules keep `RULES_VERSION` 2. |
| D8 | The existing training selection stays fixed and new images are added to it. |
| D10, D17 | One detector and depth pass serves both repositories. spatial-captioning runs it and spatial-vqa reads its raw records. |
| D11 | Test v2 is drawn before the extra images are selected, so that they can exclude it. |
| D13 | The thresholds tried in R5 are recorded in its report. |
| D15 | Test v2 is one manifest of 2,500 images, shared by both repositories. |
| D16 | For the extra images, the cap per class combination and the layout duplicate filter are off. |
| D18 | One AI judge does the hand checks, by eye, with no second judge. They are never presented as ground truth. |
| D19 | A separate val slice holds 500 images with 7 to 10 objects. There is no cap on images with people. |
