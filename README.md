# spatial-vqa

- **Goal:** Find out if a small vision-language model can learn where objects are in a photo from rule-made labels.
- **What I did:** Built the labels, trained the model with three seeds and scored it once on a held-out test set.
- **Result:** 0.525 exact match, against 0.318 without seeing the image. Left and right stayed at chance.
- **Not included:** Human-checked labels, ONNX export.
- **Finished:** 26 December 2026

A fine-tuned vision-language model (BLIP) that answers questions about where objects are in a photo, such as "Is the
cup above the table?" or "How many chairs are there?". The repository covers the whole path: choosing images, making
labels, training, scoring, and a command that answers questions about your own image.

The labels come from rules, not people, so **every score here measures agreement with those rules, not real-world
accuracy**.

![Two bar charts. Test, macro exact match: most common answer per type 0.295, question text only 0.318, model 0.525. Validation, yes/no questions: the model beats the object-names-only baseline for above, below, behind and in front, and both are at chance for left and right.](docs/images/results.png)

## Main result

On a held-out test set of 823 labelled images and 5,907 question-answer pairs, scored once:

| | Macro exact match |
|---|---|
| **Model** (mean of three training seeds) | **0.525** (95% CI 0.508-0.541) |
| Baseline: question text only, no image | 0.318 |
| Baseline: most common answer per question type | 0.295 |

Exact match means the whole answer must equal the label. Macro is the mean over six question types.

**Does it use the image?** For four of the six relations, the evidence says yes. The baseline below knows how often each
pair of object classes had each relation in training, but never sees the image. These are **validation** results for
yes/no questions, from the first of the three seeds:

| Relation | Model | Class-pair baseline |
|---|---|---|
| above | 0.958 | 0.765 |
| below | 0.972 | 0.761 |
| behind | 0.924 | 0.701 |
| in front | 0.924 | 0.726 |
| left | 0.506 | 0.509 |
| right | 0.487 | 0.484 |

**Left and right are at chance**, on validation and on test. For those questions the `infer` command uses the labelling
rules instead of the model, and says so in its output.

Reports: [test results](docs/evaluation/results-2026-12-23.md) and
[validation by relation](docs/evaluation/recovery-diagnosis-2026-12-23.md).

## Run it

Install and run the fast tests. This needs no GPU and no data:

```bash
pip install -e ".[dev]"        # add ".[ml]" for making labels, training and inference
make lint test-unit
python -m spvqa info
```

Ask a question about an image. This needs the `ml` extra and a checkpoint you trained yourself, because the weights are
not distributed:

```bash
export SPATIAL_DATA_ROOT=...   # annotations/ images/ weights/ work/ live here, outside git
python -m spvqa infer --checkpoint <run>/checkpoint_best --image photo.jpg --question "Is the cup to the left of the bowl?"
```

The first output line is the answer. The second says where it came from (`source: rules | model | none`) and which
objects were used. `--json` prints everything, and `--route model` always asks the model.

To make the labels and train your own checkpoint, follow [docs/TRAINING.md](docs/TRAINING.md). The reported training run
took about 45 minutes on one RTX 3060 12 GB.

## How it works

1. **Labels.** A detector (Mask R-CNN) finds the objects in COCO photos and a depth model (ZoeDepth) estimates their
   distance. Hand-written rules turn boxes and depth into relations: left/right, above/below, in front/behind. Templates
   turn the relations into questions and answers. See the [data card](docs/DATA_CARD.md).
2. **Training.** `Salesforce/blip-vqa-base` with the vision encoder frozen, 5 epochs, on 44,485 pairs from 6,212 images.
   Validation has 6,853 pairs from 890 images.
3. **Scoring.** Every choice was made on validation. The test set was drawn before the last round of experiments and
   scored once, with intervals from resampling images. See the [evaluation guide](docs/EVAL.md).
4. **Answering.** `infer` sends left/right and `where` questions to the rules and everything else to the model. The rules
   refuse to answer rather than guess.

## Results in detail

Test set, exact match, mean of three seeds (0.524, 0.530 and 0.520):

| Question type | Exact match | Pairs |
|---|---|---|
| count_class ("How many cups are there?") | 0.790 | 793 |
| what_relation ("What is above the table?") | 0.743 | 536 |
| yes_no ("Is the cup above the table?") | 0.739 | 2,364 |
| count_total ("How many objects are there?") | 0.471 | 396 |
| what_is_there ("What is there?") | 0.284 | 396 |
| where ("Where is the cup?") | 0.122 | 1,422 |

An [earlier run](docs/evaluation/results-2026-12-18.md) scored 0.545 on a smaller test set of 339 images. The model did
not get worse: that same checkpoint scores 0.524 on the current, larger set.

**What was tried and rejected.** Four training runs aimed at left/right (unfrozen vision encoder, mirrored images, and
both) did not fix it. More training images, looser label rules, larger BLIP weights and other decoding settings did not
help either. The goal of 0.71 was not reached. The [decision log](docs/DECISIONS.md) lists each experiment, its outcome
and its report.

## Limits

- **The labels are often wrong.** In a check of 100 `where` and yes/no labels against the images, 60 passed strictly and
  72 leniently. Wrong object names from the detector were the main cause. One AI judge did this check, not a person
  ([report](docs/evaluation/labels-handcheck-current-2026-12-23.md)).
- **Left/right is not learned.** The rules that answer instead were right in 31 of 40 checked cases, also by one AI judge.
- **The evidence for image use is partial.** On "What is above the table?" questions, a class-pair baseline that is also
  given the object list comes close to the model or beats it for several relations.
- `where` and `what_is_there` need long answers to match word for word, so exact match is harsh there.
- `count_class` was only slightly above its majority baseline in the first run.
- Both test sets are used up. A new held-out number needs a new test set.
- `export-onnx` is a stub. The [roadmap](docs/ROADMAP.md) lists ideas that were not built.

## Repository layout

```
src/spvqa/data/         image selection, detector, depth, relation rules, question templates
src/spvqa/training/     training loop, loss, augmentation
src/spvqa/evaluation/   scoring, baselines, diagnostics, the rules/model router
configs/default.yaml    settings; the data root comes from SPATIAL_DATA_ROOT
docs/                   training guide, data card, model card, evaluation guide, decision log
docs/evaluation/        dated reports behind every number above
scripts/                image download, README chart, pre-publish scan
```

Nothing loads at import time, random steps are seeded, and data, runs and weights stay out of git.

## Relation to prior work

This is a personal project, not affiliated with or endorsed by any organisation.

This is an independent extension of the pipeline described in G. Papadopoulos, P. Drakoulis, A. Ntovas,
A. Doumanoglou and D. Zarpalas, "SADAMB: Advancing Spatially-Aware Vision-Language Modeling Through Datasets,
Metrics, and Benchmarks", *Computers* 2025, 14(10), 413, <https://doi.org/10.3390/computers14100413>. The relation
rules are re-implemented, and the detector and depth model differ, so results are not comparable with the paper's.

## Licences

- This repository: MIT (see `LICENSE`). It contains no COCO images or model weights.
- BLIP (`Salesforce/blip-vqa-base`): BSD-3-Clause per its model card. ZoeDepth (`Intel/zoedepth-nyu-kitti`): MIT per
  its model card.
- COCO: annotations CC BY 4.0. The COCO Consortium does not own the image copyrights; use of the images must follow
  the Flickr Terms of Use.
- torchvision: code BSD-3-Clause. Its README says pretrained weights may carry terms derived from their training data,
  and that checking permission for your use is your responsibility.

## Finished

Finished on 26 December 2026. No further work is planned.
Known limits: see [Limits](#limits).
