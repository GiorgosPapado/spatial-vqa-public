# spatial-vqa

Status: research code; model weights are not distributed. Spatial visual question answering (BLIP VQA base) trained on **rule-based labels, not ground truth**.
All scores below are agreement with those rule labels, not real-world accuracy.

Labels come from a COCO instance-segmentation detector plus a monocular depth estimate plus hand-written
relation rules (left/right, above/below, front/behind). Any metric measures agreement with those rules,
not real-world correctness.

## Relation to prior work

This is an independent extension of the pipeline described in G. Papadopoulos, P. Drakoulis, A. Ntovas,
A. Doumanoglou and D. Zarpalas, "SADAMB: Advancing Spatially-Aware Vision-Language Modeling Through Datasets,
Metrics, and Benchmarks", *Computers* 2025, 14(10), 413, <https://doi.org/10.3390/computers14100413>. The relation
rules are re-implemented, and the detector and depth model differ, so results are not comparable with the paper's.

Personal project, not affiliated with or endorsed by CERTH. It re-implements ideas from our published paper.

## Results (2026-12-23, test v2)

The same recipe as below, scored once on a new, larger test sample (823 images with labels, 5,907 pairs), mean of three training seeds: **macro EM 0.525** (95% CI 0.508-0.541) against rule labels. The question-only baseline is 0.318. The difference from 0.545 below comes from the test sample, not from a model change: the same checkpoint scores 0.524 here. Details: `docs/evaluation/results-2026-12-23.md`.

### The three trained checkpoints

One recipe, three training seeds, all scored once on test v2 with greedy decoding. They are not distributed with this repository.

| Seed | macro EM | 95% CI |
|---|---|---|
| 42 | 0.524 | 0.507-0.541 |
| 43 | 0.530 | 0.512-0.547 |
| 44 | 0.520 | 0.501-0.537 |

| Question type | exact match (mean of seeds) |
|---|---|
| count_class | 0.79 |
| what_relation | 0.74 |
| yes_no | 0.74 |
| count_total | 0.47 |
| what_is_there | 0.28 |
| where | 0.12 |

What they cannot do: tell left from right. Yes/no questions about left or right score 0.51 and 0.50, which is chance, and `where` answers involving left or right are almost never matched. All numbers are agreement with rule labels that a hand check found often wrong (60 of 100 `where` / yes-no labels passed strictly), so they are not real-world accuracy.

## Results (2026-12-18, test v1)

Model: `Salesforce/blip-vqa-base`, vision encoder frozen, fp16, 5 epochs, one RTX 3060 12 GB (about 45 min of training).
Data: COCO images; 44,485 train / 6,853 val / 2,366 test question-answer pairs (6,212 / 890 / 339 images).
Metric: exact match (EM) against the rule labels; macro = mean over six question types. The test set was scored once.

| | Macro EM | 95% CI (bootstrap over images) |
|---|---|---|
| Test (339 images, 2,366 pairs) | **0.545** | 0.520-0.573 |
| Val (890 images, 6,853 pairs) | 0.509 | 0.489-0.527 |
| Baseline: majority answer per question type (test) | 0.279 | |
| Baseline: question text only, no image (test) | 0.301 | |

| Question type (test) | EM | Pairs |
|---|---|---|
| count_class ("How many cups?") | 0.84 | 298 |
| count_total | 0.53 | 158 |
| what_is_there | 0.32 | 158 |
| what_relation | 0.76 | 213 |
| where | 0.10 | 575 |
| yes_no | 0.73 | 964 |

Yes/no by relation (test): above 0.96, below 0.99, in front 0.95, behind 0.89, **left 0.47, right 0.50**.

Known limits:
- **Left/right is at chance.** Four training attempts (unfrozen vision, horizontal-flip augmentation, both) did not fix it, so `infer` sends left/right and `where` questions to the rule pipeline (detector + depth + rules) instead of the model (`--route auto`, default). A hand check of 40 of those rule answers on val images found 31 correct, 6 detector errors, 3 unclear, 0 rule errors (one AI judge, small sample).
- `where` and `what_is_there` need word-for-word compound answers, so exact match is harsh there. `count_class` is only slightly above its majority baseline.
- Test mix differs from val (more count and what_is_there questions), so test and val macro are not directly comparable.
- No comparison with published work yet: the related SADAMB dataset paper reports captioning, not VQA, scores.

Details: `docs/evaluation/results-2026-12-18.md`, `docs/evaluation/leftright-router.md`, `docs/MODEL_CARD.md`.

## Next steps

See [docs/ROADMAP.md](docs/ROADMAP.md).

## Quick start

```bash
pip install -e ".[dev]"        # add ".[ml]" for data assembly, training and inference
export SPATIAL_DATA_ROOT=...   # annotations/ images/ weights/ work/ live here, outside git
make lint test-unit
python -m spvqa info
```

Pipeline commands (see `docs/TRAINING_HANDOVER.md` for the full flow and flags):

```bash
python -m spvqa select-subset                      # train/val image lists from COCO annotations
python -m spvqa select-test --out "$SPATIAL_DATA_ROOT/splits/test_val2014.json"
python scripts/fetch_images.py --root "$SPATIAL_DATA_ROOT"   # https, verified, sha256 manifest per split folder
python -m spvqa prepare-data --images ... --subset ... --split train --out ...   # resumable
python -m spvqa qa-stats --data ...
python -m spvqa train --data ... --images ... --val-data ... --val-images ... --out ...
python -m spvqa evaluate --checkpoint ... --data ... --images ... --out ...
python -m spvqa infer --checkpoint ... --image ... --question "Is the cup to the left of the bowl?"
python -m spvqa infer --checkpoint ... --image ... --question "Where is the cup?" --json
python -m spvqa rules-check --data ... --test-manifest ... --out ...   # val only: rules vs stored labels
```

`infer` is hybrid: left/right questions (template wording) and `where` questions are answered by the rule pipeline
that made the labels (detector + depth + rules), everything else by BLIP. Line 1 is the answer, line 2 says
`source: rules | model | none` and the objects used; `--json` prints the full result (source, evidence, provenance);
`--route model` gives the old BLIP-only behaviour. Rule answers can be wrong when the detector is wrong, and the
rules may refuse (`cannot_answer`) instead of guessing. See `docs/EVAL.md`.

`export-onnx` is still a stub that raises `NotImplementedError`. For the training PC install with
`pip install -c constraints/ml-cu126.txt -e ".[dev,ml]" --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple`.

## Structure

```
src/spvqa/   config.py constants.py log_setup.py lineage.py cli.py
src/spvqa/data/detect.py   Detector interface (default: torchvision Mask R-CNN v2)
configs/default.yaml       tunables; data_root from env SPATIAL_DATA_ROOT
docs/                      MODEL_CARD.md DATA_CARD.md EVAL.md
scripts/prepublish_check.py  scan for secrets, personal paths, attribution, large blobs
```

## Licences

- This repository: MIT (see `LICENSE`). It contains no images or model weights.
- BLIP (`Salesforce/blip-vqa-base`): BSD-3-Clause per its model card. ZoeDepth (`Intel/zoedepth-nyu-kitti`): MIT per
  its model card.
- COCO: annotations CC BY 4.0. The COCO Consortium does not own the image copyrights; use of the images must follow
  the Flickr Terms of Use.
- torchvision: code BSD-3-Clause. Its README says pretrained weights may carry terms derived from their training data,
  and that checking permission for your use is your responsibility.

## Conventions

No paths, secrets or work at import time. Seeded steps. Data, runs and weights stay out of git.
Anything not run is reported as not run.
