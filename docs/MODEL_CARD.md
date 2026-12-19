# Model card: spatial-vqa

Status: one model trained and evaluated (`docs/evaluation/results-2026-12-18.md`); weights are not distributed.

- Task: spatial visual question answering. Architecture: BLIP VQA base (`Salesforce/blip-vqa-base`), pinned to the Hugging Face commit in `configs/default.yaml` `model.revision`; depth labels from `Intel/zoedepth-nyu-kitti` at `depth.revision`. Python packages: exact pins in `pyproject.toml` (`ml` extra) and `constraints/ml-cu126.txt`.
- Training data: rule-based labels (see DATA_CARD.md), not ground truth. Optional horizontal-flip augmentation
  (`train.augment.hflip_p`, off by default): mirrored images with left/right swapped in the text; the label of a
  mirrored image is "the original label, mirrored" and depth is not recomputed (DATA_CARD.md). Motivation: the `full`
  run (no flip) is at chance on left/right (yes/no 0.51/0.49, where 0.00); whether the flip fixes this is not yet
  measured. A model trained with the flip is a different model: its config hashes differ and it is judged on val
  against `full` (see docs/plans/flip-augmentation.md).
- Known limitation, left/right: the chosen model (`runs/full/checkpoint_best`) is at chance on left/right (test yes/no
  left 0.47, right 0.50; `where` left/right 0.00; three fix attempts failed, `docs/evaluation/results-2026-12-18.md`).
  Workaround: `infer` is hybrid. Left/right questions in template form and all `where` questions are answered by the
  rule pipeline that produced the labels (detector + depth + `qa` rules), not by BLIP; the rest still goes to BLIP.
  Every answer reports its source (`rules`/`model`/`none`). The rule route is a workaround outside the model: the
  model itself is unchanged and `--route model` shows its own (chance-level) behaviour.
- Rule answers inherit the detector's and depth model's errors (wrong class, duplicated objects, missed objects, bad
  depth). They are "what the rules say", not real-world truth, and the rules refuse (`cannot_answer`:
  `not_detected`, `ambiguous`, `dropped:*`, `no_relation_found`, ...) instead of guessing. Left/right questions in free
  wording (or non-English) are refused, never sent to the model, which would be at chance. The words "left"/"right" in
  other senses (for example "right now") are refused too. A 40-answer hand check (one AI judge, val
  images) found 31 correct, 6 detector errors (a queried box was not the named object), 3 unclear and 0 rule
  errors; small sample, see `docs/evaluation/leftright-router.md`.
- Intended use: research on visual question answering over rule-derived spatial relations.
- Out of scope: any real-world spatial reasoning guarantee.
- Base-model licences: BLIP: BSD-3-Clause per its model card.
- Metrics: agreement with rule labels only, see `docs/evaluation/results-2026-12-18.md`. No real-world accuracy claims.
- Limitations and biases: labels are detector and depth-model output; left/right is at chance (above); biases not analysed.
