# Roadmap

Planned work, not results. Nothing here has been run unless the README says so.

## Where things stand

Test v2 macro exact match is 0.525, against 0.318 for question text alone. Left/right is at chance after four more
training runs, `where` scores 0.12 and `what_is_there` 0.28. Both test splits have been used, so judge every change
below on val, and draw a new test split before reporting a new held-out number.

## Next step: overfit test for left/right

Question: can the model learn left/right from a few hundred images at all? Needs a GPU. Not run yet.

1. Label about 300 train images into a new folder: `python -m spvqa prepare-data --images <train images> --split train --limit 300 --out <data root>/work/overfit_train`.
2. Train on them: `python -m spvqa train --data <data root>/work/overfit_train --images <train images> --out runs/overfit --set epochs=40` (a starting value, untuned).
3. Score the **training** questions. `evaluate` refuses train data, so this needs a short script around the answer generation and metrics in `src/spvqa/evaluation/`.
4. Read exact match for left and right questions on those images:
   - High: the pipeline can carry the signal. Work on generalisation.
   - Low while other relations are high: repeat with `--set freeze_vision=false`, then try position information as input.
   - All low: suspect a bug in the targets, training or decoding. Fix that first.

## 1. Left/right

- Train on each image together with its mirrored copy. Mirroring alone changes only 11-16% of the left/right answers
  today, where about 100% is right.
- Check whether the model attends to the two named objects.
- Try an input that carries position: detected boxes, coordinate channels or region features. Report it as a
  separate system, since it sees part of what made the labels.
- Keep the hybrid rule route as the default until a model beats it on a hand-checked set.

## 2. Compound answers (`where`, `what_is_there`)

- Split compound questions into several single-fact questions and compare.

## 3. Labels and evaluation

- Have a person re-judge the 40-answer hand check, then grow it into a hand-labelled set.
- Re-tune the thresholds for this detector and depth model against that set.
- Compare against an off-the-shelf vision-language model on the same val questions.

## 4. Make it usable for yourself

- A small local demo: pick a photo, ask a question, see the answer, its source and the objects used.
- Implement `export-onnx` and check that CPU output matches PyTorch.
- Try your own photos. COCO-trained parts may do worse on them, so hand-check before relying on the output.

## 5. Release the labels

- Publish the question-answer labels as a dataset. Steps: [DATASET_RELEASE.md](DATASET_RELEASE.md).

Check the model and data terms in the README before sharing weights or using this commercially.
