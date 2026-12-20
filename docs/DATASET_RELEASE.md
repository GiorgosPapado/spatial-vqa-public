# Releasing the labels as a dataset

Steps to publish the question-answer labels made by this repository. Nothing has been released yet.

Working title: **Spatial Relations QA for COCO**. It is an independent dataset, not SADAMB, and must not use that name.

## What is in it

| Split | Images | Question-answer pairs |
|---|---|---|
| train | 6,212 | 44,485 |
| val | 890 | 6,853 |
| test | 339 | 2,366 |

Labels only. No COCO photos, no model weights, no depth maps.

## 1. Rights (do this first; stop if it fails)

- [ ] List what was carried over from the original pipeline: question templates (`src/spvqa/data/qa.py`), relation rules
      and thresholds (`src/spvqa/data/relations.py`, `docs/DATA_CARD.md`).
- [ ] Get written confirmation from the rights holder of that pipeline that labels made this way may be released, or
      replace the carried-over parts with your own and generate the labels again.
- [ ] Confirm that no file, label or caption from the original dataset is included.
- [ ] Re-read the terms of the COCO annotations, detector weights and depth model (`docs/DATA_CARD.md`).

## 2. Prepare the files

- [ ] Find the `prepare-data` output folder of each split used for the 2026-12-18 results. It is not in git.
- [ ] Copy only `qa.jsonl` from each, as `train.jsonl`, `val.jsonl` and `test.jsonl`.
- [ ] Check that the counts match the table above and that no image is in two splits.
- [ ] Check that every record has `rule_version` 2 and an `image_id` that resolves to a COCO 2014 image.
- [ ] Search the files for local paths, names and email addresses.
- [ ] Add `SHA256SUMS`, the commit of this repository and the config used.

## 3. Check quality

- [ ] Run `python -m spvqa qa-stats --data <folder>` for each split and keep the output for the dataset card.
- [ ] Have a person check at least 100 random answers against the images. Report the error rate by question type.
      The existing checks are small (see `docs/DATA_CARD.md`).

## 4. Write the dataset card

- [ ] First line: labels come from a detector, a depth model and rules. They are **not human ground truth**.
- [ ] Fields, splits, counts, question types, and the image licence note.
- [ ] Known errors: wrong detector classes, estimated depth, counts limited to detected objects.
- [ ] Results and baselines from the README, including left/right at chance.
- [ ] Credit: cite COCO and the SADAMB paper (<https://doi.org/10.3390/computers14100413>), and state what differs.
- [ ] Licence: CC BY 4.0 for the labels, if step 1 allows it. State that it does not cover the images.

## 5. Publish

- [ ] Zenodo: new upload, type Dataset, version 1.0.0. Use the sandbox first. A published record cannot be freely
      deleted, so check the files and the author list before pressing Publish.
- [ ] Open the DOI in a private browser window and download the files once.
- [ ] Optional: the same files on Hugging Face, with the DOI in the card.

## 6. Afterwards

- [ ] Add the DOI and a citation entry to the README.
- [ ] Link the dataset from the website and the GitHub profile.
