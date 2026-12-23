# Hand check of the current val labels, format "1" (2026-12-23)

**AI single judge, by eye, no inter-rater check.** Not ground truth. The judge saw the detector boxes and names.

100 seeded `where` / yes-no questions from all 5,170 such records in `qa_val`. A row passes when exactly one object of
each named class is visible and the answer is right.

| Reading | pass | precision | 95% Wilson CI |
|---|---|---|---|
| Strict (doubtful rows fail) | 60/100 | 0.60 | 0.50-0.69 |
| Lenient (borderline class names pass) | 72/100 | 0.72 | 0.63-0.80 |

| Failure reason | rows |
|---|---|
| Detector class clearly wrong, or the object is not there | 24 |
| A second instance of the class is visible | 4 |
| Borderline class name (tray as "dining table", bun as "donut") | 12 |

## What it means

- Between about 1 in 4 and 2 in 5 of these labels are wrong by eye. Exact match against them measures agreement with
  the detector and the rules, not correctness.
- The problem is the object names from the detector more than the spatial rules.
- This covers `where` and yes-no only. Counts and `what_is_there` were not judged.

Sheet with per-row verdicts: `$SPATIAL_DATA_ROOT/work/handcheck_current_v1/sheet.csv`, sha256 `de1568cf1f6ca61fde7095ae7665d63e82ed1f401f76b09d7e1340a6eddd6a87`.
