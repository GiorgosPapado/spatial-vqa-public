# R1 hand check: uniqueness floor 0.6 (2026-12-23)

**AI single judge, by eye, no inter-rater check.** Not ground truth.

100 newly admitted `where` / yes-no val questions (seeded sample, population 2,011). A row passes when exactly one
object of each named class is visible and the answer is right. Doubtful rows were failed.

**Result: 51/100 pass, precision 0.51 (95% Wilson CI 0.41-0.61). Bar 0.9: FAIL.**

| Failure reason | rows |
|---|---|
| A second instance of the class is visible | 22 |
| Detector class wrong, or the object is not there | 25 |
| Depth relation not verifiable by eye | 2 |

Each row has one reason; some rows have more than one problem.

## Decision

- `qa.unique_ignore` stays `none`. No relabel of train (R2 is not applied). Format "1" remains the label format.
- The second-instance failures alone exceed the 10 the bar allows.
- Floors 0.5 and 0.45 were **not judged**. A lower floor ignores fewer detections, but detector class errors do not
  depend on the floor, and at the rate seen here they alone would exceed the bar (inference, not measured).
- The detector class errors are probably present in the current format "1" labels too. That was not measured here.

Sheet with per-row verdicts: `$SPATIAL_DATA_ROOT/work/r1_handcheck_v2/floor_0.6/sheet.csv`, sha256 `43edfb2ea82223c6225828b2e3897adbadf82ca3bf4d02e0204d237cbec0d558`.
