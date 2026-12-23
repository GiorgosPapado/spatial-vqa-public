# R5 hand check: relaxed left/right pairs (2026-12-23)

**AI single judge, by eye, no inter-rater check.** Not ground truth. The judge saw the detector boxes and names.

100 newly admitted val pairs (combined setting, seeded sample). A row passes when both names are right, the two boxes
are two different objects and the left/right claim is right. Doubtful rows were failed.

**Result: 81/100 pass, precision 0.81 (95% Wilson CI 0.72-0.87). Bar 0.9: FAIL.**

| Failure reason | rows |
|---|---|
| A class name is wrong or cannot be verified | 14 |
| Both boxes are on one object, or cannot be told apart | 5 |

No row failed with both names right, two separate objects and the wrong direction. The failures come from detection,
not from the thresholds. No sample of current-rule pairs was judged, so there is no baseline to compare with.

## Decision

The relaxed rule is **not adopted**. `relations.py` and the training labels are unchanged.

Sheet with per-row verdicts: `$SPATIAL_DATA_ROOT/work/r5_lr_handcheck/sheet.csv`, sha256 `bc2ee9c41f622e1abd68389486a1be847065f7c9d17fb3c45cbe6f49e1abad49`.
