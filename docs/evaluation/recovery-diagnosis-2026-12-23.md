# Recovery diagnosis, R0 (2026-12-23)

CPU only; nothing fetched; data root read-only. No test answers or labels were read: the test manifest ids are used only to refuse those images in qa/meta, and no raw record outside train and val ids was opened. The val2014 annotation figures in section 2 (instance_count split) cover all of val2014, images in the test manifests included; they are counts from annotations only. MEASURED = computed from files on disk by `diagnose-recovery`; ESTIMATE = extrapolation. This file is fully generated: do not edit it by hand.

## Headline findings

- MEASURED, raw records against meta: match.
- MEASURED, labelled train images: 12358 give no pair, 11280 of those have relations; 283 of the 12358 are complete (0 of the ones with relations). Median detections dropped, empty incomplete images: 6.
- MEASURED, dry run: 19316 images added, 17040 with 2-6 instances and 2276 with 7-10; 12052 have 2. `person` share 0.596 among added, 0.475 now.
- ESTIMATE, labelled images among the added: 6346 to 6536, of which 6258 from 2-6 instances and 88 to 278 from 7-10.
- MEASURED (counts only, correctness not checked), train: floor 0.6: +1644 images, +11753 pairs, floor 0.5: +1026 images, +7285 pairs, floor 0.45: +726 images, +5112 pairs.
- MEASURED, train: 2866 of 6842 low_score same-class detections that floor 0.6 ignores have IoM < 0.5 with the anchor, so they may be second objects (hand check in R1).
- MEASURED, val yes_no above/below/behind/front: model 0.924-0.972, class-pair prior 0.701-0.765. Left/right: model 0.487-0.506, prior 0.484-0.509, question-only 0.490-0.528.
- MEASURED, val what_relation, model / prior (the prior is also given the object list): above 0.765 / 0.775, behind 0.739 / 0.725, below 0.778 / 0.741, front 0.913 / 0.783, left 0.574 / 0.722, right 0.681 / 0.681.
- MEASURED, val `where`: the model writes 9 left/right clauses in 2010 answers; the gold has 1760.

## 1. Raw records against meta (MEASURED)

Sample of 200 qa_train images (seed 42): 0 differ (fields: none). Compared: the scene rebuilt from the raw detections with the current rules against meta (used objects' uid, label, box, score, area, depth; dropped uid/label/reason; relations; stacks). Raw `config_sha256` `e36ec95e685f963ebe739ede803202d4f04cd014606bf8edab953ab385aa7b1f`.

All 18570 train images compared during the scan: 0 differ.

All 2000 val images compared during the scan: 0 differ.

## 2. instance_count rejects (MEASURED, annotations only)

| split | images | eligible at 6 | instance_count rejects | < 2 | 7..12 |
|---|---|---|---|---|---|
| train | 82783 | 35610 | 23524 | 21145 | 2379 |
| val | 40504 | 17289 | 11595 | 10455 | 1140 |

| qualifying instances | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|
| train | 1154 | 645 | 326 | 151 | 65 | 38 |
| val | 557 | 307 | 154 | 82 | 25 | 15 |

## 3. Add-on selection dry run, train, max_instances 10 (MEASURED counts; nothing fetched or written)

Multiset cap and layout dedup off (D16), no class cap (n_train unbounded, D8/D19). Eligible at 10: 37886; already selected: 18570; on the near-duplicate exclusion list: 0; **added: 19316**; remaining greedy skips: 0 (no constraint left). Added images already in the raw cache: 0. The perceptual-hash near-duplicate pass needs the images, so it is NOT run here and can lower the count.

| qualifying instances | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|
| added | 12052 | 3504 | 1115 | 268 | 101 | 1154 | 645 | 326 | 151 |

`person` share of images: existing 0.475, added 0.596, union 0.536. Most frequent classes among added: person 0.596, chair 0.048, toilet 0.047, sink 0.044, car 0.041.

ESTIMATE: labelling the added images takes about 15 h at 2.8 s/image.

## 4. Yield per qualifying-instance count, labelled train (MEASURED)

| n_instances | images | with pairs | yield | pairs |
|---|---|---|---|---|
| 2 | 3696 | 1665 | 0.450 | 12900 |
| 3 | 5443 | 2286 | 0.420 | 16693 |
| 4 | 4507 | 1346 | 0.299 | 8966 |
| 5 | 3050 | 665 | 0.218 | 4325 |
| 6 | 1874 | 250 | 0.133 | 1601 |

Selected images without a meta row: 0.

ESTIMATE: of the 19316 added images about 6346 to 6536 give pairs under the current rules, 6258 of them from the 2-6 instance images. Stratified by instance count and by the number of classes annotated exactly once (0, 1, 2 or more): n <= 6 at the measured yield of the stratum; 7-10 between a continued linear drop and the n = 6 yield held flat. The added images are the ones the multiset cap and layout dedup skipped or max_instances 6 rejected, so their yield may still differ.

Yield per stratum of the labelled selection (MEASURED):

| n_instances | classes seen once | images | with pairs | yield | added images |
|---|---|---|---|---|---|
| 2 | 0 | 464 | 131 | 0.282 | 3178 |
| 2 | 1 | 348 | 83 | 0.239 | 1778 |
| 2 | 2 | 2884 | 1451 | 0.503 | 7096 |
| 3 | 0 | 479 | 100 | 0.209 | 1193 |
| 3 | 1 | 1485 | 353 | 0.238 | 1132 |
| 3 | 2 | 3479 | 1833 | 0.527 | 1179 |
| 4 | 0 | 708 | 74 | 0.105 | 557 |
| 4 | 1 | 862 | 76 | 0.088 | 294 |
| 4 | 2 | 2937 | 1196 | 0.407 | 264 |
| 5 | 0 | 467 | 5 | 0.011 | 100 |
| 5 | 1 | 716 | 33 | 0.046 | 93 |
| 5 | 2 | 1867 | 627 | 0.336 | 75 |
| 6 | 0 | 343 | 1 | 0.003 | 41 |
| 6 | 1 | 411 | 8 | 0.019 | 40 |
| 6 | 2 | 1120 | 241 | 0.215 | 20 |

## 5. Handover figures re-checked (MEASURED, meta_index.csv)

| figure | train | val |
|---|---|---|
| n_images | 18570 | 2000 |
| with_pairs | 6212 | 890 |
| pairs | 44485 | 6853 |
| complete | 1718 | 325 |
| empty | 12358 | 1110 |
| empty_with_relations | 11280 | 923 |
| empty_complete | 283 | 59 |
| empty_with_relations_complete | 0 | 0 |
| median_dropped_incomplete_all | 5.000 | 4 |
| median_dropped_incomplete_empty | 6 | 4 |
| median_dropped_incomplete_empty_with_relations | 6.000 | 5 |

## 6. Uniqueness floors (MEASURED counts of what the rules would emit; correctness NOT checked)

Floor f: a low_score detection counts against class uniqueness only if its score >= f. 0.35 is the current rule, 0.6 ignores every low_score drop (computable from meta alone). `duplicate_only` ignores only low_score boxes of the same class with IoM >= 0.8 on a used object. Completeness rules unchanged.

### train (current-rule pair count differs from meta_index on 0 images)

| floor | images with pairs | newly admitted | pairs | yes_no | where |
|---|---|---|---|---|---|
| 0.6 | 7856 | 1644 | 56238 | 28628 | 18927 |
| 0.5 | 7238 | 1026 | 51770 | 26156 | 16931 |
| 0.45 | 6938 | 726 | 49597 | 24956 | 15958 |
| 0.35 | 6212 | 0 | 44485 | 22052 | 13750 |
| duplicate_only | 6943 | 731 | 49634 | 24976 | 15975 |

Empty images whose only blocker is a low_score same-class drop: 1644.

(image, used class) combinations: 48894; unique 23430; another detection at >= 0.6 (stays ambiguous) 20095; other detections only below 0.6 5369.

Same-class detections besides the anchor, for classes with one detection at >= 0.6 (so all are low_score), by score band and by IoM with the anchor:

| score band | IoM < 0.5 | IoM 0.5-0.8 | IoM >= 0.8 | images |
|---|---|---|---|---|
| [0.35, 0.45) | 1336 | 287 | 1706 | 2731 |
| [0.45, 0.6) | 1530 | 284 | 1699 | 2806 |

### val (current-rule pair count differs from meta_index on 0 images)

| floor | images with pairs | newly admitted | pairs | yes_no | where |
|---|---|---|---|---|---|
| 0.6 | 1084 | 194 | 8245 | 3936 | 2626 |
| 0.5 | 1013 | 123 | 7741 | 3652 | 2406 |
| 0.45 | 983 | 93 | 7514 | 3532 | 2299 |
| 0.35 | 890 | 0 | 6853 | 3160 | 2010 |
| duplicate_only | 980 | 90 | 7486 | 3520 | 2283 |

Empty images whose only blocker is a low_score same-class drop: 194.

(image, used class) combinations: 5323; unique 3120; another detection at >= 0.6 (stays ambiguous) 1627; other detections only below 0.6 576.

Same-class detections besides the anchor, for classes with one detection at >= 0.6 (so all are low_score), by score band and by IoM with the anchor:

| score band | IoM < 0.5 | IoM 0.5-0.8 | IoM >= 0.8 | images |
|---|---|---|---|---|
| [0.35, 0.45) | 136 | 27 | 194 | 289 |
| [0.45, 0.6) | 138 | 32 | 188 | 289 |

## 7. Per-relation baselines against the model on the same val rows (MEASURED)

6853 val pairs; agreement with rule labels, not accuracy; 95% CI over images. The class-pair prior uses train meta relation counts and no image.

### yes_no (class-pair prior: same information as the question)

| relation | n | model | question-only | class-pair prior |
|---|---|---|---|---|
| above | 578 | 0.958 (0.94-0.98) | 0.664 (0.62-0.70) | 0.765 (0.71-0.81) |
| behind | 301 | 0.924 (0.88-0.96) | 0.585 (0.52-0.64) | 0.701 (0.63-0.77) |
| below | 569 | 0.972 (0.95-0.99) | 0.673 (0.63-0.72) | 0.761 (0.71-0.80) |
| front | 317 | 0.924 (0.89-0.96) | 0.650 (0.59-0.71) | 0.726 (0.66-0.79) |
| left | 695 | 0.506 (0.48-0.54) | 0.528 (0.49-0.57) | 0.509 (0.46-0.56) |
| right | 700 | 0.487 (0.46-0.52) | 0.490 (0.45-0.53) | 0.484 (0.44-0.53) |

### what_relation (class-pair prior is ALSO given the image's object list)

| relation | n | model | question-only | class-pair prior |
|---|---|---|---|---|
| above | 102 | 0.765 (0.67-0.84) | 0.078 (0.03-0.13) | 0.775 (0.69-0.86) |
| behind | 69 | 0.739 (0.62-0.85) | 0.130 (0.06-0.21) | 0.725 (0.62-0.84) |
| below | 81 | 0.778 (0.67-0.87) | 0.062 (0.01-0.12) | 0.741 (0.63-0.85) |
| front | 46 | 0.913 (0.81-1.00) | 0.065 (0.00-0.14) | 0.783 (0.66-0.91) |
| left | 115 | 0.574 (0.46-0.67) | 0.078 (0.03-0.13) | 0.722 (0.63-0.81) |
| right | 119 | 0.681 (0.59-0.77) | 0.084 (0.04-0.14) | 0.681 (0.59-0.76) |

yes_no rows whose class pair never has that relation or its inverse in train: {'right': 45, 'left': 44, 'above': 43, 'below': 42, 'behind': 43, 'front': 28}.

### where: share of gold clauses reproduced (prior is given the gold anchor, one relation per pair)

| relation | gold clauses | model | question-only | prior given anchor |
|---|---|---|---|---|
| above | 642 | 0.433 | 0.059 | 0.428 |
| behind | 304 | 0.253 | 0.030 | 0.362 |
| below | 666 | 0.410 | 0.056 | 0.422 |
| front | 308 | 0.231 | 0.042 | 0.367 |
| left | 877 | 0.001 | 0.025 | 0.273 |
| right | 883 | 0.001 | 0.019 | 0.275 |

## Provenance

Generated 2026-12-22T22:44:32+00:00. Code commit `6fb8858d002ecaae7e0b437e903f099ae1dc66d6` (DIRTY tree: uncommitted changes, the commit does not describe the code).

| Input | sha256 |
|---|---|
| `$SPATIAL_DATA_ROOT/annotations/instances_train2014.json` | `777ef504abfeba349930485bb32ecd5b6529129a3e010f7852e1437cb049b732` |
| `$SPATIAL_DATA_ROOT/annotations/instances_val2014.json` | `e1b4d1bc54906827b1a029981b1c77f2088bd4462569b7615db7929070c3ab47` |
| `$SPATIAL_DATA_ROOT/work/subset_train.json` | `55b03fd240241ae5e4b672f120815930cb4287f97934f3e75ed3161ba36e1cc6` |
| `$SPATIAL_DATA_ROOT/manifests/exclude_near_duplicates.json` | `8b70afa6e150b72e83c969e2ce74c1e007088378fc85862c5a87f03a36fc26b8` |
| `$SPATIAL_DATA_ROOT/work/qa_train/qa.jsonl` | `a806cea1992454061bc9f9040bf53e63c465c03631d2a756c44cd036fb09bf96` |
| `$SPATIAL_DATA_ROOT/work/qa_train/meta_index.csv` | `6668a8acee5b4fa7dbfeac11d307ca4e41a387fe59604388a248b35b01112831` |
| `$SPATIAL_DATA_ROOT/work/qa_train/prepare_data.manifest.json` | `1f85ada4ce1f0ab33c5a7bb7192d071cf5fb2e303bfee2a785d06556433bd7f0` |
| `$SPATIAL_DATA_ROOT/work/qa_val/qa.jsonl` | `cccec78731d798a30ebf3b73e18d2906cc673825e85ff048486c5d21bc4ae434` |
| `$SPATIAL_DATA_ROOT/work/qa_val/meta_index.csv` | `02fbc589700564a76b0b970f4f36619332e47b873400803c46b5b54cc3b54d46` |
| `$SPATIAL_DATA_ROOT/work/qa_val/prepare_data.manifest.json` | `a3352930d54f9f4fdae264a2428528b42bec01b14840f856a00e9699e25c0c0d` |
| `$SPATIAL_DATA_ROOT/runs/full/eval_val/predictions_val.jsonl` | `e6143b2836f9e7376e5b25438efadfd811ddb4f52f3223caeabdace27307fc1c` |
| `splits/test_val2014.json` | `b30cd24477a432f5fa4c8380df101131e75c63521afb899ff5bec05c8d697731` |
| `qa_train meta, 18570 files` | `77c1fd57d8753bc80aedd412d2e2e8e7f3b3c2c05ba9841d64d7c2d5ca20e4ca` |
| `raw records of train, 18570 files` | `b5773d921abdd16d348109d4badc07d9b8dc777dd6896a0f974515d69187ca5e` |
| `qa_val meta, 2000 files` | `ac0dd936c2b4403fa2a75cc57a8f081883bb4328ceedf60b9c622cd425abdc36` |
| `raw records of val, 2000 files` | `b347d41558d277b07cf6e970c5a2eb9d3e1e4920a9ea6f2e8a1e241122960a60` |

Parameters:

```json
{"max_instances_new": 10, "n_boot": 1000, "qa": {"counts_need_complete": true, "max_where_clauses": 3, "max_yesno_pairs": 2, "require_relations": true}, "raw_cache_config_sha256": "e36ec95e685f963ebe739ede803202d4f04cd014606bf8edab953ab385aa7b1f", "raw_dir": "$SPATIAL_DATA_ROOT/work/raw/torchvision_maskrcnn_v2_hf_zoedepth_nyu_kitti", "raw_sample_size": 200, "relations": {"contain_iom": 0.8, "depth_close": 3.8, "depth_diff": 1.5, "far": 3.2, "max_box_frac": 0.9, "min_score": 0.6, "n_big_items": 4, "overlap": 0.325}, "seconds_per_image": 2.8, "seed": 42, "subset": {"class_cap_frac": 0.25, "class_scale": 10.0, "geometry_targets": {"above_below": 0.4, "left_right": 0.5, "overlap": 0.35, "same_class": 0.25}, "max_box_frac": 0.8, "max_instances": 6, "max_per_multiset": 10, "max_total_instances": 12, "min_area_frac": 0.01, "min_instances": 2, "min_side": 320, "n_train": 20000, "n_val": 2000, "w_class": 1.0, "w_geom": 1.0, "w_pair": 1.0, "w_quality": 0.2}, "uniqueness_variants": ["0.6", "0.5", "0.45", "0.35", "duplicate_only"]}
```
