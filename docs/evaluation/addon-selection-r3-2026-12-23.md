# R3 add-on selection

No image was fetched or read. Nothing is labelled yet.

## Counts (MEASURED, annotation-only)

- train2014 eligible at max_instances 10: 37886; existing selection (fixed): 18570; **added: 19316** (17040 with 2-6 instances, 2276 with 7-10); train after: 37886.
- R0 dry run: 19316 added (17040 with 2-6, 2276 with 7-10). This run: identical.
- val slice: 500 drawn from 1100 images with 7-10 instances outside every manifest (1100 before the exclusions).
- file names on the near-duplicate exclusion list: 0.
- Selection rules for the added images: no multiset cap, no layout dedup, no class cap, no n_train. Order: hash of (seed, salt, image id), so `rank` prefixes (the pilot) are seeded random samples.

## Files written (new)

| file | sha256 |
|---|---|
| `$SPATIAL_DATA_ROOT/work/spvqa_addon_train_mi10.json` | `b7b4ba986614e93ac1209331f2c3a57b1cdaea38c4ffedf2b461805971e6a9a2` |
| `$SPATIAL_DATA_ROOT/work/spvqa_addon_train_mi10_pilot200.json` | `f718249993476d94d5d9aa8843530d7762d75215d99f91cff6f46a97385f781c` |
| `$SPATIAL_DATA_ROOT/work/spvqa_val_mi10.json` | `4a284cc34c367b01f5a59edef35419e8c535d3b7b3fba47d006431e505ac6af6` |

## Excluded manifests

| manifest | images | sha256 |
|---|---|---|
| `train_existing` | 18570 | `55b03fd240241ae5e4b672f120815930cb4287f97934f3e75ed3161ba36e1cc6` |
| `val_subset` | 2000 | `e6335ac36a7cffd770a1ea6953eb5854b5f54950f51a0c79bccbdd6b2478db41` |
| `manifests/test_val2014.json` | 1000 | `cb6cdb444a944b1266bac1fcd3a9d838183d723ec23c5673604e5bf964475334` |
| `splits/test_val2014.json` | 1000 | `b30cd24477a432f5fa4c8380df101131e75c63521afb899ff5bec05c8d697731` |
| `manifests/test2_val2014.json` | 2500 | `d798019b7d15cfb566983f46b2e189d70a0d1beffbc2df71190a02156b29beff` |

## Disjointness

| set | set | shared ids | shared file names | asserted |
|---|---|---|---|---|
| train_existing | val_subset | 0 | 0 | yes |
| train_existing | manifests/test_val2014.json | 0 | 0 | yes |
| train_existing | splits/test_val2014.json | 0 | 0 | yes |
| train_existing | manifests/test2_val2014.json | 0 | 0 | yes |
| train_existing | train_addon | 0 | 0 | yes |
| train_existing | val_slice | 0 | 0 | yes |
| val_subset | manifests/test_val2014.json | 0 | 0 | yes |
| val_subset | splits/test_val2014.json | 0 | 0 | yes |
| val_subset | manifests/test2_val2014.json | 0 | 0 | yes |
| val_subset | train_addon | 0 | 0 | yes |
| val_subset | val_slice | 0 | 0 | yes |
| manifests/test_val2014.json | splits/test_val2014.json | 72 | 72 | no (two test sets) |
| manifests/test_val2014.json | manifests/test2_val2014.json | 0 | 0 | no (two test sets) |
| manifests/test_val2014.json | train_addon | 0 | 0 | yes |
| manifests/test_val2014.json | val_slice | 0 | 0 | yes |
| splits/test_val2014.json | manifests/test2_val2014.json | 0 | 0 | no (two test sets) |
| splits/test_val2014.json | train_addon | 0 | 0 | yes |
| splits/test_val2014.json | val_slice | 0 | 0 | yes |
| manifests/test2_val2014.json | train_addon | 0 | 0 | yes |
| manifests/test2_val2014.json | val_slice | 0 | 0 | yes |
| train_addon | val_slice | 0 | 0 | yes |

## Qualifying instances per image

| n | train before (n=18570) | added (n=19316) | train after (n=37886) | val subset (n=2000) | val slice (n=500) |
|---|---|---|---|---|---|
| 2 | 3696 (19.9%) | 12052 (62.4%) | 15748 (41.6%) | 690 (34.5%) | 0 (0.0%) |
| 3 | 5443 (29.3%) | 3504 (18.1%) | 8947 (23.6%) | 638 (31.9%) | 0 (0.0%) |
| 4 | 4507 (24.3%) | 1115 (5.8%) | 5622 (14.8%) | 377 (18.9%) | 0 (0.0%) |
| 5 | 3050 (16.4%) | 268 (1.4%) | 3318 (8.8%) | 221 (11.1%) | 0 (0.0%) |
| 6 | 1874 (10.1%) | 101 (0.5%) | 1975 (5.2%) | 74 (3.7%) | 0 (0.0%) |
| 7 | 0 (0.0%) | 1154 (6.0%) | 1154 (3.0%) | 0 (0.0%) | 255 (51.0%) |
| 8 | 0 (0.0%) | 645 (3.3%) | 645 (1.7%) | 0 (0.0%) | 128 (25.6%) |
| 9 | 0 (0.0%) | 326 (1.7%) | 326 (0.9%) | 0 (0.0%) | 75 (15.0%) |
| 10 | 0 (0.0%) | 151 (0.8%) | 151 (0.4%) | 0 (0.0%) | 42 (8.4%) |

## Relation geometry (annotation boxes, 4 largest; multi-label)

| tag | train before (n=18570) | added (n=19316) | train after (n=37886) | val subset (n=2000) | val slice (n=500) |
|---|---|---|---|---|---|
| left_right | 14956 (80.5%) | 12744 (66.0%) | 27700 (73.1%) | 1408 (70.4%) | 480 (96.0%) |
| above_below | 10657 (57.4%) | 5974 (30.9%) | 16631 (43.9%) | 1150 (57.5%) | 327 (65.4%) |
| overlap | 15440 (83.1%) | 13422 (69.5%) | 28862 (76.2%) | 1535 (76.8%) | 466 (93.2%) |
| same_class | 10475 (56.4%) | 10978 (56.8%) | 21453 (56.6%) | 695 (34.8%) | 435 (87.0%) |

## Size ratio bins (one per image)

| bin | train before (n=18570) | added (n=19316) | train after (n=37886) | val subset (n=2000) | val slice (n=500) |
|---|---|---|---|---|---|
| size_similar | 4655 (25.1%) | 7571 (39.2%) | 12226 (32.3%) | 589 (29.4%) | 174 (34.8%) |
| size_mixed | 7312 (39.4%) | 8072 (41.8%) | 15384 (40.6%) | 664 (33.2%) | 240 (48.0%) |
| size_extreme | 6603 (35.6%) | 3673 (19.0%) | 10276 (27.1%) | 747 (37.4%) | 86 (17.2%) |

## Images containing the class

| class | train before (n=18570) | added (n=19316) | train after (n=37886) | val subset (n=2000) | val slice (n=500) |
|---|---|---|---|---|---|
| person | 8812 (47.5%) | 11512 (59.6%) | 20324 (53.6%) | 393 (19.6%) | 300 (60.0%) |
| chair | 2535 (13.7%) | 932 (4.8%) | 3467 (9.2%) | 130 (6.5%) | 120 (24.0%) |
| dining table | 2026 (10.9%) | 735 (3.8%) | 2761 (7.3%) | 124 (6.2%) | 133 (26.6%) |
| car | 1589 (8.6%) | 795 (4.1%) | 2384 (6.3%) | 134 (6.7%) | 28 (5.6%) |
| tv | 1397 (7.5%) | 484 (2.5%) | 1881 (5.0%) | 89 (4.5%) | 34 (6.8%) |
| couch | 1325 (7.1%) | 475 (2.5%) | 1800 (4.8%) | 78 (3.9%) | 33 (6.6%) |
| cat | 1187 (6.4%) | 461 (2.4%) | 1648 (4.3%) | 126 (6.3%) | 8 (1.6%) |
| dog | 1118 (6.0%) | 454 (2.4%) | 1572 (4.1%) | 125 (6.2%) | 14 (2.8%) |
| truck | 950 (5.1%) | 598 (3.1%) | 1548 (4.1%) | 95 (4.8%) | 24 (4.8%) |
| sink | 607 (3.3%) | 858 (4.4%) | 1465 (3.9%) | 67 (3.4%) | 2 (0.4%) |
| cup | 1112 (6.0%) | 345 (1.8%) | 1457 (3.8%) | 111 (5.5%) | 68 (13.6%) |
| bed | 948 (5.1%) | 486 (2.5%) | 1434 (3.8%) | 81 (4.0%) | 8 (1.6%) |
| bench | 891 (4.8%) | 514 (2.7%) | 1405 (3.7%) | 105 (5.2%) | 24 (4.8%) |
| laptop | 1057 (5.7%) | 293 (1.5%) | 1350 (3.6%) | 80 (4.0%) | 33 (6.6%) |
| bowl | 1016 (5.5%) | 309 (1.6%) | 1325 (3.5%) | 99 (5.0%) | 69 (13.8%) |
| toilet | 354 (1.9%) | 906 (4.7%) | 1260 (3.3%) | 69 (3.5%) | 5 (1.0%) |
| potted plant | 932 (5.0%) | 234 (1.2%) | 1166 (3.1%) | 107 (5.3%) | 21 (4.2%) |
| horse | 405 (2.2%) | 678 (3.5%) | 1083 (2.9%) | 46 (2.3%) | 11 (2.2%) |
| bottle | 837 (4.5%) | 238 (1.2%) | 1075 (2.8%) | 102 (5.1%) | 33 (6.6%) |
| motorcycle | 594 (3.2%) | 471 (2.4%) | 1065 (2.8%) | 60 (3.0%) | 18 (3.6%) |
| oven | 693 (3.7%) | 321 (1.7%) | 1014 (2.7%) | 76 (3.8%) | 5 (1.0%) |
| giraffe | 253 (1.4%) | 748 (3.9%) | 1001 (2.6%) | 39 (1.9%) | 4 (0.8%) |
| umbrella | 565 (3.0%) | 423 (2.2%) | 988 (2.6%) | 71 (3.5%) | 25 (5.0%) |
| surfboard | 197 (1.1%) | 743 (3.8%) | 940 (2.5%) | 36 (1.8%) | 6 (1.2%) |
| cake | 649 (3.5%) | 276 (1.4%) | 925 (2.4%) | 82 (4.1%) | 38 (7.6%) |
| tennis racket | 212 (1.1%) | 712 (3.7%) | 924 (2.4%) | 23 (1.1%) | 11 (2.2%) |
| handbag | 682 (3.7%) | 240 (1.2%) | 922 (2.4%) | 85 (4.2%) | 26 (5.2%) |
| bus | 485 (2.6%) | 435 (2.3%) | 920 (2.4%) | 63 (3.1%) | 5 (1.0%) |
| elephant | 275 (1.5%) | 624 (3.2%) | 899 (2.4%) | 38 (1.9%) | 8 (1.6%) |
| skateboard | 211 (1.1%) | 668 (3.5%) | 879 (2.3%) | 30 (1.5%) | 10 (2.0%) |
| refrigerator | 602 (3.2%) | 275 (1.4%) | 877 (2.3%) | 63 (3.1%) | 9 (1.8%) |
| keyboard | 658 (3.5%) | 177 (0.9%) | 835 (2.2%) | 70 (3.5%) | 10 (2.0%) |
| backpack | 645 (3.5%) | 188 (1.0%) | 833 (2.2%) | 81 (4.0%) | 23 (4.6%) |
| book | 693 (3.7%) | 139 (0.7%) | 832 (2.2%) | 86 (4.3%) | 20 (4.0%) |
| pizza | 594 (3.2%) | 237 (1.2%) | 831 (2.2%) | 61 (3.0%) | 28 (5.6%) |
| zebra | 190 (1.0%) | 600 (3.1%) | 790 (2.1%) | 39 (1.9%) | 6 (1.2%) |
| bicycle | 620 (3.3%) | 143 (0.7%) | 763 (2.0%) | 81 (4.0%) | 15 (3.0%) |
| suitcase | 544 (2.9%) | 213 (1.1%) | 757 (2.0%) | 57 (2.9%) | 24 (4.8%) |
| teddy bear | 506 (2.7%) | 250 (1.3%) | 756 (2.0%) | 84 (4.2%) | 9 (1.8%) |
| cow | 303 (1.6%) | 414 (2.1%) | 717 (1.9%) | 52 (2.6%) | 7 (1.4%) |
| vase | 485 (2.6%) | 230 (1.2%) | 715 (1.9%) | 65 (3.2%) | 14 (2.8%) |
| sandwich | 504 (2.7%) | 160 (0.8%) | 664 (1.8%) | 69 (3.5%) | 22 (4.4%) |
| boat | 348 (1.9%) | 275 (1.4%) | 623 (1.6%) | 53 (2.6%) | 4 (0.8%) |
| train | 285 (1.5%) | 334 (1.7%) | 619 (1.6%) | 55 (2.8%) | 3 (0.6%) |
| banana | 438 (2.4%) | 176 (0.9%) | 614 (1.6%) | 66 (3.3%) | 17 (3.4%) |
| tie | 298 (1.6%) | 310 (1.6%) | 608 (1.6%) | 44 (2.2%) | 10 (2.0%) |
| bird | 335 (1.8%) | 210 (1.1%) | 545 (1.4%) | 72 (3.6%) | 9 (1.8%) |
| airplane | 213 (1.1%) | 329 (1.7%) | 542 (1.4%) | 38 (1.9%) | 5 (1.0%) |
| microwave | 398 (2.1%) | 131 (0.7%) | 529 (1.4%) | 55 (2.8%) | 5 (1.0%) |
| sheep | 208 (1.1%) | 310 (1.6%) | 518 (1.4%) | 37 (1.9%) | 9 (1.8%) |
| cell phone | 325 (1.8%) | 157 (0.8%) | 482 (1.3%) | 61 (3.0%) | 16 (3.2%) |
| broccoli | 321 (1.7%) | 129 (0.7%) | 450 (1.2%) | 52 (2.6%) | 21 (4.2%) |
| snowboard | 137 (0.7%) | 290 (1.5%) | 427 (1.1%) | 22 (1.1%) | 6 (1.2%) |
| knife | 331 (1.8%) | 88 (0.5%) | 419 (1.1%) | 57 (2.9%) | 19 (3.8%) |
| skis | 126 (0.7%) | 288 (1.5%) | 414 (1.1%) | 20 (1.0%) | 6 (1.2%) |
| clock | 268 (1.4%) | 132 (0.7%) | 400 (1.1%) | 65 (3.2%) | 5 (1.0%) |
| donut | 262 (1.4%) | 136 (0.7%) | 398 (1.1%) | 43 (2.1%) | 21 (4.2%) |
| wine glass | 256 (1.4%) | 118 (0.6%) | 374 (1.0%) | 48 (2.4%) | 14 (2.8%) |
| apple | 285 (1.5%) | 84 (0.4%) | 369 (1.0%) | 47 (2.4%) | 23 (4.6%) |
| orange | 261 (1.4%) | 103 (0.5%) | 364 (1.0%) | 50 (2.5%) | 24 (4.8%) |
| frisbee | 117 (0.6%) | 235 (1.2%) | 352 (0.9%) | 26 (1.3%) | 5 (1.0%) |
| fork | 265 (1.4%) | 84 (0.4%) | 349 (0.9%) | 49 (2.5%) | 7 (1.4%) |
| fire hydrant | 232 (1.2%) | 111 (0.6%) | 343 (0.9%) | 47 (2.4%) | 0 (0.0%) |
| hot dog | 246 (1.3%) | 87 (0.5%) | 333 (0.9%) | 43 (2.1%) | 9 (1.8%) |
| carrot | 258 (1.4%) | 70 (0.4%) | 328 (0.9%) | 51 (2.5%) | 15 (3.0%) |
| remote | 235 (1.3%) | 55 (0.3%) | 290 (0.8%) | 48 (2.4%) | 1 (0.2%) |
| traffic light | 182 (1.0%) | 93 (0.5%) | 275 (0.7%) | 35 (1.8%) | 0 (0.0%) |
| mouse | 220 (1.2%) | 53 (0.3%) | 273 (0.7%) | 41 (2.0%) | 4 (0.8%) |
| kite | 93 (0.5%) | 178 (0.9%) | 271 (0.7%) | 25 (1.2%) | 3 (0.6%) |
| stop sign | 164 (0.9%) | 68 (0.4%) | 232 (0.6%) | 34 (1.7%) | 2 (0.4%) |
| spoon | 186 (1.0%) | 45 (0.2%) | 231 (0.6%) | 45 (2.2%) | 11 (2.2%) |
| baseball bat | 102 (0.5%) | 123 (0.6%) | 225 (0.6%) | 14 (0.7%) | 1 (0.2%) |
| baseball glove | 100 (0.5%) | 116 (0.6%) | 216 (0.6%) | 18 (0.9%) | 0 (0.0%) |
| bear | 97 (0.5%) | 114 (0.6%) | 211 (0.6%) | 35 (1.8%) | 0 (0.0%) |
| parking meter | 140 (0.8%) | 49 (0.3%) | 189 (0.5%) | 32 (1.6%) | 2 (0.4%) |
| scissors | 131 (0.7%) | 30 (0.2%) | 161 (0.4%) | 42 (2.1%) | 0 (0.0%) |
| sports ball | 116 (0.6%) | 39 (0.2%) | 155 (0.4%) | 27 (1.4%) | 2 (0.4%) |
| toothbrush | 91 (0.5%) | 19 (0.1%) | 110 (0.3%) | 29 (1.4%) | 2 (0.4%) |
| toaster | 44 (0.2%) | 2 (0.0%) | 46 (0.1%) | 16 (0.8%) | 0 (0.0%) |
| hair drier | 26 (0.1%) | 2 (0.0%) | 28 (0.1%) | 14 (0.7%) | 0 (0.0%) |

## Not done

- The perceptual-hash near-duplicate pass over the new images needs the image files: run it after the fetch and before any training. Only the existing exclusion list was applied.
- No front/behind histogram: it needs depth, so it exists only after labelling.

## Provenance

Generated 2026-12-22T23:02:42+00:00. Code commit `6fb8858d002ecaae7e0b437e903f099ae1dc66d6` (DIRTY tree: uncommitted changes, the commit does not describe the code).

| Input | sha256 |
|---|---|
| `$SPATIAL_DATA_ROOT/annotations/instances_train2014.json` | `777ef504abfeba349930485bb32ecd5b6529129a3e010f7852e1437cb049b732` |
| `$SPATIAL_DATA_ROOT/annotations/instances_val2014.json` | `e1b4d1bc54906827b1a029981b1c77f2088bd4462569b7615db7929070c3ab47` |
| `$SPATIAL_DATA_ROOT/work/subset_train.json` | `55b03fd240241ae5e4b672f120815930cb4287f97934f3e75ed3161ba36e1cc6` |
| `$SPATIAL_DATA_ROOT/work/subset_val.json` | `e6335ac36a7cffd770a1ea6953eb5854b5f54950f51a0c79bccbdd6b2478db41` |
| `$SPATIAL_DATA_ROOT/manifests/test_val2014.json` | `cb6cdb444a944b1266bac1fcd3a9d838183d723ec23c5673604e5bf964475334` |
| `$SPATIAL_DATA_ROOT/splits/test_val2014.json` | `b30cd24477a432f5fa4c8380df101131e75c63521afb899ff5bec05c8d697731` |
| `$SPATIAL_DATA_ROOT/manifests/test2_val2014.json` | `d798019b7d15cfb566983f46b2e189d70a0d1beffbc2df71190a02156b29beff` |
| `$SPATIAL_DATA_ROOT/manifests/exclude_near_duplicates.json` | `8b70afa6e150b72e83c969e2ce74c1e007088378fc85862c5a87f03a36fc26b8` |

Parameters:

```json
{"seed": 42, "subset_expand": {"max_instances": 10, "pilot_n": 200, "train_salt": "addon_mi10", "val_slice_min_instances": 7, "val_slice_n": 500, "val_slice_salt": "val_mi10"}}
```
