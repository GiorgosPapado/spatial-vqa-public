# Evaluation plan: spatial-vqa

Status: evaluated on val, once on test v1 (2026-12-18) and once on test v2 (2026-12-23, three seeds). Both test splits are
spent. Small hand checks by one AI judge exist; no person has checked the labels yet.

- Held-out COCO val images only; split manifest must show no overlap with training images.
- Ground truth: the same rules (measures agreement with rule-based labels, not truth) plus a small hand-checked
  set (not built yet), labels flagged by who produced them.
- Reported: per-relation accuracy with bootstrap CIs, always-"right" baseline, majority-answer baseline,
  exact match; out-of-template inputs reported as out-of-distribution.
- Results: see `evaluation/results-2026-12-23.md`, and `evaluation/results-2026-12-18.md` for the first run (agreement with
  rule labels, not real-world accuracy). Codes such as R1 or D18 in the reports are explained in `DECISIONS.md`.

## Commands (implemented)

- `python -m spvqa evaluate --checkpoint <run>/checkpoint --data <val data> --images <val images> --train-data <train data> --out <run>`
  writes `eval.json` and `predictions_<split>.jsonl`. `infer --checkpoint --image --question` prints one answer.
- Exact match after normalisation (lowercase, trim, drop trailing period, collapse whitespace); nothing else is forgiven.
- Reported: micro, macro over question types, per type, per relation (`what_relation`, `where`, `yes_no`; relation read
  from the template text), each with a seeded 95% image-level bootstrap CI (default 1000 resamples), and the same split
  by `complete` (all / complete / incomplete scenes).
- Baselines fitted on train `qa.jsonl` only: `majority_global`, `majority_per_type`, `question_only` (exact question,
  else type majority). No baseline sees an image.
- Generation is greedy unless `evaluate` is given `--num-beams N` (with `--length-penalty`) or `--end-bias D`: D is
  subtracted from the score of `.` and `[SEP]` for where / what-is-there questions (recognised from the question text)
  until the answer has its `.`. `eval.json` records `decoding`, and so does the test marker. Choose these on val only:
  a forced test re-score with a decoding other than the recorded one is refused. Training validation and `infer` stay
  greedy. BLIP `generate` ignores question padding (all-ones decoder mask) whereas training masks it, so
  questions are batched only with others of equal token length: no padding, same result as batch size 1.
- Guards, enforced on the qa ROWS (not only on the manifests). qa `image_id` is the image file stem, matched against the
  manifest `file_name` stem (or the COCO id). With manifests given, every qa folder must carry `split` on all rows
  (else refused); a split's rows must all be in its own manifest and in no other split's manifest; train/val/test rows
  never share an image id. `train` runs the same check at start (`--train-subset/--val-subset/--test-manifest`).
- `--split test` requires `--allow-test` and `--test-manifest`, and `--limit` is refused with it. The "already scored"
  marker `test_scored_<manifest sha256[:16]>.json` is written next to the test manifest, so a new `--out` does not
  reset it; `--force` scores again and logs every use. This is a guard against accidents, not tamper-proof: deleting
  the marker or editing the manifest defeats it.
- Several checkpoints in one use of a split: repeat `--checkpoint`. Each gets `<out>/<run>-<folder>/eval.json` and
  predictions, `<out>/eval.json` holds them all, nothing is written before all are scored, and the marker records one use.
- Near-duplicates: `python -m spvqa near-dup --drop <split> <manifest> <images> --against <manifest> <images> --out <new list>`
  (pHash, Hamming <= 6). `evaluate --exclude-list <list>` leaves those images out of the scored split (a test list is
  bound to its manifest; a manifest with `spvqa_near_dup_<name>.json` next to it is not scored without one). `train`
  takes `--exclude-list`, and repeated `--data`/`--images` of one label version; `evaluate` then takes the same folders
  as repeated `--train-data` and the lists as `--train-exclude-list`. A test list must use distance 6 and have been
  compared against train, val and both test v1 sets; `train` with several data folders requires, for every add-on
  `--train-subset` manifest, a list built from it and compared against test v2, both test v1 sets, val and `val_mi10`.
- Per-epoch validation during `train` (selection of `checkpoint_best/`): macro EM over question types on val, through the
  same `generate_answers`/`score` as `evaluate`; each `val_history` entry records the autocast `precision`.
  `train.val_max_images` (default null = all) caps the val images deterministically (seeded) and is recorded in
  metrics. Metrics also record `val_protocol`: generation starts the decoder from the model's bos, which is the
  training convention for `optimized`. `original_style` trains with labels starting from [CLS], so its checkpoint
  selection uses a different decoder start than it trained with; training is unchanged, treat that selection with care.
- `generate_answers` raises if a question is longer than `q_cap` tokens (no silent truncation).
- Flip diagnostic: `python -m spvqa flip-diag --checkpoint <run>/checkpoint_best --data <val data> --images <val images> --test-manifest <test manifest> --out <dir>`
  writes `flip_diag.json` (`split`, `checkpoint`, `seed`, `n_per_relation`, `relations`). For a seeded sample of yes/no
  questions per relation (default 400) it answers each question on the image and on its PIL left-right mirror, and reports
  `acc_original`, `acc_flipped_vs_expected`, `answer_changed_on_flip` (target 1.0 for `to the left of`/`to the right of`,
  0.0 for above/below/in front of/behind), `frac_yes_original`, `frac_yes_flipped`. Val only: `--split test`, qa rows
  labelled with another split, and images listed in `--test-manifest` are refused. The mirrored copies are JPEG
  re-encodes in a temporary directory, so the original images are compared against a recompressed mirror.
  The report nests the per-relation stats under `relations` (the scratchpad version of the `full` baseline is flat).
- Hybrid `infer` (router): `python -m spvqa infer --checkpoint <ck> --image <img> --question <q> [--route auto|rules|model] [--device auto|cpu|cuda] [--json]`.
  `infer.rules_route` (config) picks what goes to the rules under `--route auto`: `leftright` (default: left/right
  yes_no and what_relation, and all `where`), `spatial` (all yes_no/where/what_relation), `off` (BLIP only).
  `--route model` is the old behaviour. Questions are parsed as the exact inverse of the `qa.py` templates (COCO
  display names only); a left/right question in any other wording, or any Greek-script question, is `unsupported`
  (`source: none`) and not sent to BLIP; other English questions go to BLIP. Default output: line 1 the answer (or
  `[status] reason`), line 2 `source: rules|model|none` and the objects with boxes and depths, then `complete:` and
  `warning:` lines. `--json` prints the whole result: `question` (unchanged), `language`, `parsed`, `route`, `source`,
  `status` (`answered`/`cannot_answer`/`unsupported`), `answer`, `reason`, `objects`, `evidence`, `complete`,
  `warnings`, `provenance` (`rules_version`, `pipeline_config_sha256`, detector, depth, checkpoint, `device`,
  `timings_s`, `gpu_peak_mem_mib` on CUDA). Rules never guess: `cannot_answer` reasons are `not_detected`, `ambiguous`,
  `dropped:<low_score|big_box|not_top_n>`, `no_relation_found` (a relation that was not found is not "No"),
  `incomplete_scene`, `none_found`, `several_found`.
- Rules check: `python -m spvqa rules-check --data <val data> --test-manifest <test manifest> --out <dir>` writes
  `rules_check.json` (`note`, `split`, `rules_version`, `labels_rule_versions`, `pipeline_config_sha256`, `rules_route`,
  `n_rows`, `n_images`, `route_counts_by_type`, `parity`, `rounding_sensitivity`, `coverage_left_right_yes_no`).
  Val only, CPU, no models: `--split test`, rows not labelled `val` and images in the test manifest are refused.
  Every number is **agreement with rule labels, not accuracy**:
  - `parity`: each val row the router sends to the rules is answered from the scene rebuilt from the stored
    `meta/<id>.json` and compared with its label. 1.0 is expected; it checks the code against the label rules and
    says nothing about correctness (the same rules made the labels). `mismatches` lists up to 20. A rule
    `cannot_answer` on a labelled row counts as a mismatch. Exit codes: 0 only if parity is 1.0; 2 if parity is below
    1.0, if no row was rule-routed (`vacuous: true`: empty qa, `infer.rules_route: off`, nothing parses; parity is
    then meaningless), or if any image's `meta/<id>.json` is missing (`n_images_missing_meta`, also in
    `rounding_sensitivity` with `n_images_scanned`). If `prepare_data.manifest.json` in the data dir has a different
    `config_sha256` than `pipeline_config_sha256`, a `warnings` entry says so (nothing is refused).
  - `rounding_sensitivity`: relations recomputed from the rounded stored boxes/depths against the stored relations
    (scenes and relations that differ).
  - `coverage_left_right_yes_no`: every left/right yes/no question over ordered pairs of different detected classes of
    each val scene (dropped detections included, as in the rules): shares `answered`, `no_relation_found`,
    `ambiguous`, `dropped`, `not_detected`. It says how often the rules can answer at all, not how often they are right.
  - Not covered by this command (needs the models or a person): re-detection agreement, real-world accuracy (hand
    check), GPU latency and memory. Results and what was not run: `docs/evaluation/leftright-router.md`.
- Resume equivalence: a resumed run reproduces an uninterrupted one exactly at epoch boundaries only. Mid-epoch, the
  DataLoader draws its base seed from the torch RNG when the epoch's iterator is created, so a resumed epoch consumes
  one extra draw and dropout differs afterwards. (Chosen over seeding the loader generator: documenting is cheaper and
  the batch order itself is identical.)
