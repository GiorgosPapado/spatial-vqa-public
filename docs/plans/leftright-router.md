## Plan: leftright-router (spatial-vqa)

Full form: it changes the inference path (`infer`), adds a question router and a second answer source, loads three models in one process, and needs an honest evaluation protocol.
Base: branch `leftright-router` off `flip-augmentation` once that is committed (open question 1). Code facts checked on 2026-12-18. Nothing has been run for this plan.

### Objective
`runs/full/checkpoint_best` is at chance on left/right (test yes_no left 0.47, right 0.50, `where` left/right 0.00; three fix attempts failed, `docs/evaluation/results-2026-12-18.md`). Decision (user, 2026-12-18): left/right is not fixed in the model. Instead, `infer` becomes hybrid. Questions that depend on left/right are answered by the same rule pipeline that produced the labels: detector + depth, then `build_scene`, then the QA rules. Every other question goes to BLIP as before. Every answer says where it came from (`rules`/`model`/`none`) and, for rules, which objects, boxes and depths it used. When the rules cannot answer honestly (object not detected, ambiguous, dropped, no relation found, unsupported wording or language), the result is an explicit `cannot_answer`/`unsupported`, never a guess.

### Framing
Decision supported: which source answers a user question. Unit: one (image, question). Target: the answer the rules at `RULES_VERSION` "2" would give (agreement with the rules, not real-world truth). Metrics: rule-route parity with stored labels (implementation check, 1.0 expected), coverage/`cannot_answer` rate, routed-to-model answers byte-equal to `evaluate`, and a small hand check (the only real-world number). Split: val only; **the test split and `runs/` are not touched**. Language: English templates only; Greek/Greeklish are recorded and refused. Platform: CPU for code and tests; real models on the RTX 3060 are NEEDS-HARDWARE.

### Design decisions (recommendations)
1. **What routes to rules** (config `infer.rules_route`, default `leftright`):
   - `leftright` (default): yes_no with `to the left of`/`to the right of`, `what_relation` with left/right, and **all** `where` questions. A `where` answer can contain a left/right clause, and that is only known after the scene is built (model `where` EM is 0.10 overall, 0.00 on left/right). yes_no above/below/front/behind (0.89-0.99), other `what_relation`, counts and `what_is_there` stay with the model.
   - `spatial`: all yes_no/where/what_relation go to rules. It is available but not the default, because the user's decision covers left/right only. `off`: the old behaviour (model only).
   - CLI `--route auto|rules|model` overrides the config per call (`model` reproduces today's `infer`).
2. **Parsing is the exact inverse of the `qa.py` templates.** Use anchored regexes built from `relations.PHRASE` (single source): `Is the <A> <phrase> the <B>?`, `What is <phrase> the <B>?`, `Where is the <A>?`, plus the count/`what_is_there` templates (recognised, sent to the model). Matching uses a normalised copy (NFC, lowercase, collapsed whitespace, optional final `?`); the source text is kept unchanged. `<A>`/`<B>` must be a display name of a COCO class (`text.display_name`). Use a static tuple in the new module, plus a test that it equals torchvision's `COCO_V1` categories (skipped when torchvision is absent). Anything else is not parsed.
3. **Paraphrases are refused, not guessed.** If the question is not a template and contains a left/right cue (`\bleft\b`, `\bright\b`, `leftmost`, `rightmost`, `left-hand`, …), the result is `unsupported` with route `none` and the reason "left/right questions are answered only in template form: Is the A to the left of the B? / Where is the A? / What is to the left of the B?". It is never sent to the model, because the model is at chance there. This accepts false positives such as "right now", which are listed in the docs. A non-template question without left/right cues goes to the model (today's behaviour) with `language: "und"`.
4. **Language.** Any Greek-script character (U+0370-03FF, U+1F00-1FFF) gives `unsupported`, `language: "el"` for every question type. It is not translated and not sent to BLIP (English-only). Greeklish is not enabled (no language contract). A short list of Greeklish left/right cues (`aristera`, `dexia`, `deksia`) is treated as a left/right cue and refused with `language: "und"`. Template matches record `language: "en"`.
5. **Answer semantics = label semantics** (the same rules as `build_qa`):
   - Uniqueness counts every detection, dropped ones included (as in `build_qa`). A named class seen 0 times gives `cannot_answer: not_detected` (evidence lists the classes that were detected). Seen more than once gives `cannot_answer: ambiguous` (evidence lists all instances with boxes). Seen once but dropped (`low_score`/`big_box`/`not_top_n`) gives `cannot_answer: dropped:<reason>`. Same class on both sides gives `ambiguous`.
   - yes_no: `(A,rel,B)` in `scene.relations` gives "Yes."; `(A,INVERSE[rel],B)` gives "No."; otherwise `cannot_answer: no_relation_found`. As in the labels, a relation that was not found is not treated as false. Evidence: both objects, `contained(a,b,p)` and `|depth difference|` against `depth_close`, so the user can see why.
   - where: the clauses `build_qa` would emit (relations to unique anchors, `max_where_clauses`); with no clause, `no_relation_found`.
   - what_relation: only if `scene.complete`, B is unique and exactly one subject with a different name exists (the `build_qa` gate). Otherwise `incomplete_scene` / `none_found` / `several_found` (with the candidates in evidence).
   - An incomplete scene still answers yes_no/where (as in the labels), with `complete: false` and a warning in the result.
6. **Reuse, no duplicated rule code.** The shared files `relations.py`/`assemble.py`/`detect.py`/`depth.py` are not edited (they are byte-identical with spatial-captioning). The scene comes from `assemble.analyse_image(image, detector, depth, RelationParams.from_config(cfg["relations"]))`. In `qa.py` (this repo only), a **pure refactor** extracts the name/uniqueness computation and the where-clause list into two helpers that `build_qa` and the answerer both call. `build_qa` output must be byte-identical (golden test). A parity property test then checks that every record `build_qa` emits for synthetic scenes is answered identically by the answerer.
7. **Backends are lazy and the device is explicit.** Nothing loads at import. `HybridAnswerer` builds the detector/depth/BLIP on first use only, so a left/right question never loads BLIP and a count question never loads Mask R-CNN/ZoeDepth. One `resolve_device(--device)` result is passed explicitly to all three (the detector/depth `device=` kwargs; the config `depth.device: null` is overridden for `infer`). `--device cuda` without a GPU fails as today. CUDA OOM while loading or running is re-raised with an actionable message (use `--device cpu`, free the GPU, measured peaks). Backends are built through the same helper `prepare-data` uses (extracted from `cli._prepare_data`), so thresholds, revision pin and `cache_dir` match the labels. Memory: detector + depth peaked at 2,204 MiB (DATA_CARD sanity run). BLIP base for inference is expected at about 1-1.5 GB (not measured), so it fits on 12 GB (and on 6 GB). Peak `max_memory_allocated` is recorded in the result on CUDA. Latency on CPU is not measured; it is reported in Phase 3.
8. **Provenance and determinism.** Every result carries `rules_version`, `pipeline_config_sha256` (the same dict and hash as `prepare-data`: `detector, depth, relations, qa, seed`, via one shared helper, so it can be compared with a labels manifest's `config_sha256`), the detector name, the depth `model_id`/`revision`, `checkpoint` (model route), `device` and `timings_s`. The rule route has no sampling. Fake backends give byte-identical repeats; real GPU repeats are NEEDS-HARDWARE (borderline thresholds can flip between CPU and GPU; the device is recorded).
9. **Mirror behaviour.** Use a test detector that finds coloured squares in the actual pixels (numpy), so mirroring the PIL image really moves the boxes. The rule answer to `Is the red to the left of the blue?` must invert on `ImageOps.mirror`, and the `where` answer must equal `training.augment.mirror_text` of the original (open question 1 if augment is not merged). Above/below answers must not change.
10. **Output.** `infer` prints the answer on line 1 (scripts keep working) and `source: rules | objects: cup#0 [x0,y0,x1,y1] d=2.1m, bowl#2 [...]` (or `source: model`, or the reason) on line 2. `--json` prints the full `InferResult` (question source text, language, parsed, route, status, answer, reason, evidence, provenance, warnings).

### Honest evaluation (what each number means)
- **Parity on val (implementation check, tautological):** rebuild the scene from the stored `meta/<id>.json` (stored relations, not recomputed) and answer every val row that the router would send to rules. It must equal the label 100%. This proves the code matches the label rules; it says nothing about accuracy. Also report how many relations change when recomputed from the rounded stored boxes/depths (rounding sensitivity).
- **Re-detection agreement (NEEDS-HARDWARE):** the full pipeline on 200 seeded val images with rule-routed rows. Agreement with labels measures pipeline reproducibility, not accuracy.
- **Coverage:** for every val scene, all yes_no left/right questions over pairs of detected classes. Report the shares answered / `no_relation_found` / `ambiguous` / `dropped` / `not_detected`. This is how often the rules can answer at all.
- **No regression:** questions routed to the model give answers byte-equal to `evaluate`'s `predictions_val.jsonl` (same `generate_answers`). No combined "hybrid EM" headline: if it is shown, the rule part is labelled "= labels by construction".
- **Real-world accuracy:** only from a hand check. 40 rule-route left/right answers on seeded val images (excluding the 10 already checked), judged against the image: correct / detector error / rule error / unclear, with Wilson CI. This also gives the detector-error rate. The owner does it; no test images.

### Reuse audit
- Reuse: `relations.{PHRASE,INVERSE,RELATIONS,RULES_VERSION,RelationParams,Scene,SceneObject,contained}`, `assemble.{analyse_image,config_sha256}`, `detect.build_detector`, `depth.build_depth_estimator`, `qa.build_qa` (+ extracted helpers), `text.display_name`, `generate.{resolve_device,load_checkpoint,generate_answers}`, `flip_diag.check_val_only` (val-only guard), `training.augment.mirror_text`, the `tests/tiny_blip.py` + `test_evaluation.py` env fixtures and the fake detector/depth pattern in `test_cli.py`.
- Nothing exists for question parsing, scene-from-meta, a rule answerer, routing or a val-only rules report, so these are new.

### File structure
```
src/spvqa/data/qa.py                 modify: pure refactor, extract name/unique + where-clause helpers
src/spvqa/data/qa_parse.py           new: COCO names, template regexes from PHRASE, cues, language tag, parse()
src/spvqa/data/qa_answer.py          new: answer_from_scene(), scene_from_meta(), RuleAnswer (pure, no torch)
src/spvqa/evaluation/hybrid.py       new: InferResult, route policy, HybridAnswerer (lazy backends, OOM message)
src/spvqa/evaluation/rules_check.py  new: val-only parity / rounding / coverage report -> rules_check.json
src/spvqa/evaluation/run.py          modify: infer() delegates to HybridAnswerer, returns InferResult
src/spvqa/cli.py                     modify: infer --route/--json/--config; shared backend + pipeline-config helpers; rules-check
configs/default.yaml                 modify: infer: {rules_route: leftright}
tests/test_qa_parse.py               new: accepted / rejected / language tables
tests/test_qa_answer.py              new: known answers, reasons, parity with build_qa, golden build_qa
tests/test_hybrid.py                 new: routing, lazy-load spies, mirror test, provenance, CLI smoke
tests/test_rules_check.py            new: parity = 1.0 on fixture meta, test split refused
docs/EVAL.md, docs/MODEL_CARD.md, docs/DATA_CARD.md, README.md   modify
docs/evaluation/leftright-router.md  new (Phase 3 runbook result)
```

### Data flow
question (source text) → `parse` (normalised copy, language, type, relation, names) → route policy → **rules**: PIL image → `analyse_image` (detector + depth, lazy) → Scene → `answer_from_scene` → InferResult(source=rules, evidence) | **model**: `generate_answers` (lazy BLIP) → InferResult(source=model) | **none**: unsupported/cannot_answer with reason.

### Contracts touched
No `contracts/` directory; the docs act as the contracts. Data: none (labels, `qa.jsonl` and `RULES_VERSION` are unchanged). Inference: the `infer` output gains line 2 and `--json` `InferResult`; `infer()` returns `InferResult` instead of `str` (callers: cli only). Eval: new `rules_check.json`. Config: `infer.rules_route`.

### Implementation order
Every phase loads the `code-quality` and `ml-python` rules, the `testing` skill and `backend-conventions/references/ml-pipelines.md`. Phase 1 also loads the `multilingual` rule; Phase 2 also loads `computer-vision` → `inference-and-serving.md`. All phases run on CPU.

**Phase 1: parser and rule answerer (pure).** Files: `qa.py`, `qa_parse.py`, `qa_answer.py`, `tests/test_qa_parse.py`, `tests/test_qa_answer.py`.
- [ ] Refactor first: golden `build_qa` output for the `test_qa.py` scenes (committed before the change) is byte-identical after it; existing tests pass.
- [ ] Accepted: `Is the cup to the left of the bowl?`, `is the  wine glass to the right of the dining table` (case/space/no `?`), `Where is the pair of scissors?`, `What is to the right of the traffic light?`, all relations, all count templates (type only).
- [ ] Rejected → unsupported with a left/right reason: `Is the cup on the left of the bowl?`, `Is the cup left of the bowl?`, `Which object is leftmost?`, `What is on the right side?`, `Is the cup to the left of the bowls?` (unknown name). Greek `Είναι το φλιτζάνι αριστερά από το μπολ;` → `el`. Greeklish `einai to flitzani aristera apo to mpol?` → refused, `und`. The source text is kept unchanged in every case. Words like `bright`/`light`/`upright` are not cues.
- [ ] Known answers on synthetic scenes for every reason in decision 5 (Yes, No, not_detected, ambiguous via a dropped duplicate, dropped:low_score, no_relation_found via `contained` and via depth ≥ `depth_close`, incomplete_scene, several_found).
- [ ] Parity property: for ≥ 200 seeded random scenes, every `build_qa` yes_no/where/what_relation record is answered with exactly its label.
- [ ] No torch/PIL import in either module (import spy).

**Phase 2: hybrid answerer and `infer`.** Files: `hybrid.py`, `evaluation/run.py`, `cli.py`, `configs/default.yaml`, `tests/test_hybrid.py`, `tests/test_evaluation.py` (infer smoke stays green).
- [ ] Importing `spvqa.cli`/`evaluation.hybrid` constructs no backend (spy on the factories).
- [ ] Routing table test per `rules_route` (leftright/spatial/off) and `--route`; a left/right question never builds BLIP, and a count question never builds the detector or depth.
- [ ] Mirror test (decision 9) with the coloured-square detector and a constant fake depth: left/right inverts, `where` equals `mirror_text`, above/below unchanged.
- [ ] Model-routed answers equal `generate_answers` for the same inputs (tiny BLIP).
- [ ] `pipeline_config_sha256` equals the hash `prepare-data` writes for the same config (shared helper test); repeats are byte-identical.
- [ ] The device is passed to all three backends; `--device cuda` without CUDA gives an actionable error; a simulated OOM gives the actionable message.
- [ ] CLI smoke on CPU (tiny BLIP + fakes): two-line output, `--json` validates the `InferResult` keys, `--route model` keeps the old answer, a missing image raises.

**Phase 3: rules-check, docs, runbook.** Files: `rules_check.py`, `cli.py`, `tests/test_rules_check.py`, docs.
- [ ] `rules-check --data <val> --test-manifest <m> --out <dir>` writes `rules_check.json`: parity, rounding sensitivity, coverage shares, route counts by type, `rules_version`, `pipeline_config_sha256`, `note: "agreement with rule labels, not accuracy"`. Test-split rows or manifest images are refused (`check_val_only`). Fixture parity = 1.0.
- [ ] Docs: EVAL.md (router, output schema, what each number means), MODEL_CARD.md (limitation + workaround, rule answers inherit detector errors), DATA_CARD.md (rules also run at inference), README (`infer` example and `--json`).
- [ ] NEEDS-HARDWARE runbook: `rules-check` on the real val data (CPU is enough). `infer` on 5 val images × 3 routes on the RTX 3060 with peak memory and latency, and once on CPU for latency. Re-detection agreement on 200 val images. Record everything in `docs/evaluation/leftright-router.md`. The 40-answer hand check is owner work; report it as not done until it is done.
- [ ] Each phase: `make lint`, `make test-unit`, `git diff --check` clean; mypy reported as not run (no config).

### Risks
- Detector errors become answers (wrong class, duplicates, missed objects; the hand check found 1/10 images ruined). Mitigation: uniqueness over all detections, explicit `cannot_answer`, evidence boxes, documented in MODEL_CARD.
- Low coverage: left/right needs similar depth and vertical proximity, so many pairs get `no_relation_found`. Mitigation: measured and reported, never filled in by the model.
- Template drift between `qa.py` and the parser. Mitigation: regexes built from `PHRASE`, the parity property test, and shared helpers.
- CPU/GPU threshold flips. Mitigation: the device is recorded and re-detection agreement is measured.
- Over-refusal of "right" in other senses. Mitigation: documented; open question 3.
- Misreading parity as accuracy. Mitigation: a `note` in every report and wording in EVAL/MODEL_CARD.

### Reviews
`mlforge:ml-systems-reviewer` on Phases 1-2 (inference path, label-rule parity, lazy loading, device handling). Run `/mlforge:portability-check` once after Phase 2, because the device is now passed to the detector and depth backends (CPU/CUDA).

### Not run / not verified by this plan
No code exists and nothing was run. The memory figure (2,204 MiB detector + depth) comes from the DATA_CARD sanity run; BLIP inference memory, CPU latency, GPU repeatability of rule answers, real-detector coverage and the hand check are unmeasured. The test split stays unscored and `runs/` is untouched.

### Open questions
1. Base this on `flip-augmentation` after it is committed (recommended, it reuses `mirror_text`), or on `main` with the mirror expectations hard-coded in the test?
2. Default route `leftright` (left/right yes_no + what_relation + all `where`), or `spatial` (all spatial types to rules)?
3. Non-template questions with a left/right cue: refuse (recommended), or send them to the model with a "chance-level" warning?
4. Greek-script questions: refuse for all types (recommended), or send non-left/right ones to BLIP?
5. COCO class vocabulary: static tuple with a torchvision equality test (recommended), or read from the active detector at runtime?
6. Hand check size: 40 left/right rule answers on val (recommended), and who judges?
7. Is the two-line text output plus `--json` fine, or should `--json` be the default?

On approval, the `mlforge:developer` agent builds this one phase at a time.
