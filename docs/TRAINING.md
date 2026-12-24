# Training guide: spatial-vqa

How to go from COCO annotations to a trained and scored checkpoint. Results are in
[evaluation/results-2026-12-23.md](evaluation/results-2026-12-23.md), the meaning of every metric in [EVAL.md](EVAL.md),
and the label rules in [DATA_CARD.md](DATA_CARD.md). `$R` below is the data root (`SPATIAL_DATA_ROOT`), a folder outside
git that holds `annotations/`, `images/`, `weights/` and `work/`.

## 1. Install (Windows, Python 3.12, NVIDIA GPU)

```powershell
py -3.12 -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -c constraints/ml-cu126.txt -e ".[dev,ml]" --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple
$env:SPATIAL_DATA_ROOT = "<data root>"; $R = $env:SPATIAL_DATA_ROOT
python -m spvqa info
```

BLIP and ZoeDepth are pinned to commit hashes (`model.revision` and `depth.revision` in `configs/default.yaml`).

## 2. Data

1. Download `http://images.cocodataset.org/annotations/annotations_trainval2014.zip` and put `instances_train2014.json`
   and `instances_val2014.json` in `$R\annotations\`.
2. Select the images (annotations only) and fetch just those. Each split has its own folder, so no flat folder can leak
   test images into training. Fetching again only downloads what is missing.

```powershell
python -m spvqa select-subset
python -m spvqa select-test --train-subset $R\work\subset_train.json --out $R\splits\test_val2014.json
python scripts\fetch_images.py --root $R
```

3. Make the labels (detector, depth model and rules; GPU). Try `--limit 50` first: 50 images took 142 s on an RTX 3060
   12 GB, about 2.8 s per image. Always pass `--subset` and `--split`.

```powershell
python -m spvqa prepare-data --images $R\images\train2014 --subset $R\work\subset_train.json --split train --out $R\work\qa_train
python -m spvqa prepare-data --images $R\images\val2014 --subset $R\work\subset_val.json --split val --out $R\work\qa_val
python -m spvqa prepare-data --images $R\images\test2014 --subset $R\splits\test_val2014.json --split test --out $R\work\qa_test
python -m spvqa qa-stats --data $R\work\qa_train
```

`prepare-data` resumes: an image is done when its `meta\<id>.json` exists. If the detector, depth, rule, question or seed
settings changed, it refuses the old folder, so use a new `--out`. Keep `depth.dtype: fp32`: fp16 gave NaN values or
errors of metres.

## 3. Train

The reported recipe is `optimized` with a frozen vision encoder, fp16 and 5 epochs. `configs/default.yaml` has
`epochs: 1`, so set the epochs explicitly.

```powershell
python -m spvqa train --data $R\work\qa_train --images $R\images\train2014 `
  --val-data $R\work\qa_val --val-images $R\images\val2014 `
  --out $R\runs\<new folder> --recipe optimized `
  --set epochs=5 --set images_per_batch=2 --set grad_accum=2 --set save_every=200
```

- For a smoke test add `--max-steps 8`. After an interruption add `--resume`.
- Memory: the reported run peaked at 8.1 GiB with 2 images per batch. On a 6 GB GPU that ran out of memory;
  `images_per_batch=1` with `grad_accum=4` worked and keeps 4 images per optimizer step.
- The `original_style` recipe copies the original script, inefficiencies included, and starts the decoder from `[CLS]`.
- The output folder holds `checkpoint_best` (best validation macro exact match), `checkpoint_last` and `metrics.json`.
  Weights never go into git.

## 4. Score

Choose everything on val. Then score a test split once, at the very end; `evaluate` refuses a second scoring without
`--force`. See [EVAL.md](EVAL.md) for the flags and
[evaluation/test-v2-preregistration.md](evaluation/test-v2-preregistration.md) for the exact command used.

## Rules to keep

- **Both test splits are spent.** Test v1 was scored on 2026-12-18 and test v2 on 2026-12-23. Draw a new split before
  reporting a new held-out number.
- Never mix label versions in one training set. A rule change needs a new version, and results before and after it are
  not comparable.
- The raw detection records are shared with
  [spatial-captioning](https://github.com/GiorgosPapado/spatial-captioning), which writes them. Their config hash is
  recorded in `raw_cache.config_sha256`; a record with another hash stops the run. Do not delete or rewrite that cache.
- Hand-check numbers come from one AI judge. They are not ground truth, and a hybrid score is not an accuracy.
