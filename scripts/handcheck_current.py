"""Prepare (not judge) a hand-check sheet of the labels as they are: a seeded sample of all where / yes_no questions
of a val folder, with the same sheet and rendered images as the R1 check (evaluation/uniqueness.py). Val only; the
data folder and the raw records are only read.

    python scripts/handcheck_current.py --data <qa_val> --images <val2014> --raw-dir <dir> \
        --out <new sheet folder's parent> --name <folder> --test-manifest <path> [--test-manifest <path> ...]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from spvqa.config import load_config
from spvqa.data.raw_cache import RawCache
from spvqa.evaluation import uniqueness as u
from spvqa.evaluation.flip_diag import check_val_only


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split(":")[0])
    for name in ("--data", "--images", "--raw-dir", "--out", "--name"):
        parser.add_argument(name, required=True)
    parser.add_argument("--test-manifest", action="append", required=True, help="refuse its images; repeatable")
    parser.add_argument("--n", type=int, default=100)
    args = parser.parse_args()

    cfg = load_config(None)
    data = Path(args.data)
    rows = u.read_qa(data)
    for manifest in args.test_manifest:
        check_val_only(rows, "val", Path(manifest), "handcheck_current")
    records = [{**r, "admitted": []} for r in rows if r["type"] in u.HAND_TYPES]
    cache = RawCache(Path(args.raw_dir), cfg["raw_cache"]["config_sha256"])
    sample = u.Sample(args.name, args.n)
    seed = int(cfg.get("seed", 42))
    print(u.hand_check(data, sample, seed, cache, Path(args.images), Path(args.out), records))


if __name__ == "__main__":
    main()
