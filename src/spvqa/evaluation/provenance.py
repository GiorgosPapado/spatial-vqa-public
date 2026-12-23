"""What a report was computed from: input sha256s, code commit (and whether the tree was dirty) and parameters.
Paths are written relative to the data root or the repo, never as host paths. Pure Python."""

from __future__ import annotations

import datetime
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from ..config import ROOT
from ..constants import DATA_ROOT_ENV
from ..lineage import file_sha256
from ..training.run import git_commit, git_dirty


def display_path(path: Path, data_root: Path | None = None) -> str:
    """'$SPATIAL_DATA_ROOT/...' or the repo-relative path; anything else is reduced to its file name."""
    p = Path(path).resolve()
    for base, prefix in ((data_root, f"${DATA_ROOT_ENV}/"), (ROOT, "")):
        if base is not None and p.is_relative_to(Path(base).resolve()):
            return prefix + p.relative_to(Path(base).resolve()).as_posix()
    return p.name


def digest_files(paths: Iterable[Path]) -> str:
    """One sha256 over (file name, file sha256) of many files, in name order."""
    h = hashlib.sha256()
    for p in sorted(paths, key=lambda p: p.name):
        h.update(f"{p.name} {file_sha256(p)}\n".encode())
    return h.hexdigest()


def provenance(
    files: Iterable[Path], params: dict[str, Any], data_root: Path | None = None, digests: dict[str, str] | None = None
) -> dict[str, Any]:
    """`files` that do not exist are listed as absent. `digests` adds combined hashes of many-file inputs."""
    inputs = {display_path(p, data_root): file_sha256(p) if Path(p).is_file() else "absent" for p in files}
    return {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "commit": git_commit(ROOT),
        "dirty": git_dirty(ROOT),
        "inputs": {**inputs, **(digests or {})},
        "parameters": params,
    }


def provenance_lines(prov: dict[str, Any]) -> list[str]:
    state = {True: "DIRTY tree: uncommitted changes, the commit does not describe the code", False: "clean tree"}
    lines = [
        "",
        "## Provenance",
        "",
        f"Generated {prov['generated_utc']}. Code commit `{prov['commit'] or 'unknown'}` "
        f"({state.get(prov['dirty'], 'tree state unknown')}).",
        "",
        "| Input | sha256 |",
        "|---|---|",
    ]
    lines += [f"| `{k}` | `{v}` |" for k, v in prov["inputs"].items()]
    return lines + ["", "Parameters:", "", "```json", json.dumps(prov["parameters"], sort_keys=True), "```"]
