"""Regenerates tests/golden/build_qa_v2.json. Run ONLY while build_qa is intentionally unchanged
(it was generated before the qa.py helper extraction); a RULES_VERSION bump is the only reason to regenerate.

    python tests/make_golden_qa.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from qa_scenes import fixed_scenes, random_scene  # noqa: E402

from spvqa.data.qa import build_qa  # noqa: E402


def golden_output() -> list[list[dict]]:
    scenes = fixed_scenes() + [random_scene(s) for s in range(60)]
    return [build_qa(sc, f"img{i}", seed=i + 1) for i, sc in enumerate(scenes)]


if __name__ == "__main__":
    out = Path(__file__).parent / "golden" / "build_qa_v2.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(golden_output(), indent=1, sort_keys=True), encoding="utf-8")
    print(f"wrote {out}")
