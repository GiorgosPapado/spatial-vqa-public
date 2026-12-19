"""Hybrid `infer`: left/right (and `where`) questions are answered by the rule pipeline that produced the labels
(detector + depth -> Scene -> qa rules), every other question by BLIP. Each result says where it came from.

Nothing loads at import time. The detector, depth model and BLIP are built on first use only, through injected
factories, so a left/right question never loads BLIP and a count question never loads the detector or depth."""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace as _replace
from pathlib import Path
from typing import Any, Callable, Iterator

from ..data.qa_answer import ANSWERABLE, answer_from_scene
from ..data.qa_parse import LEFT_RIGHT_WORD, ParsedQuestion, parse

ROUTES = ("auto", "rules", "model")
RULES_ROUTES = ("leftright", "spatial", "off")
OOM_MESSAGE = (
    "GPU out of memory while {what} on {device}. Re-run with --device cpu, or free GPU memory (close other "
    "processes). Measured peak: detector + depth 2204 MiB (docs/DATA_CARD.md); BLIP inference is not measured."
)


@dataclass
class Factories:
    """Lazy backend constructors; each is called at most once, on first use."""

    detector: Callable[[], Any]
    depth: Callable[[], Any]  # may return None (no depth configured)
    model: Callable[[], tuple[Any, Any]]  # (BLIP model, processor)


@dataclass
class InferResult:
    question: str  # the source text, unchanged
    language: str  # en | el | und
    parsed: dict[str, Any]
    route: str  # requested: auto | rules | model
    source: str  # rules | model | none
    status: str  # answered | cannot_answer | unsupported
    answer: str | None = None
    reason: str | None = None
    objects: list[dict[str, Any]] = field(default_factory=list)
    evidence: dict[str, Any] = field(default_factory=dict)
    complete: bool | None = None
    warnings: list[str] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def choose_route(q: ParsedQuestion, route: str, rules_route: str) -> tuple[str, str | None]:
    """(source, why-none). `route=model` and `rules_route=off` reproduce the old model-only infer."""
    if route not in ROUTES:
        raise ValueError(f"route must be one of {ROUTES}, got {route!r}")
    if rules_route not in RULES_ROUTES:
        raise ValueError(f"infer.rules_route must be one of {RULES_ROUTES}, got {rules_route!r}")
    if route == "model" or (route == "auto" and rules_route == "off"):
        return "model", None
    if q.kind == "unsupported":
        return "none", q.reason
    answerable = q.kind == "template" and q.qtype in ANSWERABLE
    if route == "rules":
        if answerable:
            return "rules", None
        return "none", "the rules answer only yes_no, where and what_relation template questions"
    if answerable and (rules_route == "spatial" or q.left_right or q.qtype == "where"):
        return "rules", None
    return "model", None


def _is_oom(exc: BaseException) -> bool:
    return type(exc).__name__ == "OutOfMemoryError" or (
        isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()
    )


@contextmanager
def oom_guard(what: str, device: Any) -> Iterator[None]:
    """Turn a CUDA out-of-memory error into an actionable message (the original error stays as __cause__)."""
    try:
        yield
    except Exception as exc:
        if _is_oom(exc):
            raise RuntimeError(OOM_MESSAGE.format(what=what, device=device)) from exc
        raise


def _objects(evidence: dict[str, Any]) -> list[dict[str, Any]]:
    """Every object with a box that the rule looked at: the named ones, ambiguous instances, candidates."""
    found = list(evidence.get("objects", [])) + list(evidence.get("candidates", []))
    found += [i for i in evidence.get("instances", []) if "box" in i]
    return found


def _parsed_dict(q: ParsedQuestion) -> dict[str, Any]:
    return {
        "kind": q.kind,
        "qtype": q.qtype,
        "rel": q.rel,
        "subject": q.subject,
        "object": q.obj,
        "left_right": q.left_right,
        "normalised": q.normalised,
    }


class HybridAnswerer:
    def __init__(
        self,
        factories: Factories,
        *,
        params: Any,
        qa_cfg: Any,
        rules_route: str = "leftright",
        device: Any = "cpu",
        provenance: dict[str, Any] | None = None,
    ) -> None:
        self._f, self._params, self._qa_cfg = factories, params, qa_cfg
        self._rules_route, self._device = rules_route, device
        self._provenance = dict(provenance or {})
        self._built: dict[str, Any] = {}

    def _get(self, key: str, make: Callable[[], Any], what: str) -> Any:
        if key not in self._built:
            with oom_guard(what, self._device):
                self._built[key] = make()
        return self._built[key]

    def answer(self, image: Path, question: str, route: str = "auto") -> InferResult:
        if not Path(image).is_file():
            raise FileNotFoundError(f"image not found: {image}")
        q = parse(question)
        source, why = choose_route(q, route, self._rules_route)
        timings: dict[str, float] = {}
        base = InferResult(question, q.language, _parsed_dict(q), route, source, "answered")
        if source == "none":
            res = _replace(base, status="unsupported", reason=why)
        elif source == "rules":
            res = self._rules(base, q, Path(image), timings)
        else:
            res = self._model(base, Path(image), question, timings)
        res.provenance = self._provenance_for(source, timings)
        return res

    def _provenance_for(self, source: str, timings: dict[str, float]) -> dict[str, Any]:
        prov = dict(self._provenance, device=str(self._device), timings_s={k: round(v, 3) for k, v in timings.items()})
        if source in ("model", "none"):
            prov.pop("detector", None)
            prov.pop("depth", None)
        if source in ("rules", "none"):
            prov.pop("checkpoint", None)
        if str(self._device).startswith("cuda"):
            import torch

            prov["gpu_peak_mem_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        return prov

    def _rules(self, base: InferResult, q: ParsedQuestion, image: Path, timings: dict[str, float]) -> InferResult:
        from PIL import Image

        from ..data.assemble import analyse_image

        det = self._get("detector", self._f.detector, "loading the detector")
        depth = self._get("depth", self._f.depth, "loading the depth model")
        with oom_guard("running detection and depth", self._device), Image.open(image) as im:
            scene, _ = analyse_image(im, det, depth, self._params, timings)
        t0 = time.perf_counter()
        ra = answer_from_scene(scene, q, self._params, self._qa_cfg)
        timings["rules"] = time.perf_counter() - t0
        return _replace(
            base,
            status=ra.status,
            answer=ra.answer,
            reason=ra.reason,
            evidence=ra.evidence,
            objects=_objects(ra.evidence),
            complete=ra.complete,
            warnings=list(ra.warnings),
        )

    def _model(self, base: InferResult, image: Path, question: str, timings: dict[str, float]) -> InferResult:
        from .generate import generate_answers

        t0 = time.perf_counter()
        model, processor = self._get("model", self._f.model, "loading BLIP")
        with oom_guard("running BLIP", self._device):
            out = generate_answers(model, processor, [(image, question)], self._device, batch_size=1)[0]
        timings["model"] = time.perf_counter() - t0
        warnings = []
        if LEFT_RIGHT_WORD.search(out.lower()):
            warnings.append(
                "the model answered with left/right; it is at chance on left/right questions, do not rely on this answer"
            )
        return _replace(base, answer=out, warnings=warnings)


def _object_line(o: dict[str, Any]) -> str:
    text = f"{o['label']}#{o['uid']}"
    if "box" in o:
        text += " [" + ",".join(f"{v:g}" for v in o["box"]) + "]"
    if o.get("depth") is not None:
        text += f" d={o['depth']:g}m"
    return text


def format_text(res: InferResult) -> str:
    """Line 1: the answer (or the status and reason). Line 2: source, objects used, or the reason.
    Then one 'warning:' line per warning, and 'complete:' when the rules report it."""
    first = res.answer if res.answer is not None else f"[{res.status}] {res.reason}"
    if res.source == "rules":
        objs = ", ".join(_object_line(o) for o in res.objects) or "none"
        second = f"source: rules (detector+depth, may be wrong) | objects: {objs}"
        if res.status != "answered":
            second += f" | reason: {res.reason}"
    elif res.source == "model":
        second = "source: model"
    else:
        second = f"source: none | reason: {res.reason}"
    lines = [first, second]
    if res.complete is not None:
        lines.append(f"complete: {str(res.complete).lower()}")
    lines += [f"warning: {w}" for w in res.warnings]
    return "\n".join(lines)
