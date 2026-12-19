"""Question parser: the exact inverse of the templates in qa.py. Pure text, no torch, numpy or PIL.

Template questions are recognised on a normalised COPY (NFC, lower case, collapsed whitespace, optional final '?');
the source text is never changed. Anything that is not a template is either

* 'unsupported': Greek script (language 'el', never translated), or a left/right question in free wording
  (the model is at chance there, so it is refused instead of guessed), or
* 'free': any other English-looking question, sent to the model unchanged (language 'und').

Object names must be display names of the 80 COCO classes (the detector vocabulary).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

from .relations import PHRASE
from .text import display_name, plural

# Fixed copy of the 80 COCO class names (tests/test_qa_parse.py compares it with torchvision's COCO_V1 list).
COCO_CLASSES = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
)
NAMES = frozenset(display_name(c) for c in COCO_CLASSES)
_PLURAL_TO_NAME = {plural(n): n for n in NAMES}
_PHRASE_TO_REL = {p: r for r, p in PHRASE.items()}

REFUSAL_LEFT_RIGHT = (
    "left/right questions are answered only in template form: "
    "Is the A to the left of the B? / Where is the A? / What is to the left of the B? "
    "(A and B are COCO object names in display form, e.g. 'pair of scissors', 'ski')"
)
REFUSAL_GREEK = "Greek questions are not supported (English templates only); the text is not translated."

_PHRASES = "|".join(re.escape(p) for p in sorted(PHRASE.values(), key=len, reverse=True))
_YES_NO = re.compile(rf"^is the (?P<a>.+?) (?P<phrase>{_PHRASES}) the (?P<b>.+)$")
_WHAT_REL = re.compile(rf"^what is (?P<phrase>{_PHRASES}) the (?P<b>.+)$")
_WHERE = re.compile(r"^where is the (?P<a>.+)$")
_COUNT_CLASS = re.compile(r"^how many (?P<plural>.+) are there$")
_GREEK = re.compile("[\u0370-\u03ff\u1f00-\u1fff]")
_LEFT_RIGHT_CUE = re.compile(
    r"\b(?:left|right)(?:wards?|most|-?hand(?:ed)?)?\b"
    r"|\b(?:which|what|that|this|other|same|opposite) sides?\b|\bsides? of\b|\bon (?:the )?\w+ side\b"
    r"|\b(?:aristero|aristera|aristeros|dexio|dexia|dexi|dexios|deksio|deksia|deksi)\b"
    r"|\b(?:gauche|droite|izquierda|izquierdo|derecha|derecho)\b"
)
LEFT_RIGHT_WORD = re.compile(r"\b(?:left|right)\b")  # a left/right word in a MODEL answer (the model is at chance)

Kind = Literal["template", "free", "unsupported"]


@dataclass(frozen=True)
class ParsedQuestion:
    source: str  # the question exactly as given
    normalised: str
    kind: Kind
    language: str  # 'en' (template), 'el' (Greek script), 'und' (everything else)
    qtype: str  # yes_no | where | what_relation | what_is_there | count_class | count_total | other
    rel: str | None = None  # left/right/above/below/behind/front
    subject: str | None = None  # display name of A (yes_no, where)
    obj: str | None = None  # display name of B (yes_no, what_relation)
    count_name: str | None = None  # display name for count_class
    left_right: bool = False  # the template depends on left/right (or the wording refers to it)
    reason: str | None = None  # set when kind == 'unsupported'


def normalise(text: str) -> str:
    """NFC, lower case, collapsed whitespace, no trailing '?', '.' or '!'. A copy for matching only."""
    out = " ".join(unicodedata.normalize("NFC", text).lower().split())
    return re.sub(r"[?.!\s]+$", "", out)


def _template(source: str, norm: str) -> ParsedQuestion | None:
    def mk(qtype: str, **kw) -> ParsedQuestion:
        return ParsedQuestion(source, norm, "template", "en", qtype, **kw)

    if norm == "what is there":
        return mk("what_is_there")
    if norm == "how many objects are there":
        return mk("count_total")
    if (m := _COUNT_CLASS.match(norm)) and m["plural"] in _PLURAL_TO_NAME:
        return mk("count_class", count_name=_PLURAL_TO_NAME[m["plural"]])
    if (m := _YES_NO.match(norm)) and m["a"] in NAMES and m["b"] in NAMES:
        rel = _PHRASE_TO_REL[m["phrase"]]
        return mk("yes_no", rel=rel, subject=m["a"], obj=m["b"], left_right=rel in ("left", "right"))
    if (m := _WHAT_REL.match(norm)) and m["b"] in NAMES:
        rel = _PHRASE_TO_REL[m["phrase"]]
        return mk("what_relation", rel=rel, obj=m["b"], left_right=rel in ("left", "right"))
    if (m := _WHERE.match(norm)) and m["a"] in NAMES:
        return mk("where", subject=m["a"])
    return None


def parse(question: str) -> ParsedQuestion:
    norm = normalise(question)
    if _GREEK.search(question):
        return ParsedQuestion(question, norm, "unsupported", "el", "other", reason=REFUSAL_GREEK)
    found = _template(question, norm)
    if found is not None:
        return found
    if _LEFT_RIGHT_CUE.search(norm):
        return ParsedQuestion(question, norm, "unsupported", "und", "other", left_right=True, reason=REFUSAL_LEFT_RIGHT)
    return ParsedQuestion(question, norm, "free", "und", "other")
