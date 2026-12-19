import pytest

from spvqa.data.qa_parse import COCO_CLASSES, NAMES, REFUSAL_LEFT_RIGHT, normalise, parse
from spvqa.data.relations import PHRASE
from spvqa.data.text import display_name, plural


def test_coco_vocabulary_matches_torchvision():
    pytest.importorskip("torchvision")
    from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights

    cats = MaskRCNN_ResNet50_FPN_Weights.COCO_V1.meta["categories"]
    official = [c for c in cats if c not in ("__background__", "N/A")]
    assert list(COCO_CLASSES) == official and len(COCO_CLASSES) == 80


@pytest.mark.parametrize(
    "text, qtype, rel, subject, obj",
    [
        ("Is the cup to the left of the bowl?", "yes_no", "left", "cup", "bowl"),
        ("is the  wine glass to the right of the dining table", "yes_no", "right", "wine glass", "dining table"),
        ("IS THE cup in front of the bowl?", "yes_no", "front", "cup", "bowl"),
        ("Is the cup above the bowl?", "yes_no", "above", "cup", "bowl"),
        ("Where is the pair of scissors?", "where", None, "pair of scissors", None),
        ("What is to the right of the traffic light?", "what_relation", "right", None, "traffic light"),
        ("What is behind the cup?", "what_relation", "behind", None, "cup"),
        ("What is there?", "what_is_there", None, None, None),
        ("How many objects are there?", "count_total", None, None, None),
        ("How many wine glasses are there?", "count_class", None, None, None),
    ],
)
def test_templates_are_accepted(text, qtype, rel, subject, obj):
    p = parse(text)
    assert (p.kind, p.language, p.source) == ("template", "en", text)
    assert (p.qtype, p.rel, p.subject, p.obj) == (qtype, rel, subject, obj)


def test_every_relation_and_every_name_round_trips():
    for rel, phrase in PHRASE.items():
        assert parse(f"Is the cup {phrase} the bowl?").rel == rel
        assert parse(f"What is {phrase} the bowl?").rel == rel
    for n in NAMES:
        assert parse(f"Where is the {n}?").subject == n
        assert parse(f"How many {plural(n)} are there?").count_name == n
    assert {display_name(c) for c in COCO_CLASSES} == set(NAMES)


def test_left_right_flag_only_for_left_right_templates():
    assert parse("Is the cup to the left of the bowl?").left_right
    assert parse("What is to the right of the cup?").left_right
    assert not parse("Is the cup above the bowl?").left_right


@pytest.mark.parametrize(
    "text",
    [
        "Is the cup on the left of the bowl?",
        "Is the cup left of the bowl?",
        "Which object is leftmost?",
        "What is on the right side?",
        "Is the cup to the left of the bowls?",
        "Is the cup on the right-hand side?",
        "einai to flitzani aristera apo to mpol?",
        "to flitzani einai dexia?",
        "Which object is the leftmost?",
        "Which is the rightmost object?",
        "Is the cup leftward of the bowl?",
        "Is the cup rightwards of the bowl?",
        "Which side is the cup on?",
        "What side of the bowl is the cup?",
        "to flitzani einai aristero?",
        "to flitzani einai dexio?",
        "to flitzani einai dexi?",
        "Le verre est-il a gauche du bol?",
        "La tasse est a droite?",
        "La taza esta a la izquierda?",
        "La taza esta a la derecha?",
        "Is the cup LEFT of the bowl??",
    ],
)
def test_left_right_paraphrases_are_refused_not_routed(text):
    p = parse(text)
    assert (p.kind, p.language, p.reason, p.source) == ("unsupported", "und", REFUSAL_LEFT_RIGHT, text)
    assert p.left_right


def test_greek_is_refused_with_language_recorded_and_not_translated():
    text = "Είναι το φλιτζάνι αριστερά από το μπολ;"
    p = parse(text)
    assert (p.kind, p.language, p.source) == ("unsupported", "el", text)
    assert "Greek" in (p.reason or "")
    assert parse("Πόσα αντικείμενα υπάρχουν;").language == "el"  # every type, not only left/right


@pytest.mark.parametrize(
    "text",
    [
        "Is the bright cup above the bowl?",
        "What is the light?",
        "Is it upright?",
        "What color is the cup?",
        "Is the cup to the above of the bowl?",
        "Is the bright light upright?",
        "What is the copyright?",
        "Is the cup brightly lit?",
    ],
)
def test_other_questions_go_to_the_model(text):
    p = parse(text)
    assert (p.kind, p.language, p.qtype, p.source) == ("free", "und", "other", text)


def test_normalise_keeps_source_untouched():
    assert normalise("  Is  the CUP\tabove the bowl ? ") == "is the cup above the bowl"
    assert normalise("Where is the cup??") == "where is the cup"
    assert normalise("Where is the cup ?!. ") == "where is the cup"
    assert parse("Where is the cup??").qtype == "where"
    assert parse("Where is the cup.").kind == "template"
    src = "Is  the cup above the bowl"
    assert parse(src).source == src
