"""Flip augmentation helpers: the left/right text mirror, its agreement with the relation rules on mirrored boxes, and
the per-image flip decision. Pure Python (no torch, no model). Run: python -m pytest tests/test_augment.py"""

import random
import re

import pytest

from spvqa.data.qa import build_qa
from spvqa.data.relations import INVERSE, RelationParams, SceneObject, build_scene
from spvqa.data.text import display_name
from spvqa.training.augment import MIRROR_VERSION, flip_for, mirror_pair, mirror_text

CHANGED = [
    ("Is the cup to the left of the bowl?", "Is the cup to the right of the bowl?"),
    ("Is the cup to the right of the bowl?", "Is the cup to the left of the bowl?"),
    ("What is to the left of the cup?", "What is to the right of the cup?"),
    ("To the left of the person and below the person.", "To the right of the person and below the person."),
    (
        "To the left of the bowl and to the right of the cup.",
        "To the right of the bowl and to the left of the cup.",
    ),
    ("Above the plate and to the right of the cup.", "Above the plate and to the left of the cup."),
]
UNCHANGED = [
    "Yes.",
    "No.",
    "A cup.",
    "2.",
    "What is there?",
    "Where is the traffic light?",
    "Is the cup above the bowl?",
    "A bright light, an upright piano.",
]
REJECTED = ["Is the cup left of the bowl?", "TO THE LEFT OF THE BOWL.", "the right side", "Is the cup right of it?"]


@pytest.mark.parametrize(("src", "want"), CHANGED)
def test_mirror_text_known_answers(src, want):
    assert mirror_text(src) == want


@pytest.mark.parametrize("src", UNCHANGED)
def test_mirror_text_leaves_other_text_alone(src):
    assert mirror_text(src) == src


@pytest.mark.parametrize("src", REJECTED)
def test_mirror_text_rejects_template_drift(src):
    with pytest.raises(ValueError, match="cannot mirror"):
        mirror_text(src)


def test_mirror_pair_keeps_other_fields_and_does_not_mutate():
    rec = {"image_id": "a", "type": "where", "question": "Where is the cup?", "answer": "To the left of the bowl."}
    out = mirror_pair(rec)
    assert out == {**rec, "answer": "To the right of the bowl."}
    assert rec["answer"] == "To the left of the bowl."
    assert MIRROR_VERSION == 1


def _scene(rng: random.Random, mirrored: bool, spec: list) -> tuple:
    width, height = 200, 100
    objs = []
    for uid, (label, x0, y0, w, h, depth) in enumerate(spec):
        x1 = x0 + w
        box = (width - x1, y0, width - x0, y0 + h) if mirrored else (x0, y0, x1, y0 + h)
        objs.append(SceneObject(uid, label, tuple(map(float, box)), float(w * h), depth))
    return build_scene(objs, width, height, RelationParams())


def _random_spec(rng: random.Random) -> list:
    labels = rng.sample(["cup", "bowl", "plate", "fork", "knife", "bottle"], 4)
    return [
        (
            lab,
            rng.randrange(0, 140),
            rng.randrange(0, 70),
            rng.randrange(8, 50),
            rng.randrange(8, 30),
            rng.choice([1.0, 2.5, 4.0, 7.0]),
        )
        for lab in labels
    ]


def _scenes():
    for seed in range(60):
        rng = random.Random(seed)
        spec = _random_spec(rng)
        yield seed, _scene(rng, False, spec), _scene(rng, True, spec)


def test_rules_on_mirrored_boxes_equal_the_original_with_left_right_swapped():
    n_lr = 0
    for seed, orig, mirr in _scenes():
        swapped = sorted(
            ((r.subj, INVERSE[r.rel] if r.rel in ("left", "right") else r.rel, r.obj) for r in orig.relations),
            key=lambda t: (t[0], t[2], t[1]),
        )
        assert sorted(((r.subj, r.rel, r.obj) for r in mirr.relations), key=lambda t: (t[0], t[2], t[1])) == swapped, (
            f"scene seed {seed}: mirrored relations differ from the swapped originals"
        )
        n_lr += sum(r.rel in ("left", "right") for r in orig.relations)
    assert n_lr > 20, "synthetic scenes must actually contain left/right relations"


def test_where_and_what_relation_records_equal_mirror_pair_of_the_original():
    n = 0
    for seed, orig, mirr in _scenes():
        a, b = build_qa(orig, "im", seed), build_qa(mirr, "im", seed)
        for kind in ("where", "what_relation"):
            want = sorted((mirror_pair(r) for r in a if r["type"] == kind), key=lambda r: (r["question"], r["answer"]))
            got = sorted((r for r in b if r["type"] == kind), key=lambda r: (r["question"], r["answer"]))
            assert got == want, f"scene seed {seed}: {kind} records differ from mirror_pair of the original"
            n += len(want)
    assert n > 20


def test_every_mirrored_yes_no_record_is_true_under_the_mirrored_relations():
    pat = re.compile(r"^Is the (.+?) (to the left of|to the right of|above|below|in front of|behind) the (.+)\?$")
    phrase = {
        "to the left of": "left",
        "to the right of": "right",
        "above": "above",
        "below": "below",
        "in front of": "front",
        "behind": "behind",
    }
    checked = 0
    for seed, orig, mirr in _scenes():
        uid = {display_name(o.label): o.uid for o in orig.used}
        facts = {(r.subj, r.rel, r.obj) for r in mirr.relations}
        for rec in (mirror_pair(r) for r in build_qa(orig, "im", seed) if r["type"] == "yes_no"):
            subj, rel, obj = pat.match(rec["question"]).groups()
            fact = (uid[subj], phrase[rel], uid[obj])
            if rec["answer"] == "Yes.":
                assert fact in facts, f"scene seed {seed}: {rec['question']} is Yes but not in the mirrored relations"
            else:  # a No is the opposite of a found relation: the inverse must hold in the mirror
                assert (fact[2], fact[1], fact[0]) in facts or (fact[0], INVERSE[fact[1]], fact[2]) in facts
            checked += 1
    assert checked > 20


def test_mirror_text_is_an_involution_over_the_fixture_qa():
    texts = {t for _, orig, _ in _scenes() for r in build_qa(orig, "im", 1) for t in (r["question"], r["answer"])}
    assert any("to the left of" in t for t in texts) and any("to the right of" in t for t in texts)
    assert all(mirror_text(mirror_text(t)) == t for t in texts)


def test_flip_for_is_deterministic_and_depends_on_epoch_and_image():
    ids = [f"img{i}" for i in range(200)]
    a = [flip_for(42, 0, i, 0.5) for i in ids]
    assert a == [flip_for(42, 0, i, 0.5) for i in reversed(ids[::-1])]
    assert [flip_for(42, 0, i, 0.5) for i in reversed(ids)] == a[::-1]  # no dependence on call order
    assert a != [flip_for(42, 1, i, 0.5) for i in ids], "epoch must change the decision"
    assert a != [flip_for(43, 0, i, 0.5) for i in ids], "seed must change the decision"


def test_flip_for_rate_and_edges():
    ids = [f"id{i}" for i in range(10_000)]
    for p in (0.25, 0.5):
        rate = sum(flip_for(7, 3, i, p) for i in ids) / len(ids)
        assert abs(rate - p) < 0.03, f"flip rate {rate} for p={p}"
    assert not any(flip_for(7, 3, i, 0.0) for i in ids)
    assert all(flip_for(7, 3, i, 1.0) for i in ids)


@pytest.mark.parametrize("p", [-0.1, 1.5])
def test_flip_for_rejects_probabilities_outside_unit_interval(p):
    with pytest.raises(ValueError, match="within"):
        flip_for(1, 0, "a", p)
