from collections import Counter

from spvqa.data.qa import QAConfig, build_qa
from spvqa.data.relations import RULES_VERSION, RelationParams, SceneObject, build_scene

P = RelationParams()


def o(uid, label, box, depth=3.0, score=0.9):
    return SceneObject(uid, label, box, (box[2] - box[0]) * (box[3] - box[1]), depth, score)


def two():
    return build_scene([o(0, "cup", (200, 0, 300, 100)), o(1, "bowl", (0, 0, 100, 100))], 640, 480, P)


def qa(scene, seed=1, cfg=None):
    return [(x["question"], x["answer"]) for x in build_qa(scene, "img", seed, cfg)]


def test_original_templates_for_two_objects():
    got = qa(two())
    assert ("What is there?", "A cup, a bowl.") in got
    assert ("How many cups are there?", "1.") in got
    assert ("How many objects are there?", "2.") in got
    assert ("What is to the right of the bowl?", "A cup.") in got
    assert ("What is to the left of the cup?", "A bowl.") in got
    assert ("Where is the cup?", "To the right of the bowl.") in got


def test_yes_no_balanced_with_opposite_relations_only():
    items = build_qa(two(), "img", 3)
    yn = [(x["question"], x["answer"]) for x in items if x["type"] == "yes_no"]
    assert Counter(a for _, a in yn) == Counter({"Yes.": 2, "No.": 2})
    truth = {"Is the cup to the right of the bowl?", "Is the bowl to the left of the cup?"}
    for q, a in yn:
        assert (a == "Yes.") == (q in truth)


def test_deterministic_given_seed():
    sc = two()
    assert qa(sc, 5) == qa(sc, 5)


def test_same_class_questions_are_not_asked():
    sc = build_scene([o(0, "cup", (200, 0, 300, 100)), o(1, "cup", (0, 0, 100, 100)),
                      o(2, "bowl", (0, 300, 100, 400))], 640, 480, P)
    questions = [q for q, _ in qa(sc)]
    assert not any("the cup?" in q for q in questions)
    assert "How many cups are there?" in questions


def test_where_has_one_answer_per_question():
    sc = build_scene([o(0, "cup", (200, 200, 300, 300)), o(1, "bowl", (0, 200, 100, 300)),
                      o(2, "plate", (200, 0, 300, 100))], 640, 480, P)
    where = [q for q, _ in qa(sc) if q.startswith("Where")]
    assert len(where) == len(set(where))
    ans = dict(qa(sc))["Where is the cup?"]
    assert ans == "To the right of the bowl and below the plate."


def test_no_counts_when_objects_were_dropped():
    objs = [o(0, "cup", (200, 0, 300, 100)), o(1, "bowl", (0, 0, 100, 100)), o(2, "fork", (0, 0, 10, 10), score=0.4)]
    sc = build_scene(objs, 640, 480, P)
    assert not sc.complete
    questions = [q for q, _ in qa(sc)]
    assert "What is there?" not in questions and "How many objects are there?" not in questions
    assert "Where is the cup?" in questions


def test_dropped_object_of_same_class_makes_class_ambiguous():
    objs = [o(0, "cup", (200, 0, 300, 100)), o(1, "bowl", (0, 0, 100, 100)), o(2, "cup", (0, 0, 10, 10), score=0.4)]
    questions = [q for q, _ in qa(build_scene(objs, 640, 480, P))]
    assert not any(q.startswith("Where") for q in questions)


def test_single_object_and_no_relation_images():
    assert ("What is there?", "A cup.") in qa(build_scene([o(0, "cup", (0, 0, 50, 50))], 640, 480, P))
    none = build_scene([o(0, "a", (0, 0, 100, 100)), o(1, "b", (10, 10, 90, 90))], 640, 480, P)
    assert qa(none) == [] and qa(none, cfg=QAConfig(require_relations=False)) != []


def test_plural_count_answer():
    sc = build_scene([o(0, "person", (0, 0, 50, 50)), o(1, "person", (200, 0, 250, 50))], 640, 480, P)
    got = qa(sc)
    assert ("What is there?", "2 people.") in got and ("How many people are there?", "2.") in got


def test_every_record_has_version_language_and_complete_flag():
    items = build_qa(two(), "img", 1)
    assert items and all(x["language"] == "en" and x["rule_version"] == RULES_VERSION and x["complete"] is True
                         for x in items)


def test_incomplete_scene_gates_what_relation_but_flags_where_and_yes_no():
    objs = [o(0, "cup", (200, 0, 300, 100)), o(1, "bowl", (0, 0, 100, 100)), o(2, "fork", (0, 0, 10, 10), score=0.4)]
    items = build_qa(build_scene(objs, 640, 480, P), "img", 1)
    types = {x["type"] for x in items}
    assert not types & {"what_relation", "what_is_there", "count_class", "count_total"}
    assert {"where", "yes_no"} <= types
    assert all(x["complete"] is False for x in items)
