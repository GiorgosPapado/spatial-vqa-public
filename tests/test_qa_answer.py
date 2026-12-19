import json
import subprocess
import sys
from pathlib import Path

import pytest
from qa_scenes import COCO_LABELS, obj, random_scene

from spvqa.data.qa import QAConfig, build_qa
from spvqa.data.qa_answer import RuleAnswer, answer_from_scene, scene_from_meta
from spvqa.data.qa_parse import parse
from spvqa.data.relations import RelationParams, build_scene, scene_to_dict

P = RelationParams()
ROOT = Path(__file__).parent


def ask(scene, text):
    return answer_from_scene(scene, parse(text), P)


def scene(*objs, w=640, h=480):
    return build_scene(list(objs), w, h, P)


def test_build_qa_is_byte_identical_to_the_golden_copy():
    sys.path.insert(0, str(ROOT))
    from make_golden_qa import golden_output

    golden = json.loads((ROOT / "golden" / "build_qa_v2.json").read_text(encoding="utf-8"))
    assert json.loads(json.dumps(golden_output(), sort_keys=True)) == golden


def test_yes_no_yes_and_no():
    sc = scene(obj(0, "cup", (200, 0, 300, 100)), obj(1, "bowl", (0, 0, 100, 100)))
    yes = ask(sc, "Is the cup to the right of the bowl?")
    assert (yes.status, yes.answer, yes.reason) == ("answered", "Yes.", None)
    assert yes.evidence["relations_found"] == ["right"] and len(yes.evidence["objects"]) == 2
    assert yes.evidence["contained"] is False and yes.evidence["depth_difference"] == 0.0
    assert ask(sc, "Is the cup to the left of the bowl?").answer == "No."


def test_not_detected_lists_what_was_seen():
    sc = scene(obj(0, "cup", (200, 0, 300, 100)), obj(1, "bowl", (0, 0, 100, 100)))
    r = ask(sc, "Is the cup to the left of the fork?")
    assert (r.status, r.answer, r.reason) == ("cannot_answer", None, "not_detected")
    assert r.evidence["detected_classes"] == ["bowl", "cup"]


def test_ambiguous_via_a_dropped_duplicate_and_via_two_used():
    sc = scene(
        obj(0, "cup", (200, 0, 300, 100)), obj(1, "bowl", (0, 0, 100, 100)), obj(2, "cup", (0, 0, 10, 10), score=0.4)
    )
    r = ask(sc, "Is the cup to the right of the bowl?")
    assert r.reason == "ambiguous" and len(r.evidence["instances"]) == 2 and not r.complete and r.warnings
    two = scene(obj(0, "cup", (200, 0, 300, 100)), obj(1, "cup", (0, 0, 100, 100)))
    assert ask(two, "Where is the cup?").reason == "ambiguous"


def test_same_class_on_both_sides_is_ambiguous():
    sc = scene(obj(0, "cup", (200, 0, 300, 100)), obj(1, "bowl", (0, 0, 100, 100)))
    assert ask(sc, "Is the cup to the left of the cup?").reason == "ambiguous"


def test_dropped_object_gives_its_reason():
    sc = scene(
        obj(0, "cup", (200, 0, 300, 100)), obj(1, "bowl", (0, 0, 100, 100)), obj(2, "fork", (0, 0, 10, 10), score=0.4)
    )
    r = ask(sc, "Is the fork to the left of the cup?")
    assert r.reason == "dropped:low_score" and r.warnings


def test_no_relation_found_when_contained_and_when_depth_is_far():
    inside = scene(obj(0, "cup", (110, 110, 140, 140)), obj(1, "dining table", (0, 0, 300, 300)))
    r = ask(inside, "Is the cup to the left of the dining table?")
    assert r.reason == "no_relation_found" and r.evidence["contained"] is True
    far = scene(obj(0, "cup", (200, 0, 300, 100), depth=1.0), obj(1, "bowl", (0, 0, 100, 100), depth=6.0))
    r = ask(far, "Is the cup to the right of the bowl?")
    assert r.reason == "no_relation_found"
    assert r.evidence["depth_difference"] == 5.0 and r.evidence["depth_close"] == P.depth_close


def test_where_answer_and_no_relation():
    sc = scene(
        obj(0, "cup", (200, 200, 300, 300)), obj(1, "bowl", (0, 200, 100, 300)), obj(2, "knife", (200, 0, 300, 100))
    )
    r = ask(sc, "Where is the cup?")
    assert r.answer == "To the right of the bowl and below the knife." and len(r.evidence["clauses"]) == 2
    alone = scene(obj(0, "cup", (0, 0, 50, 50)))
    assert ask(alone, "Where is the cup?").reason == "no_relation_found"


def test_what_relation_answer_and_reasons():
    sc = scene(obj(0, "cup", (200, 0, 300, 100)), obj(1, "bowl", (0, 0, 100, 100)))
    assert ask(sc, "What is to the right of the bowl?").answer == "A cup."
    assert ask(sc, "What is above the bowl?").reason == "none_found"
    several = scene(
        obj(0, "cup", (200, 0, 300, 100)), obj(1, "bowl", (0, 0, 100, 100)), obj(2, "knife", (400, 0, 500, 100))
    )
    r = ask(several, "What is to the left of the knife?")
    assert r.reason == "several_found" and len(r.evidence["candidates"]) == 2
    incomplete = scene(
        obj(0, "cup", (200, 0, 300, 100)), obj(1, "bowl", (0, 0, 100, 100)), obj(2, "fork", (0, 0, 10, 10), score=0.4)
    )
    assert ask(incomplete, "What is to the right of the bowl?").reason == "incomplete_scene"


def test_incomplete_scene_still_answers_yes_no_with_a_warning():
    sc = scene(
        obj(0, "cup", (200, 0, 300, 100)), obj(1, "bowl", (0, 0, 100, 100)), obj(2, "fork", (0, 0, 10, 10), score=0.4)
    )
    r = ask(sc, "Is the cup to the right of the bowl?")
    assert r.answer == "Yes." and r.complete is False and "dropped" in r.warnings[0]


def test_only_spatial_templates_are_answerable():
    sc = scene(obj(0, "cup", (0, 0, 50, 50)))
    for text in ("What is there?", "What color is the cup?", "Είναι το φλιτζάνι αριστερά;"):
        with pytest.raises(ValueError):
            ask(sc, text)


def test_parity_with_build_qa_on_random_scenes():
    scenes = [random_scene(s, COCO_LABELS) for s in range(250)]
    checked = {"yes_no": 0, "where": 0, "what_relation": 0}
    for i, sc in enumerate(scenes):
        for rec in build_qa(sc, "img", seed=i):
            if rec["type"] not in checked:
                continue
            got = answer_from_scene(sc, parse(rec["question"]), P, QAConfig())
            assert (got.status, got.answer) == ("answered", rec["answer"]), rec["question"]
            checked[rec["type"]] += 1
    assert all(n >= 20 for n in checked.values()), checked


def test_scene_from_meta_round_trips_the_stored_scene():
    for i in range(30):
        sc = random_scene(i, COCO_LABELS)
        meta = json.loads(json.dumps(scene_to_dict(sc)))
        back = scene_from_meta(meta)
        assert back.relations == sc.relations and back.complete == sc.complete
        assert scene_to_dict(back) == meta
        for rec in build_qa(sc, "x", 1):
            if rec["type"] in ("where", "what_relation", "yes_no"):
                assert answer_from_scene(back, parse(rec["question"])).answer == rec["answer"]


def test_modules_import_no_torch_or_pil():
    src = str(ROOT.parent / "src")
    code = (
        f"import sys; sys.path.insert(0, {src!r}); "
        "import spvqa.data.qa_parse, spvqa.data.qa_answer; "
        "bad = [m for m in ('torch', 'PIL', 'numpy', 'torchvision') if m in sys.modules]; "
        "print('imported:', bad); sys.exit(1 if bad else 0)"
    )
    # -I ignores PYTHON* variables; the rest of the environment is inherited (Windows needs SYSTEMROOT).
    r = subprocess.run([sys.executable, "-I", "-c", code], cwd=ROOT.parent, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr


def test_rule_answer_is_a_plain_dataclass():
    assert RuleAnswer("answered", "Yes.").evidence == {}
