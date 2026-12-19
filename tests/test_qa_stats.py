import json

from spvqa.cli import main
from spvqa.data.qa_stats import qa_stats


def _fixture(tmp_path):
    base = {"language": "en", "rule_version": "2"}
    recs = [
        {"image_id": "a", "type": "what_is_there", "question": "What is there?", "answer": "A cup.", "complete": True},
        {"image_id": "a", "type": "what_relation", "question": "What is above the bowl?", "answer": "A cup.",
         "complete": True},
        {"image_id": "a", "type": "where", "question": "Where is the cup?",
         "answer": "Above the bowl and behind the plate.", "complete": True},
        {"image_id": "b", "type": "yes_no", "question": "Is the cup to the left of the bowl?", "answer": "Yes.",
         "complete": False},
    ]
    (tmp_path / "qa.jsonl").write_text("\n".join(json.dumps({**base, **r}) for r in recs) + "\n", encoding="utf-8")
    (tmp_path / "meta_index.csv").write_text(
        "image_id,n_detected,n_eligible,n_used,n_relations,n_stacks,solo,complete,n_samples\n"
        "a,2,2,2,2,0,0,1,3\nb,3,2,2,2,0,0,0,1\nc,0,0,0,0,0,0,1,0\n", encoding="utf-8")


def test_qa_stats_expected_table(tmp_path):
    _fixture(tmp_path)
    s = qa_stats(tmp_path)
    assert s["n_records"] == 4 and s["n_images_with_qa"] == 2
    assert s["by_type"] == {"what_is_there": 1, "what_relation": 1, "where": 1, "yes_no": 1}
    assert s["relations"] == {"above": 1, "behind": 1, "to the left of": 1}
    assert s["complete_records"] == {"complete": 3, "incomplete": 1}
    assert s["images"] == {"total": 3, "complete": 2, "incomplete": 1, "solo": 0, "without_samples": 1}
    assert s["rule_versions"] == {"2": 4} and s["languages"] == {"en": 4}


def test_qa_stats_reports_relation_thresholds_from_the_manifest(tmp_path, capsys):
    _fixture(tmp_path)
    cfg = {"relations": {"depth_diff": 1.5, "min_score": 0.6, "contain_iom": 0.8, "far": 3.2}}
    (tmp_path / "prepare_data.manifest.json").write_text(json.dumps({"config": cfg}), encoding="utf-8")
    assert qa_stats(tmp_path)["relations_thresholds"] == {"depth_diff": 1.5, "min_score": 0.6, "contain_iom": 0.8}
    assert main(["qa-stats", "--data", str(tmp_path)]) == 0
    assert "relation thresholds: depth_diff=1.5, min_score=0.6, contain_iom=0.8" in capsys.readouterr().out


def test_qa_stats_cli_prints_table(tmp_path, capsys):
    _fixture(tmp_path)
    assert main(["qa-stats", "--data", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "records: 4 over 2 images" in out and "what_relation" in out
