"""Phase 4: normalisation, baselines, bootstrap, evaluate/infer end to end on a tiny random BLIP (CPU, no downloads)."""

import hashlib
import json
import zlib

import pytest

from spvqa.evaluation import metrics
from spvqa.evaluation.metrics import Baselines, is_match, normalise_answer, relations_of, score


@pytest.mark.parametrize(
    "a,b",
    [
        ("Yes.", "yes"),
        ("  A cup. ", "a cup"),
        ("A   cup", "a cup"),
        ("3.", "3"),
        ("To the LEFT of the bowl.", "to the left of the bowl"),
        ("yes..", "yes"),
        ("a\tcup\n", "a cup"),
    ],
)
def test_normalisation_accepts(a, b):
    assert normalise_answer(a) == normalise_answer(b) and is_match(a, b)


@pytest.mark.parametrize(
    "a,b", [("a cup", "cup"), ("yes", "no"), ("2", "3"), ("left of the cup", "right of the cup"), ("", "a")]
)
def test_normalisation_rejects(a, b):
    assert not is_match(a, b)


def rec(i, t, q, a, complete=True):
    return {"image_id": i, "type": t, "question": q, "answer": a, "complete": complete}


def test_relations_are_read_from_the_template_text():
    assert relations_of(rec("a", "yes_no", "Is the cup to the left of the bowl?", "Yes.")) == ["left"]
    assert relations_of(rec("a", "what_relation", "What is in front of the cup?", "A bowl.")) == ["front"]
    assert relations_of(rec("a", "where", "Where is the cup?", "Above the bowl and to the right of the fork.")) == [
        "right",
        "above",
    ]
    assert relations_of(rec("a", "count_total", "How many objects are there?", "3.")) == []


EVAL = [
    rec("a", "yes_no", "Is the cup above the bowl?", "Yes."),
    rec("a", "what_relation", "What is below the cup?", "A bowl."),
    rec("b", "yes_no", "Is the cup above the bowl?", "No."),
    rec("c", "yes_no", "Is the cup above the bowl?", "Yes.", complete=False),
    rec("c", "count_total", "How many objects are there?", "2.", complete=False),
]
TRAIN = [
    rec("t1", "yes_no", "Is the cup above the bowl?", "Yes."),
    rec("t2", "yes_no", "Is the cup above the bowl?", "Yes."),
    rec("t3", "yes_no", "Is the fork below the cup?", "No."),
    rec("t4", "what_relation", "What is below the cup?", "A plate."),
    rec("t5", "count_total", "How many objects are there?", "2."),
    rec("t6", "count_total", "How many objects are there?", "3."),
    rec("t7", "count_total", "How many objects are there?", "3."),
    rec("t8", "count_total", "How many objects are there?", "3."),
]


def test_baselines_match_hand_computed_values():
    b = Baselines(TRAIN)
    assert b.global_ == "3"  # 3 x '3.' beats 2 x 'yes.'
    assert b.by_type == {"yes_no": "yes", "what_relation": "a plate", "count_total": "3"}
    assert [b.predict("question_only", r) for r in EVAL] == ["yes", "a plate", "yes", "yes", "3"]
    preds = [b.predict("majority_global", r) for r in EVAL]
    assert preds == ["3"] * 5
    assert score(EVAL, preds, n_boot=0)["micro"]["em"] == 0.0
    q = score(EVAL, [b.predict("question_only", r) for r in EVAL], n_boot=0)
    # correct: yes_no a (Yes), yes_no c (Yes), count_total c (2 vs 3: wrong), what_relation wrong, yes_no b wrong
    assert q["micro"]["em"] == pytest.approx(2 / 5)
    assert q["per_type"]["yes_no"] == {"em": pytest.approx(2 / 3), "n": 3, "ci95": None}
    assert q["macro"]["em"] == pytest.approx((2 / 3 + 0 + 0) / 3)
    assert q["per_relation"]["yes_no:above"]["n"] == 3 and q["per_relation"]["what_relation:below"]["n"] == 1


def test_score_by_completeness_splits_records():
    r = metrics.score_by_completeness(EVAL, [r["answer"] for r in EVAL], n_boot=0)
    assert (r["all"]["n"], r["complete"]["n"], r["incomplete"]["n"]) == (5, 3, 2)
    assert r["all"]["micro"]["em"] == 1.0


def test_bootstrap_is_seeded_brackets_the_estimate_and_is_degenerate_when_all_right():
    rows = [rec(f"i{k}", "yes_no", "q", "Yes.") for k in range(20)]
    preds = ["yes" if k % 2 else "no" for k in range(20)]
    a, b = score(rows, preds, 200, seed=7), score(rows, preds, 200, seed=7)
    assert a == b and score(rows, preds, 200, seed=8) != a
    lo, hi = a["micro"]["ci95"]
    assert lo <= 0.5 <= hi and 0.0 < lo and hi < 1.0
    assert score(rows, ["yes"] * 20, 50)["micro"]["ci95"] == [1.0, 1.0]


def test_resampling_is_by_image_not_by_pair():
    # one image holds all the errors: pair-level resampling would give a tight CI, image-level a wide one
    rows = [rec("bad", "yes_no", "q", "No.") for _ in range(10)] + [
        rec(f"ok{k}", "yes_no", "q", "Yes.") for k in range(10)
    ]
    lo, hi = score(rows, ["yes"] * 20, 300, seed=1)["micro"]["ci95"]
    assert hi - lo > 0.3


# ---- end to end with a tiny random BLIP -----------------------------------------------------------------------------
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
PIL_Image = pytest.importorskip("PIL.Image")

from spvqa.cli import main  # noqa: E402
from spvqa.config import get_settings  # noqa: E402
from spvqa.data.near_dup import TEST_AGAINST  # noqa: E402
from spvqa.evaluation.generate import generate_answers, resolve_device  # noqa: E402
from test_train_cli import FakeProcessor, FakeTokenizer  # noqa: E402
from tiny_blip import tiny_model  # noqa: E402


class DecTokenizer(FakeTokenizer):
    def batch_decode(self, gen, skip_special_tokens=True):
        return [" ".join(f"w{i}" for i in row.tolist() if i > 2) for row in gen]


class Proc(FakeProcessor):
    tokenizer = DecTokenizer()


@pytest.fixture
def env(tmp_path, monkeypatch):
    from transformers import BlipForQuestionAnswering as blip_cls
    from transformers import BlipProcessor

    monkeypatch.setattr(blip_cls, "from_pretrained", classmethod(lambda cls, *a, **k: tiny_model()))
    monkeypatch.setattr(BlipProcessor, "from_pretrained", classmethod(lambda cls, *a, **k: Proc()))
    imgs = tmp_path / "imgs"
    imgs.mkdir()

    def write(name, ids, split):
        d = tmp_path / name
        d.mkdir()
        rows = []
        for i in ids:
            PIL_Image.new("RGB", (40, 40)).save(imgs / f"{i}.jpg")
            rows += [
                {**r, "image_id": i, "split": split}
                for r in (
                    {"type": "yes_no", "question": "is the cup above the bowl", "answer": "Yes.", "complete": True},
                    {
                        "type": "what_relation",
                        "question": "what is below the cup",
                        "answer": "A bowl.",
                        "complete": True,
                    },
                    {
                        "type": "count_total",
                        "question": "how many objects are there",
                        "answer": "2.",
                        "complete": False,
                    },
                )
            ]
        (d / "qa.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        return d

    ck = tmp_path / "ck"
    ck.mkdir()

    def manifest(name, ids):
        p = tmp_path / f"{name}_manifest.json"
        p.write_text(
            json.dumps({"images": [{"image_id": zlib.crc32(i.encode()), "file_name": f"{i}.jpg"} for i in ids]})
        )
        return p

    return {
        "manifests": {
            "train": manifest("train", ["t0", "t1"]),
            "val": manifest("val", ["v0", "v1", "v2"]),
            "test": manifest("test", ["x0", "x1"]),
        },
        "tmp": tmp_path,
        "imgs": imgs,
        "ck": ck,
        "train": write("train", ["t0", "t1"], "train"),
        "val": write("val", ["v0", "v1", "v2"], "val"),
        "test": write("test", ["x0", "x1"], "test"),
    }


def ev_args(env, data, out, *extra):
    return [
        "evaluate",
        "--checkpoint",
        str(env["ck"]),
        "--data",
        str(env[data]),
        "--images",
        str(env["imgs"]),
        "--train-data",
        str(env["train"]),
        "--out",
        str(out),
        "--device",
        "cpu",
        "--bootstrap",
        "20",
        "--train-subset",
        str(env["manifests"]["train"]),
        "--val-subset",
        str(env["manifests"]["val"]),
        "--test-manifest",
        str(env["manifests"]["test"]),
        *extra,
    ]


def test_evaluate_writes_eval_json_with_per_type_keys_and_baselines(env):
    out = env["tmp"] / "run"
    assert main(ev_args(env, "val", out)) == 0
    r = json.loads((out / "eval.json").read_text(encoding="utf-8"))
    assert set(r["model"]["all"]["per_type"]) == {"yes_no", "what_relation", "count_total"}
    assert r["n_pairs"] == 9 and r["split"] == "val" and "qa_image_ids" in r["disjointness_checked"]
    assert set(r["baselines"]) == {"majority_global", "majority_per_type", "question_only"}
    assert r["baselines"]["majority_per_type"]["all"]["micro"]["em"] == 1.0  # train answers repeat the val ones
    assert r["model"]["complete"]["n"] == 6 and r["model"]["incomplete"]["n"] == 3
    assert len((out / "predictions_val.jsonl").read_text(encoding="utf-8").splitlines()) == 9
    assert not list(env["tmp"].glob("test_scored_*.json"))


def test_evaluate_never_goes_through_the_flipping_training_loader(env, monkeypatch):
    from spvqa.training import data

    calls = []
    real = data._load_pixels
    monkeypatch.setattr(data, "_load_pixels", lambda *a, **k: calls.append((a, k)) or real(*a, **k))
    assert main(ev_args(env, "val", env["tmp"] / "run")) == 0
    assert calls == []  # evaluate loads images itself and has no flip path at all


def test_test_split_needs_explicit_request_and_is_scored_once(env):
    out = env["tmp"] / "run"
    with pytest.raises(PermissionError, match="--allow-test"):
        main(ev_args(env, "test", out, "--split", "test"))
    assert not (out / "eval.json").exists()
    assert main(ev_args(env, "test", out, "--split", "test", "--allow-test")) == 0
    marker = next(env["tmp"].glob("test_scored_*.json"))
    assert len(json.loads(marker.read_text(encoding="utf-8"))["uses"]) == 1
    with pytest.raises(PermissionError, match="already scored"):
        main(ev_args(env, "test", out, "--split", "test", "--allow-test"))
    assert main(ev_args(env, "test", out, "--split", "test", "--allow-test", "--force")) == 0
    uses = json.loads(marker.read_text(encoding="utf-8"))["uses"]
    assert [u["forced"] for u in uses] == [False, True]


def test_the_test_use_is_recorded_before_any_result_file(env, monkeypatch):
    from spvqa.evaluation import run

    def fail(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(run, "_write_result", fail)
    args = ev_args(env, "test", env["tmp"] / "run", "--split", "test", "--allow-test")
    with pytest.raises(OSError, match="disk full"):
        main(args)
    uses = json.loads(next(env["tmp"].glob("test_scored_*.json")).read_text(encoding="utf-8"))["uses"]
    assert len(uses) == 1
    with pytest.raises(PermissionError, match="already scored"):
        main(args)


def test_several_checkpoints_use_test_once_without_the_excluded_images(env, monkeypatch, request):
    other = env["tmp"] / "run2" / "ck"
    other.mkdir(parents=True)
    listed = env["manifests"]["test"].with_name("spvqa_near_dup_test_manifest.json")
    sha = hashlib.sha256(env["manifests"]["test"].read_bytes()).hexdigest()
    root = env["tmp"] / "root"
    monkeypatch.setenv("SPATIAL_DATA_ROOT", str(root))
    get_settings.cache_clear()
    request.addfinalizer(get_settings.cache_clear)
    against = []
    for name in TEST_AGAINST:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(name, encoding="utf-8")
        against.append({"sha256": hashlib.sha256(name.encode()).hexdigest()})
    meta = {"version": "phash64-v1", "n_images": {"test": 2}, "input_sha256": {"test": sha}}
    meta |= {"max_distance": 6, "against": against}

    def write_list(**changed):
        body = {"meta": meta | changed, "exclude": [{"split": "test", "file_name": "x1.jpg"}]}
        listed.write_text(json.dumps(body), encoding="utf-8")

    write_list()
    out = env["tmp"] / "out"
    args = ev_args(env, "test", out, "--split", "test", "--allow-test", "--checkpoint", str(other))
    with pytest.raises(ValueError, match="--exclude-list"):
        main(args)
    for changed, message in (({"max_distance": 4}, "max_distance"), ({"against": against[1:]}, "not compared")):
        write_list(**changed)
        with pytest.raises(ValueError, match=message):
            main([*args, "--exclude-list", str(listed)])
    write_list()
    assert not out.exists() and not list(env["tmp"].glob("test_scored_*.json"))
    assert main([*args, "--exclude-list", str(listed)]) == 0
    result = json.loads((out / "eval.json").read_text(encoding="utf-8"))
    assert set(result["checkpoints"]) == {f"{env['tmp'].name}-ck", "run2-ck"}
    for label, one in result["checkpoints"].items():
        assert one["n_pairs"] == 3 and one["exclusion"]["n_pairs_excluded"] == 3
        assert (out / label / "predictions_test.jsonl").is_file()
    uses = json.loads(next(env["tmp"].glob("test_scored_*.json")).read_text(encoding="utf-8"))["uses"]
    assert len(uses) == 1 and len(uses[0]["checkpoints"]) == 2


def test_split_label_mismatch_is_refused(env):
    with pytest.raises(ValueError, match="marked"):
        main(ev_args(env, "test", env["tmp"] / "run", "--split", "val"))


def test_overlapping_images_between_train_and_eval_are_refused(env):
    env["train"].joinpath("qa.jsonl").write_text(
        env["val"].joinpath("qa.jsonl").read_text(encoding="utf-8"), encoding="utf-8"
    )
    with pytest.raises(AssertionError, match="share"):
        main(ev_args(env, "val", env["tmp"] / "run"))


def test_manifest_overlap_is_refused_through_assert_disjoint(env):
    p = env["tmp"] / "te2.json"  # a test manifest that also lists the train images
    imgs = [{"image_id": 900 + n, "file_name": f"{i}.jpg"} for n, i in enumerate(["x0", "x1", "t0"])]
    p.write_text(json.dumps({"images": imgs}), encoding="utf-8")
    assert main(ev_args(env, "val", env["tmp"] / "run")) == 0
    with pytest.raises(AssertionError, match="train qa rows contain 1 images listed in the test manifest"):
        main(ev_args(env, "val", env["tmp"] / "run2", "--test-manifest", str(p)))


def test_batched_generation_equals_batch_size_one(env):
    from transformers import BlipProcessor

    model, proc = tiny_model().eval(), BlipProcessor.from_pretrained("x")
    qs = ["is the cup above", "what is below it", "where is the fork", "count the red cups", "a b", "c d e f g h"]
    items = [(env["imgs"] / "v0.jpg", q) for q in qs]
    dev = resolve_device("cpu")
    assert generate_answers(model, proc, items, dev, batch_size=8, max_new_tokens=6) == generate_answers(
        model, proc, items, dev, batch_size=1, max_new_tokens=6
    )


def test_cache_clear_mid_chunk_does_not_lose_images(env, monkeypatch):
    """Regression: >64 distinct images in one batch used to KeyError when the pixel cache cleared mid-chunk."""
    from transformers import BlipProcessor

    import spvqa.evaluation.generate as gen_mod

    monkeypatch.setattr(gen_mod, "_pixels", lambda _proc, _path: torch.zeros(3, 8, 8))
    seen = []

    class Model:
        def generate(self, input_ids, pixel_values, **_kw):
            seen.append(pixel_values.shape[0])
            return input_ids[:, :1]

    items = [(env["imgs"] / f"u{n}.jpg", "is the cup above") for n in range(70)]
    out = generate_answers(Model(), BlipProcessor.from_pretrained("x"), items, resolve_device("cpu"), batch_size=70)
    assert len(out) == 70 and seen == [70], f"batch sizes seen: {seen}"


def test_cuda_without_a_gpu_is_an_actionable_error(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="--device cpu"):
        resolve_device("cuda")
    assert resolve_device("auto").type == "cpu"


def test_infer_cpu_smoke_prints_an_answer(env, capsys):
    assert (
        main(
            [
                "infer",
                "--checkpoint",
                str(env["ck"]),
                "--image",
                str(env["imgs"] / "v0.jpg"),
                "--question",
                "is the cup above the bowl",
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    assert capsys.readouterr().out.strip() != ""
    with pytest.raises(FileNotFoundError):
        main(["infer", "--checkpoint", str(env["ck"]), "--image", str(env["imgs"] / "nope.jpg"), "--question", "q"])
