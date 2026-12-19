"""Hybrid infer: routing, lazy backends, mirrored-image behaviour, provenance, device handling, CLI smoke (CPU, fakes)."""

import json
import sys

import pytest

np = pytest.importorskip("numpy")
PIL_Image = pytest.importorskip("PIL.Image")
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from PIL import ImageOps  # noqa: E402

from spvqa import config as cfgmod  # noqa: E402
from spvqa.cli import main  # noqa: E402
from spvqa.data import depth as depth_mod  # noqa: E402
from spvqa.data import detect as detect_mod  # noqa: E402
from spvqa.data.qa_parse import parse  # noqa: E402
from spvqa.evaluation.hybrid import choose_route  # noqa: E402
from spvqa.evaluation.run import infer  # noqa: E402
from spvqa.training.augment import mirror_text  # noqa: E402
from test_evaluation import env  # noqa: E402,F401  (tiny BLIP fixture)

SEEN: dict[str, list] = {"det": [], "depth": [], "blip": []}


class SquareDetector(detect_mod.Detector):
    """Finds a pure red square ('cup') and a pure blue square ('bowl') in the REAL pixels, so mirroring the image
    moves the boxes."""

    def __init__(self, **kw):
        SEEN["det"].append(kw)
        self.fail = kw.get("fail")

    def detect(self, image):
        if self.fail:
            raise RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB")
        a = np.asarray(image.convert("RGB")).astype(int)
        out = []
        for label, hit in (
            ("cup", (a[..., 0] > 200) & (a[..., 1] < 60) & (a[..., 2] < 60)),
            ("bowl", (a[..., 2] > 200) & (a[..., 0] < 60) & (a[..., 1] < 60)),
        ):
            ys, xs = np.nonzero(hit)
            if len(xs):
                out.append(
                    detect_mod.Detection(
                        label, 0.9, (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)), hit
                    )
                )
        return out


class ConstDepth(depth_mod.DepthEstimator):
    def __init__(self, **kw):
        SEEN["depth"].append(kw)

    def predict(self, image):
        return np.full((image.height, image.width), 2.0, np.float32)


detect_mod.register_detector("hy_det", SquareDetector)
depth_mod.register_depth_estimator("hy_depth", ConstDepth)

CFG = {
    "seed": 1,
    "detector": {"name": "hy_det"},
    "depth": {"name": "hy_depth", "model_id": "m", "dtype": "fp32", "device": None},
}


@pytest.fixture(autouse=True)
def _reset():
    for v in SEEN.values():
        v.clear()


def paint(path, size, red, blue, mirror=False):
    im = PIL_Image.new("RGB", size, (128, 128, 128))
    im.paste((255, 0, 0), red)
    im.paste((0, 0, 255), blue)
    (ImageOps.mirror(im) if mirror else im).save(path)
    return path


def run(env, image, question, route="auto", cfg=None, device="cpu"):
    return infer(
        checkpoint=env["ck"],
        image=image,
        question=question,
        device=device,
        route=route,
        cfg=cfg or CFG,
        root=env["tmp"] / "root",
    )


@pytest.fixture
def blip_spy(env, monkeypatch):
    from transformers import BlipForQuestionAnswering as cls

    real = cls.from_pretrained.__func__

    def spy(c, *a, **k):
        SEEN["blip"].append(a)
        return real(c, *a, **k)

    monkeypatch.setattr(cls, "from_pretrained", classmethod(spy))


# ---- routing ----------------------------------------------------------------------------------------------------------
LR = "Is the cup to the left of the bowl?"
AB = "Is the cup above the bowl?"


@pytest.mark.parametrize(
    "question,rules_route,route,source",
    [
        (LR, "leftright", "auto", "rules"),
        ("What is to the right of the bowl?", "leftright", "auto", "rules"),
        ("Where is the cup?", "leftright", "auto", "rules"),
        (AB, "leftright", "auto", "model"),
        ("What is below the bowl?", "leftright", "auto", "model"),
        ("How many cups are there?", "leftright", "auto", "model"),
        ("What is there?", "leftright", "auto", "model"),
        ("Is it sunny?", "leftright", "auto", "model"),
        (AB, "spatial", "auto", "rules"),
        ("What is below the bowl?", "spatial", "auto", "rules"),
        ("How many cups are there?", "spatial", "auto", "model"),
        (LR, "off", "auto", "model"),
        ("Is the cup left of the bowl?", "off", "auto", "model"),
        (LR, "leftright", "model", "model"),
        ("Is the cup left of the bowl?", "leftright", "model", "model"),
        ("Είναι το φλιτζάνι αριστερά;", "leftright", "model", "model"),
        (AB, "leftright", "rules", "rules"),
        ("How many cups are there?", "leftright", "rules", "none"),
        ("Is the cup left of the bowl?", "leftright", "auto", "none"),
        ("Είναι το φλιτζάνι πάνω από το μπολ;", "leftright", "auto", "none"),
        ("einai to flitzani aristera apo to mpol?", "leftright", "auto", "none"),
    ],
)
def test_routing_table(question, rules_route, route, source):
    assert choose_route(parse(question), route, rules_route)[0] == source


def test_unknown_route_values_are_refused():
    with pytest.raises(ValueError, match="route"):
        choose_route(parse(LR), "everywhere", "leftright")
    with pytest.raises(ValueError, match="rules_route"):
        choose_route(parse(LR), "auto", "sometimes")


def test_import_builds_no_backend(blip_spy):
    for name in ("spvqa.cli", "spvqa.evaluation.hybrid", "spvqa.evaluation.run", "spvqa.pipeline"):
        sys.modules.pop(name, None)
    __import__("spvqa.cli")
    __import__("spvqa.evaluation.hybrid")
    assert SEEN == {"det": [], "depth": [], "blip": []}


def test_left_right_question_never_loads_blip_and_count_never_loads_detector_or_depth(env, blip_spy):
    img = paint(env["tmp"] / "a.png", (200, 100), (10, 10, 50, 50), (150, 10, 190, 50))
    r = run(env, img, LR)
    assert (r.source, r.answer) == ("rules", "Yes.")
    assert SEEN["blip"] == [] and len(SEEN["det"]) == 1 and len(SEEN["depth"]) == 1
    SEEN["det"].clear(), SEEN["depth"].clear()
    r = run(env, img, "How many cups are there?")
    assert r.source == "model" and SEEN["det"] == [] and SEEN["depth"] == [] and len(SEEN["blip"]) == 1


# ---- mirrored image ---------------------------------------------------------------------------------------------------
def test_mirrored_image_flips_left_right_and_keeps_above_below(env):
    lr = [paint(env["tmp"] / f"lr{m}.png", (200, 100), (10, 10, 50, 50), (150, 10, 190, 50), m) for m in (0, 1)]
    assert [run(env, p, LR).answer for p in lr] == ["Yes.", "No."]
    assert [run(env, p, "Is the cup to the right of the bowl?").answer for p in lr] == ["No.", "Yes."]
    where = [run(env, p, "Where is the cup?").answer for p in lr]
    assert "to the left of the bowl" in where[0].lower() and where[1] == mirror_text(where[0]) != where[0]
    ab = [paint(env["tmp"] / f"ab{m}.png", (100, 200), (40, 10, 80, 50), (40, 150, 80, 190), m) for m in (0, 1)]
    answers = [run(env, p, AB, route="rules").answer for p in ab]
    assert answers == ["Yes.", "Yes."]
    assert run(env, ab[1], "Where is the cup?").answer == run(env, ab[0], "Where is the cup?").answer


def test_result_records_objects_source_and_provenance(env):
    from spvqa.data.relations import RULES_VERSION
    from spvqa.pipeline import pipeline_config_sha256

    img = paint(env["tmp"] / "a.png", (200, 100), (10, 10, 50, 50), (150, 10, 190, 50))
    r = run(env, img, LR)
    d = r.as_dict()
    assert {"question", "language", "parsed", "route", "source", "status", "answer", "reason", "evidence"} <= set(d)
    assert d["language"] == "en" and d["question"] == LR
    assert [(o["label"], o["box"], o["depth"]) for o in d["objects"]] == [
        ("cup", [10.0, 10.0, 50.0, 50.0], 2.0),
        ("bowl", [150.0, 10.0, 190.0, 50.0], 2.0),
    ]
    p = d["provenance"]
    assert p["rules_version"] == RULES_VERSION and p["pipeline_config_sha256"] == pipeline_config_sha256(CFG)
    assert p["device"] == "cpu" and p["detector"] == "hy_det" and p["depth"]["model_id"] == "m"
    assert json.dumps(run(env, img, LR).as_dict()["objects"]) == json.dumps(d["objects"])  # repeat is identical


def test_cannot_answer_and_unsupported_are_explicit_never_a_guess(env):
    img = paint(env["tmp"] / "a.png", (200, 100), (10, 10, 50, 50), (150, 10, 190, 50))
    r = run(env, img, "Is the fork to the left of the bowl?")
    assert (r.source, r.status, r.answer, r.reason) == ("rules", "cannot_answer", None, "not_detected")
    r = run(env, img, "Is the cup on the left of the bowl?")
    assert (r.source, r.status, r.language, r.question) == (
        "none",
        "unsupported",
        "und",
        "Is the cup on the left of the bowl?",
    )
    assert run(env, img, "Είναι το φλιτζάνι αριστερά;").language == "el"
    assert SEEN["blip"] == []


def test_model_routed_answers_equal_generate_answers_and_route_model_is_todays_infer(env):
    from spvqa.evaluation.generate import generate_answers, load_checkpoint, resolve_device

    img = paint(env["tmp"] / "a.png", (200, 100), (10, 10, 50, 50), (150, 10, 190, 50))
    dev = resolve_device("cpu")
    model, proc = load_checkpoint(env["ck"], dev)
    assert proc is not None and hasattr(proc, "tokenizer")  # the tiny test processor from test_evaluation
    for q in (AB, "How many cups are there?", "What is there?", "Is it sunny?"):
        want = generate_answers(model, proc, [(img, q)], dev, batch_size=1)[0]
        auto, forced = run(env, img, q), run(env, img, q, route="model")
        assert auto.source == forced.source == "model" and auto.answer == forced.answer == want
    # route=model reproduces today's behaviour even for left/right: no rules, no detector
    assert run(env, img, LR, route="model").source == "model" and SEEN["det"] == []


# ---- device -----------------------------------------------------------------------------------------------------------
def test_device_is_passed_explicitly_to_detector_and_depth(env):
    img = paint(env["tmp"] / "a.png", (200, 100), (10, 10, 50, 50), (150, 10, 190, 50))
    run(env, img, LR)
    assert SEEN["det"][0]["device"] == "cpu" and SEEN["depth"][0]["device"] == "cpu"  # depth.device: null overridden


def test_cuda_without_a_gpu_is_an_actionable_error(env, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    img = paint(env["tmp"] / "a.png", (200, 100), (10, 10, 50, 50), (150, 10, 190, 50))
    with pytest.raises(RuntimeError, match="--device cpu"):
        run(env, img, LR, device="cuda")
    assert SEEN["det"] == []


def test_out_of_memory_gets_an_actionable_message(env):
    img = paint(env["tmp"] / "a.png", (200, 100), (10, 10, 50, 50), (150, 10, 190, 50))
    detect_mod.register_detector("hy_det_oom", lambda **kw: SquareDetector(fail=True, **kw))
    cfg = {**CFG, "detector": {"name": "hy_det_oom"}}
    with pytest.raises(RuntimeError, match="out of memory.*--device cpu") as ei:
        run(env, img, LR, cfg=cfg)
    assert "CUDA out of memory" in str(ei.value.__cause__)


def test_missing_image_raises(env):
    with pytest.raises(FileNotFoundError):
        run(env, env["tmp"] / "nope.png", LR)


# ---- CLI --------------------------------------------------------------------------------------------------------------
@pytest.fixture
def cli_env(env, monkeypatch):
    cfg = env["tmp"] / "c.yaml"
    cfg.write_text(
        "seed: 1\ndetector: {name: hy_det}\ndepth: {name: hy_depth, model_id: m, dtype: fp32, device: null}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("SPATIAL_DATA_ROOT", str(env["tmp"] / "root"))
    cfgmod.get_settings.cache_clear()
    yield env, cfg
    cfgmod.get_settings.cache_clear()


def infer_args(env, cfg, img, question, *extra):
    return [
        "--config",
        str(cfg),
        "infer",
        "--checkpoint",
        str(env["ck"]),
        "--image",
        str(img),
        "--question",
        question,
        "--device",
        "cpu",
        *extra,
    ]


def test_cli_smoke_two_line_output_json_and_route_model(cli_env, capsys):
    env, cfg = cli_env
    img = paint(env["tmp"] / "a.png", (200, 100), (10, 10, 50, 50), (150, 10, 190, 50))
    assert main(infer_args(env, cfg, img, LR)) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[0] == "Yes." and lines[2].startswith("complete: ")
    assert lines[1] == (
        "source: rules (detector+depth, may be wrong) | objects: cup#0 [10,10,50,50] d=2m, bowl#1 [150,10,190,50] d=2m"
    )
    assert main(infer_args(env, cfg, img, LR, "--json")) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["source"] == "rules" and d["answer"] == "Yes." and d["provenance"]["rules_version"]
    assert main(infer_args(env, cfg, img, "Is the cup on the left of the bowl?")) == 0
    assert capsys.readouterr().out.splitlines()[1].startswith("source: none | reason: left/right questions")
    assert main(infer_args(env, cfg, img, LR, "--route", "model")) == 0
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 2 and out[1] == "source: model"
    assert main(infer_args(env, cfg, img, AB)) == 0
    assert capsys.readouterr().out.splitlines()[1] == "source: model"
    with pytest.raises(FileNotFoundError):
        main(infer_args(env, cfg, env["tmp"] / "nope.png", LR))


def test_pipeline_config_hash_equals_the_one_prepare_data_writes(cli_env, capsys):
    env, cfg = cli_env
    imgs = env["tmp"] / "pd"
    imgs.mkdir()
    PIL_Image.new("RGB", (200, 100)).save(imgs / "a.jpg")
    out = env["tmp"] / "labels"
    assert main(["--config", str(cfg), "prepare-data", "--images", str(imgs), "--out", str(out)]) == 0
    manifest = json.loads((out / "prepare_data.manifest.json").read_text(encoding="utf-8"))
    img = paint(env["tmp"] / "a.png", (200, 100), (10, 10, 50, 50), (150, 10, 190, 50))
    capsys.readouterr()
    assert main(infer_args(env, cfg, img, LR, "--json")) == 0
    sha = json.loads(capsys.readouterr().out)["provenance"]["pipeline_config_sha256"]
    assert sha == manifest["config_sha256"]
    # --labels-manifest: matching hash adds no warning, a different one adds exactly one (nothing is refused)
    assert (
        main(infer_args(env, cfg, img, LR, "--json", "--labels-manifest", str(out / "prepare_data.manifest.json"))) == 0
    )
    assert json.loads(capsys.readouterr().out)["warnings"] == []
    fake = env["tmp"] / "fake.manifest.json"
    fake.write_text(json.dumps({"config_sha256": "0" * 64}), encoding="utf-8")
    assert main(infer_args(env, cfg, img, LR, "--json", "--labels-manifest", str(fake))) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["answer"] == "Yes." and len(d["warnings"]) == 1 and "differs from the labels manifest" in d["warnings"][0]


def test_format_text_shows_warnings_complete_and_labels_rule_answers():
    from spvqa.evaluation.hybrid import InferResult, format_text

    rules = InferResult(
        "q", "en", {}, "auto", "rules", "answered", answer="Yes.", complete=False, warnings=["w1", "w2"]
    )
    lines = format_text(rules).splitlines()
    assert lines[0] == "Yes." and lines[1] == "source: rules (detector+depth, may be wrong) | objects: none"
    assert lines[2:] == ["complete: false", "warning: w1", "warning: w2"]
    plain = InferResult("q", "en", {}, "auto", "model", "answered", answer="no")
    assert format_text(plain).splitlines() == ["no", "source: model"]


def test_model_answer_with_left_right_gets_a_warning(env, monkeypatch):
    import spvqa.evaluation.generate as gen

    img = paint(env["tmp"] / "a.png", (200, 100), (10, 10, 50, 50), (150, 10, 190, 50))
    monkeypatch.setattr(gen, "generate_answers", lambda *a, **k: ["left"])
    r = run(env, img, AB)
    assert r.source == "model" and r.answer == "left" and len(r.warnings) == 1 and "left/right" in r.warnings[0]
    monkeypatch.setattr(gen, "generate_answers", lambda *a, **k: ["yes"])
    assert run(env, img, AB).warnings == []
    monkeypatch.setattr(gen, "generate_answers", lambda *a, **k: ["bright"])
    assert run(env, img, AB).warnings == []


def test_source_none_provenance_lists_no_detector_depth_or_checkpoint(env):
    img = paint(env["tmp"] / "a.png", (200, 100), (10, 10, 50, 50), (150, 10, 190, 50))
    p = run(env, img, "Which side is the cup on?").provenance
    assert "detector" not in p and "depth" not in p and "checkpoint" not in p and p["rules_version"]
