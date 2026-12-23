"""Decoding options of `evaluate`: defaults stay greedy, the end bias only touches unfinished list answers."""

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("PIL.Image")

from spvqa.cli import main  # noqa: E402
from spvqa.evaluation.generate import Decoding, _EndBias, generate_answers, resolve_device  # noqa: E402
from test_evaluation import DecTokenizer, Proc, env, ev_args  # noqa: E402, F401
from tiny_blip import tiny_model  # noqa: E402

PERIOD, SEP = 5, 2


class PeriodTokenizer(DecTokenizer):
    unk_token_id = 63

    def convert_tokens_to_ids(self, token):
        return PERIOD if token == "." else self.unk_token_id


class PeriodProc(Proc):
    tokenizer = PeriodTokenizer()


class Spy:
    """Records the keyword arguments of every generate call."""

    def __init__(self):
        self.calls = []
        self.config = tiny_model().config

    def generate(self, input_ids, **kw):
        self.calls.append(kw)
        return input_ids[:, :1]


def test_bias_applies_to_list_rows_until_the_period_and_to_every_beam():
    bias = _EndBias(torch.tensor([True, False]), PERIOD, SEP, 2.0)
    # two beams per item: rows 0, 1 are the list item (row 1 already has its period), rows 2, 3 are not a list
    ids = torch.tensor([[1, 7], [1, PERIOD], [1, 7], [1, 7]])
    out = bias(ids, torch.zeros(4, 8))
    assert out[0].tolist() == [0, 0, -2, 0, 0, -2, 0, 0]
    assert out[1:].abs().sum() == 0


@pytest.mark.parametrize(
    "kwargs",
    [{"num_beams": 0}, {"length_penalty": 2.0}, {"end_bias": -1.0}, {"end_bias": float("nan")}],
)
def test_invalid_decoding_options_raise(kwargs):
    with pytest.raises(ValueError):
        Decoding(**kwargs)


def _calls(env, questions, decoding):  # noqa: F811
    model = Spy()
    items = [(env["imgs"] / "v0.jpg", q) for q in questions]
    generate_answers(model, PeriodProc(), items, resolve_device("cpu"), batch_size=1, decoding=decoding)
    return model.calls


def test_default_decoding_is_the_plain_greedy_call(env):  # noqa: F811
    (call,) = _calls(env, ["Where is the cup?"], None)
    assert call["num_beams"] == 1 and call["do_sample"] is False
    assert "logits_processor" not in call and "length_penalty" not in call


def test_end_bias_follows_the_question_text(env):  # noqa: F811
    where, there = "Where is the cup?", "What is there?"
    other = "Is the cup above the bowl?"
    for q, expected in ((where, True), (there, True), (other, False), ("What is below the cup?", False)):
        (call,) = _calls(env, [q], Decoding(end_bias=1.0))
        assert ("logits_processor" in call) is expected, q


def test_a_large_bias_keeps_a_list_answer_open(env):  # noqa: F811
    model = tiny_model().eval()
    items = [(env["imgs"] / "v0.jpg", "Where is the cup?")]
    for beams in (1, 3):
        (out,) = generate_answers(
            model,
            PeriodProc(),
            items,
            resolve_device("cpu"),
            max_new_tokens=6,
            decoding=Decoding(num_beams=beams, end_bias=1e6),
        )
        assert len(out.split()) == 6 and f"w{PERIOD}" not in out.split()


def test_eval_json_and_test_marker_record_the_decoding(env):  # noqa: F811
    out = env["tmp"] / "run"
    test_args = ev_args(env, "test", out, "--split", "test", "--allow-test", "--num-beams", "2")
    assert main(test_args) == 0
    want = {"num_beams": 2, "length_penalty": 1.0, "end_bias": 0.0}
    assert json.loads((out / "eval.json").read_text(encoding="utf-8"))["decoding"] == want
    marker = next(env["tmp"].glob("test_scored_*.json"))
    assert json.loads(marker.read_text(encoding="utf-8"))["uses"][0]["decoding"] == want
    with pytest.raises(PermissionError, match="another decoding"):
        main(ev_args(env, "test", out, "--split", "test", "--allow-test", "--force"))
    assert main([*test_args, "--force"]) == 0
