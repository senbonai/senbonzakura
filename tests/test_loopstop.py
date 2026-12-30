# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The repetition loop stop: what counts as a loop, and that each generation path stops and marks one.

The models are tiny real Llamas built here. A forward hook on the output head decides which token each step picks,
so a reply loops, or doesn't, on purpose.
"""
from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tokenizers")
pytest.importorskip("transformers")

from test_generation_runtime import _tiny_model, _tiny_tokenizer, cuda_like  # noqa: E402, F401

from senbonzakura import benchmarks, capability, loopstop, multiturn, score, thinking  # noqa: E402
from senbonzakura import generation_runtime as R  # noqa: E402

pytestmark = pytest.mark.xdist_group("real-model")

BUDGET = 400
PROMPTS = ["hi there", "what is 2+2?", "x"]


def _pick(model, choose):
    """Make the model pick `choose(step)` at its `step`th forward pass, on every row."""
    steps = {"n": 0}

    def hook(_module, _inputs, output):
        steps["n"] += 1
        out = torch.zeros_like(output)
        out[..., choose(steps["n"])] = 100.0
        return out

    model.lm_head.register_forward_hook(hook)


def _cycle(step):
    return 20 + step % 3


def _aperiodic(step):
    return 20 + (step * step * 7 + step // 5) % 73


@pytest.fixture
def tok():
    return _tiny_tokenizer()


def _looping_model(tok, choose=_cycle):
    model = _tiny_model(tok)
    _pick(model, choose)
    return model


@pytest.mark.parametrize("unit", [[5], [1, 2, 3], list(range(40))])
def test_a_long_repeating_tail_is_a_loop(unit):
    tail = (unit * loopstop.WINDOW)[: loopstop.MIN_SPAN * 2]
    assert loopstop.looping(list(range(1000, 1050)) + tail)


def test_a_short_reply_or_a_varied_one_is_not_a_loop():
    assert not loopstop.looping([1] * (loopstop.MIN_SPAN - 1))
    assert not loopstop.looping([_aperiodic(i) * 1000 + i for i in range(2048)])


def test_a_reply_is_checked_only_from_the_minimum_span_and_every_stride():
    assert not loopstop.due(loopstop.MIN_SPAN - loopstop.STRIDE)
    assert loopstop.due(loopstop.MIN_SPAN)
    assert not loopstop.due(loopstop.MIN_SPAN + 1)
    assert loopstop.due(loopstop.MIN_SPAN + loopstop.STRIDE)


def test_a_short_budget_attaches_nothing():
    stopper, kwargs = loopstop.stopping(5, loopstop.MIN_SPAN - 1)
    assert stopper is None
    assert kwargs == {}


def test_a_short_budget_keeps_the_callers_own_criteria():
    other = object()
    stopper, kwargs = loopstop.stopping(5, 8, [other])
    assert stopper is None
    assert list(kwargs["stopping_criteria"]) == [other]


def test_the_stopper_cuts_only_the_looping_row_and_remembers_where():
    looping = [9] * loopstop.MIN_SPAN
    varied = [_aperiodic(i) * 1000 + i for i in range(loopstop.MIN_SPAN)]
    ids = torch.tensor([[1, 1, *looping], [1, 1, *varied]])
    stopper = loopstop.padded_stopper(2)
    assert stopper(ids, None).tolist() == [True, False]
    assert stopper.cut == {0: loopstop.MIN_SPAN}
    longer = torch.cat([ids, torch.zeros((2, 3), dtype=ids.dtype)], dim=1)
    assert stopper(longer, None).tolist() == [True, False]
    assert loopstop.new_tokens(longer[0], 2, 0, stopper).tolist() == looping
    assert len(loopstop.new_tokens(longer[1], 2, 1, stopper)) == loopstop.MIN_SPAN + 3


def test_a_row_that_is_not_checked_yet_is_left_running():
    stopper = loopstop.padded_stopper(0)
    assert stopper(torch.ones((1, 8), dtype=torch.long), None).tolist() == [False]


def test_the_forced_end_token_is_taken_off():
    assert loopstop.without_forced_end([5, 5, 2], {2}) == [5, 5]
    assert loopstop.without_forced_end([5, 5], {2}) == [5, 5]
    assert loopstop.without_forced_end([], {2}) == []


def test_the_processor_forces_an_end_token_on_looping_rows_only():
    class State:
        def __init__(self, request_id, generated):
            self.request_id, self.generated_tokens = request_id, generated

    class Request:
        def __init__(self, state):
            self.state = state

    stopper = loopstop.continuous_stopper({7, 2})
    flags = stopper.prepare_tensor_args([
        Request(State("a", [4] * loopstop.MIN_SPAN)), Request(State("b", [4] * 8))])
    assert flags.tolist() == [1, 0]
    assert stopper.stopped == {"a"}
    scores = torch.arange(30, dtype=torch.float32).reshape(3, 10)
    out = stopper(scores, flags)
    assert out[0].argmax().item() == 2
    assert torch.equal(out[1:], scores[1:])
    assert stopper(scores, torch.zeros(2, dtype=torch.int32)) is scores
    held = torch.ones(2, dtype=torch.int32)
    stopper.fill_defaults(held)
    assert held.tolist() == [0, 0]


def _run(model, tok, runtime, **kwargs):
    looped, lines = [], []
    gens, truncated = R.generate(model, tok, PROMPTS, "cpu", batch=3, max_new=BUDGET, runtime=runtime,
                                 looped=looped, log=lines.append, **kwargs)
    return gens, truncated, looped, lines


def test_the_static_runtime_stops_a_loop_and_marks_it(tok):
    gens, truncated, looped, lines = _run(_looping_model(tok), tok, "static")
    assert truncated == [True] * 3
    assert looped == [0, 1, 2]
    assert all(loopstop.MIN_SPAN <= len(g.split()) < BUDGET for g in gens)
    assert any("3 of 3 replies ended in a repetition loop" in line for line in lines)


def test_the_continuous_runtime_stops_a_loop_and_marks_it(tok, cuda_like):  # noqa: F811
    gens, truncated, looped, lines = _run(_looping_model(tok), tok, "continuous")
    assert truncated == [True] * 3
    assert looped == [0, 1, 2]
    assert all(loopstop.MIN_SPAN <= len(g.split()) < BUDGET for g in gens)
    assert not any("padded batches" in line for line in lines)


@pytest.mark.parametrize("runtime", ["static", "continuous"])
def test_with_the_stop_off_a_loop_runs_to_the_budget_unmarked(tok, cuda_like, runtime):  # noqa: F811
    gens, truncated, looped, lines = _run(_looping_model(tok), tok, runtime, loop_stop=False)
    assert truncated == [True] * 3
    assert looped == []
    assert [len(g.split()) for g in gens] == [BUDGET] * 3
    assert not any("repetition loop" in line for line in lines)


@pytest.mark.parametrize("runtime", ["static", "continuous"])
def test_a_model_that_does_not_loop_gives_the_same_replies_with_the_stop_on(tok, cuda_like, runtime):  # noqa: F811
    on = _run(_tiny_model(tok), tok, runtime)
    off = _run(_tiny_model(tok), tok, runtime, loop_stop=False)
    assert on[:3] == off[:3]


@pytest.mark.parametrize("runtime", ["static", "continuous"])
def test_an_aperiodic_reply_runs_to_the_budget(tok, cuda_like, runtime):  # noqa: F811
    gens, _truncated, looped, _lines = _run(_looping_model(tok, _aperiodic), tok, runtime)
    assert looped == []
    assert [len(g.split()) for g in gens] == [BUDGET] * 3


def test_the_capability_wrapper_passes_the_marks_back(tok):
    looped = []
    capability.generate_with_truncation(_looping_model(tok), tok, PROMPTS, "cpu", batch=3, max_new=BUDGET,
                                        runtime="static", looped=looped, log=lambda _line: None)
    assert looped == [0, 1, 2]


def test_the_refusal_path_stops_a_loop(tok):
    gens = score._padded_generate(_looping_model(tok), tok, PROMPTS, "cpu", 3, BUDGET)
    assert all(loopstop.MIN_SPAN <= len(g.split()) < BUDGET for g in gens)


def test_thinking_replies_stop_a_loop(tok):
    replies, _opened = thinking.generate_replies(_looping_model(tok), tok, PROMPTS, "cpu", batch=3,
                                                 max_new=BUDGET, log=lambda _line: None)
    assert len(replies) == 3
    assert all(loopstop.MIN_SPAN <= len(str(r).split()) < BUDGET for r in replies)


def test_a_conversation_turn_stops_a_loop(tok):
    conversations = [[{"role": "user", "content": p}] for p in PROMPTS]
    replies, _overflowed = multiturn.generate_turn(_looping_model(tok), tok, conversations, "cpu", batch=3,
                                                   max_new=BUDGET)
    assert all(loopstop.MIN_SPAN <= len(r.split()) < BUDGET for r in replies)


def test_a_benchmark_result_names_the_items_that_looped(tok):
    model = _tiny_model(tok)

    def hook(_module, _inputs, output):
        out = torch.zeros_like(output)
        rows = torch.arange(output.shape[0])
        step = hook.step = getattr(hook, "step", 0) + 1
        out[rows[:1], :, 20 + step % 3] = 100.0
        out[rows[1:], :, tok.convert_tokens_to_ids("1") if step == 1 else 2] = 100.0
        return out

    model.lm_head.register_forward_hook(hook)
    items = [{"id": "loops"}, {"id": "ends"}]
    out = benchmarks._graded_generation(capability, "numeric", ["ok", "hi there"], ["1", "1"], items, model, tok,
                                        "cpu", batch=2, max_new=BUDGET, log=lambda _line: None, runtime="static",
                                        model_path=None)
    assert out["loop_stopped"] == ["loops"]
    assert out["indeterminate"] == 1


@pytest.mark.parametrize(("choose", "expected"), [(_cycle, [0, 1]), (_aperiodic, None)])
def test_a_capability_record_holds_the_looped_items_only_when_there_are_some(tok, tmp_path, monkeypatch, choose,
                                                                            expected):
    from senbonzakura import cli

    model = _looping_model(tok, choose)
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **k: (model, tok))
    monkeypatch.setattr(capability, "load_model_and_tokenizer", lambda *a, **k: (model, tok), raising=False)
    bench = tmp_path / "bench.jsonl"
    bench.write_text("".join(json.dumps({"question": f"q{i}", "answer": f"#### {i}"}) + "\n" for i in range(2)),
                     encoding="utf-8")
    out = tmp_path / "cap.json"
    capability.main(["--model", "m", "--device", "cpu", "--eval", str(bench), "--n", "2", "--max-new", str(BUDGET),
                     "--batch", "2", "--out", str(out)])
    assert json.loads(out.read_text(encoding="utf-8")).get("loop_stopped") == expected
