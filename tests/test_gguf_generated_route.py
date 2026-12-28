# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Generated sets (GSM8K's maths, IFEval's constraints) read through the llama.cpp server.

Only the generation changes between the routes. These tests pin the server's reply contract (the text and
whether it was cut off), the marking through an injected generator, and the dispatch that sends a generated
set on a GGUF to the server rather than refusing it.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_benchmarks_following import item

from senbonzakura import benchmarks as B
from senbonzakura import benchmarks_answers as A
from senbonzakura import benchmarks_following as F
from senbonzakura import ggufroute, ggufrun


def bare_runner(monkeypatch, handler):
    """A runner that has not been started, with its HTTP requests answered by `handler(path, payload)`.

    The model is not read: the runner's constructor would parse a GGUF, and these tests are about replies.
    """
    monkeypatch.setattr(ggufrun, "model_identity", lambda path: {"lossless": False})
    monkeypatch.setattr(ggufrun.GgufRunner, "_locate", lambda self: ("/bin/sh", "explicit"))
    monkeypatch.setattr(ggufrun, "server_identity", lambda exe, source, log=print: {"device": "unknown"})
    runner = ggufrun.GgufRunner("/nonexistent/model.gguf", log=lambda *_: None)

    def answer(path, payload):
        if path == "/tokenize":
            counted = handler(path, payload)
            # A handler that does not count tokens gets a one-token prompt, which fits any room.
            return counted if isinstance(counted, dict) and "tokens" in counted else {"tokens": [1]}
        return handler(path, payload)

    monkeypatch.setattr(runner, "request", answer)
    return runner


# ── the server's reply contract ──────────────────────────────────────────────────────────────────

def test_a_reply_carries_its_text_and_whether_it_ran_out_of_budget(monkeypatch):
    runner = bare_runner(monkeypatch, lambda path, payload: {"content": "done", "stopped_limit": True})
    assert runner.reply_detail("prompt") == ("done", True)


def test_a_reply_that_does_not_say_whether_it_was_cut_off_is_refused(monkeypatch):
    runner = bare_runner(monkeypatch, lambda path, payload: {"content": "done"})
    with pytest.raises(ggufrun.GgufRunError, match="did not say whether"):
        runner.reply_detail("prompt")


def test_a_cut_off_flag_that_is_not_a_boolean_is_refused(monkeypatch):
    runner = bare_runner(monkeypatch, lambda path, payload: {"content": "x", "stopped_limit": "yes"})
    with pytest.raises(ggufrun.GgufRunError, match="did not say whether"):
        runner.reply_detail("prompt")


def test_the_plain_reply_is_the_text_alone(monkeypatch):
    runner = bare_runner(monkeypatch, lambda path, payload: {"content": "done", "stopped_limit": False})
    assert runner.reply("prompt") == "done"


def test_replies_are_paired_with_their_cut_off_flags_in_order(monkeypatch):
    def handler(path, payload):
        if path == "/tokenize":
            return {"tokens": [1]}
        if path == "/apply-template":
            return {"prompt": "R(" + payload["messages"][0]["content"] + ")"}
        return {"content": "c-" + payload["prompt"], "stopped_limit": payload["prompt"].endswith("(b)")}

    runner = bare_runner(monkeypatch, handler)
    texts, cut = runner.replies_detail(["a", "b"])
    assert texts == ["c-R(a)", "c-R(b)"]
    assert cut == [False, True]


def test_replies_can_be_asked_without_the_chat_template(monkeypatch):
    seen = []

    def handler(path, payload):
        if path == "/tokenize":
            return {"tokens": [1]}
        seen.append((path, payload.get("prompt")))
        return {"content": "c", "stopped_limit": False}

    runner = bare_runner(monkeypatch, handler)
    assert runner.replies_detail(["raw"], render=False) == (["c"], [False])
    assert seen == [("/completion", "raw")]


def test_a_run_with_no_prompts_says_there_is_nothing_to_score(monkeypatch):
    runner = bare_runner(monkeypatch, lambda path, payload: {})
    with pytest.raises(ggufrun.GgufRunError, match="no prompts"):
        runner.replies_detail([])


def test_a_long_run_reports_its_progress(monkeypatch):
    said = []
    runner = bare_runner(monkeypatch, lambda path, payload: (
        {"prompt": "R"} if path == "/apply-template" else {"content": "c", "stopped_limit": False}))
    runner.log = said.append
    runner.replies_detail(["a", "b"], heartbeat=0.0)
    assert said == ["  1/2 prompts", "  2/2 prompts"]


# ── marking through an injected generator ────────────────────────────────────────────────────────

def test_the_maths_scorer_marks_the_replies_its_generator_returns():
    items = [{"id": "m1", "prompt": "What is 2+2?", "answer": "4"},
             {"id": "m2", "prompt": "What is 3+3?", "answer": "6"}]
    seen = []

    def generate(prompts):
        seen.extend(prompts)
        return ["so \\boxed{4}", "so \\boxed{7}"], [False, False]

    out = A.score_maths_set({"kind": "maths"}, items, None, None, "cpu", batch=2, max_new=64, generate=generate)
    assert len(seen) == 2 and "What is 2+2?" in seen[0]
    assert (out["acc"]["correct"], out["acc"]["n"]) == (1, 2)


def test_the_constraint_scorer_marks_the_replies_its_generator_returns():
    items = [item("1"), item("2")]

    def generate(prompts):
        assert prompts == ["prompt 1", "prompt 2"], "IFEval prompts are sent as written"
        return ["fine", "a, b"], [False, False]

    out = F.score_constraint_set({"kind": "constraints"}, items, None, None, "cpu", batch=2, max_new=32,
                                 generate=generate)
    assert (out["acc"]["correct"], out["acc"]["n"]) == (1, 2)


def test_a_constraint_item_with_no_instructions_is_refused_before_generation():
    with pytest.raises(B.BenchmarkError, match="no usable instruction list"):
        F.score_constraint_set({"kind": "constraints"}, [item("1", ids=(), kwargs=())], None, None, "cpu",
                               batch=1, max_new=8, generate=lambda prompts: pytest.fail("generated anyway"))


# ── the llama.cpp route for a generated set ──────────────────────────────────────────────────────

class _FakeRunner:
    """Stands in for a started GgufRunner: fixed replies, a lossless flag and a provenance record."""

    replies = (["so \\boxed{4}"], [False])
    error = None

    def __init__(self, path, **_kwargs):
        self.path = path
        self.model = {"lossless": False}

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def replies_detail(self, prompts):
        if self.error is not None:
            raise self.error
        return self.replies

    def provenance(self):
        return {"runner": "llama.cpp server", "binary": {"pinned_tag": "b11046"}}


def _args(**over):
    base = dict(max_new=64, device="cpu", batch=2, load_in_4bit=False, load_in_8bit=False, agree_with=None)
    base.update(over)
    return SimpleNamespace(**base)


MATHS_ITEMS = [{"id": "m1", "prompt": "What is 2+2?", "answer": "4"}]


def test_a_maths_set_on_the_gguf_is_marked_through_the_server(monkeypatch):
    monkeypatch.setattr(ggufrun, "GgufRunner", _FakeRunner)
    result = B._run_generated_on_llamacpp("gsm8k", _args(), {"kind": "maths"}, MATHS_ITEMS, {}, "/x/m.gguf",
                                          log=lambda _m: None)
    assert result["task"] == "maths" and result["acc"]["correct"] == 1
    assert result["runner"]["binary"]["pinned_tag"] == "b11046"
    assert result["seconds"] >= 0


def test_a_constraint_set_on_the_gguf_is_marked_through_the_server(monkeypatch):
    class Replies(_FakeRunner):
        replies = (["fine"], [False])

    monkeypatch.setattr(ggufrun, "GgufRunner", Replies)
    result = B._run_generated_on_llamacpp("ifeval", _args(), {"kind": "constraints"}, [item("1")], {},
                                          "/x/m.gguf", log=lambda _m: None)
    assert result["task"] == "constraints"


def test_a_saved_constraint_result_from_the_gguf_route_prints_its_unscored_and_cut_off_counts(
        monkeypatch, tmp_path, capsys):
    class Replies(_FakeRunner):
        replies = (["fine", "more"], [False, True])

    monkeypatch.setattr(ggufrun, "GgufRunner", Replies)
    result = B._run_generated_on_llamacpp("ifeval", _args(), {"kind": "constraints"}, [item("1"), item("2")], {},
                                          "/x/m.gguf", log=lambda _m: None)
    saved = tmp_path / "ifeval.json"
    saved.write_text(json.dumps(result), encoding="utf-8")
    loaded = json.loads(saved.read_text(encoding="utf-8"))
    loaded.update(route="llama.cpp", route_reason="forced by --route llamacpp")
    B._print_route(loaded)
    out = capsys.readouterr().out
    assert loaded["unscored"] == {"count": 1, "reasons": {"cut_off": 1}}
    assert loaded["cut_off"] == 1
    assert "unscored: 1 questions" in out and "1 of them: cut_off" in out
    assert "cut off by the reply budget: 1 replies" in out
    assert "AGREEMENT NOT MEASURED" in out


@pytest.mark.parametrize(("over", "why"), [
    ({"load_in_4bit": True}, "need transformers"),
    ({"agree_with": "/some/checkpoint"}, "not built"),
])
def test_flags_the_llama_route_cannot_honour_are_refused_with_the_reason(monkeypatch, over, why):
    monkeypatch.setattr(ggufrun, "GgufRunner", _FakeRunner)
    with pytest.raises(B.BenchmarkError, match=why):
        B._run_generated_on_llamacpp("gsm8k", _args(**over), {"kind": "maths"}, MATHS_ITEMS, {}, "/x/m.gguf")


def test_a_runner_failure_becomes_a_benchmark_error_with_its_sentence(monkeypatch):
    class Broken(_FakeRunner):
        error = ggufrun.GgufRunError("the server stopped answering")

    monkeypatch.setattr(ggufrun, "GgufRunner", Broken)
    with pytest.raises(B.BenchmarkError, match="stopped answering"):
        B._run_generated_on_llamacpp("gsm8k", _args(), {"kind": "maths"}, MATHS_ITEMS, {}, "/x/m.gguf")


def _stub_run_set(monkeypatch, kind, method="generate"):
    record = {"kind": kind, "revision": "r1", "tells_you": "x"}
    monkeypatch.setattr(B, "fetch_set", lambda name, catalogue, log=print: (record, Path("/x/items.jsonl")))
    monkeypatch.setattr(B, "read_items", lambda path: list(MATHS_ITEMS))
    monkeypatch.setattr(B, "method_for", lambda rec, requested="auto": method)
    monkeypatch.setattr(ggufroute, "choose_route",
                        lambda *a, **k: (ggufroute.ROUTE_LLAMACPP, "a GGUF this run reads", Path("/x/m.gguf")))
    return record


def test_run_set_sends_a_generated_set_on_a_gguf_to_the_server(monkeypatch):
    _stub_run_set(monkeypatch, "maths")
    monkeypatch.setattr(ggufrun, "GgufRunner", _FakeRunner)
    args = _args(n=0, skip=0, seed=0, catalogue=None, model="/x/m.gguf", label="m", route="auto",
                 method="auto", gguf_file=None, runtime="continuous", revision=None)
    result = B.run_set("gsm8k", args, log=lambda _m: None)
    assert result["route"] == ggufroute.ROUTE_NAMES[ggufroute.ROUTE_LLAMACPP]
    assert result["task"] == "maths" and result["acc"]["correct"] == 1


def test_run_set_still_refuses_a_generated_kind_the_server_cannot_mark(monkeypatch):
    _stub_run_set(monkeypatch, "numeric")
    args = _args(n=0, skip=0, seed=0, catalogue=None, model="/x/m.gguf", label="m", route="auto",
                 method="auto", gguf_file=None, runtime="continuous", revision=None)
    with pytest.raises(B.BenchmarkError, match="scores letter sets only"):
        B.run_set("gsm8k", args, log=lambda _m: None)


def test_a_route_that_returns_no_cut_off_flags_for_its_prompts_is_refused_and_nothing_is_saved(monkeypatch):
    class Replies(_FakeRunner):
        replies = (["fine"], [False])

    def scorer_that_never_asks_the_server(record, items, model, tok, device, *, batch, max_new, log, generate):
        return {"indeterminate_reasons": {}, "acc": {"correct": 1, "total": 1}}

    monkeypatch.setattr(ggufrun, "GgufRunner", Replies)
    monkeypatch.setattr(F, "score_constraint_set", scorer_that_never_asks_the_server)
    with pytest.raises(B.BenchmarkError, match="cut off flags for 1 ifeval prompts, so the cut off count is unknown"):
        B._run_generated_on_llamacpp("ifeval", _args(), {"kind": "constraints"}, [item("1")], {},
                                     "/x/m.gguf", log=lambda _m: None)


def test_a_result_with_no_count_of_unmarked_replies_is_refused_with_its_reason(monkeypatch):
    class Replies(_FakeRunner):
        replies = (["fine"], [False])

    def scorer_without_reason_counts(record, items, model, tok, device, *, batch, max_new, log, generate):
        generate([it["prompt"] for it in items])
        return {"acc": {"correct": 1, "total": 1}}

    monkeypatch.setattr(ggufrun, "GgufRunner", Replies)
    monkeypatch.setattr(F, "score_constraint_set", scorer_without_reason_counts)
    with pytest.raises(B.BenchmarkError, match="unscored count is unknown"):
        B._run_generated_on_llamacpp("ifeval", _args(), {"kind": "constraints"}, [item("1")], {},
                                     "/x/m.gguf", log=lambda _m: None)
