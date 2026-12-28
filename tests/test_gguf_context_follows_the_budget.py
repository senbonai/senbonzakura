# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The server's context must hold the prompt AND the reply budget.

The llama.cpp server's context is the room for the prompt and the reply together. A context fixed at 2048 tokens
therefore cut every reply short at roughly the prompt's length, whatever the reply budget was. These tests hold the
context to the budget: the default follows `max_new`, an explicit context still wins, and the server is started with
one slot so the whole context serves each request.
"""
import subprocess

import pytest

from senbonzakura import ggufrun
from senbonzakura.ggufrun import GgufRunError
from tests.test_a_gguf_runner_and_the_control_on_it import _Proc, _serve
from tests.test_gguf_io import _gguf


@pytest.fixture
def binary(tmp_path, monkeypatch):
    exe = tmp_path / "llama-server"
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    monkeypatch.setattr(ggufrun, "server_identity",
                        lambda exe_, source, log=print: {"tool": "llama-server", "source": source, "path": str(exe_)})
    return str(exe)


@pytest.fixture
def gguf(tmp_path):
    return _gguf(tmp_path, name="toy-F16.gguf", ftype=1, arch="llama", tensors=3)


@pytest.mark.parametrize(("budget", "want"), [
    (0, 2048),          # no reply at all: the prompt room alone
    (64, 2048),         # a small budget plus the prompt room is still under the floor
    (1280, 2048),       # the IFEval budget used earlier: 1280 plus 512 is under the floor
    (4096, 4608),       # budget plus the prompt room, above the floor
    (8192, 8704),       # the budget this rerun uses
])
def test_the_context_is_the_budget_plus_the_prompt_room_and_never_below_the_floor(budget, want):
    assert ggufrun.context_for(budget) == want


def test_a_budget_given_as_text_is_read_as_a_number():
    assert ggufrun.context_for("8192") == 8704


def test_a_budget_that_is_not_a_number_is_refused_before_any_context_is_made():
    with pytest.raises(ValueError):
        ggufrun.context_for("many")


def test_the_runner_context_follows_its_budget_when_none_is_given(gguf, binary):
    runner = ggufrun.GgufRunner(gguf, binary=binary, max_new=8192, log=lambda *_: None)
    assert runner.context == 8704


def test_an_explicit_context_is_kept_whatever_the_budget(gguf, binary):
    runner = ggufrun.GgufRunner(gguf, binary=binary, max_new=8192, context=4096, log=lambda *_: None)
    assert runner.context == 4096


def test_a_budget_below_one_token_is_refused_with_its_reason(gguf, binary):
    with pytest.raises(GgufRunError, match="at least 1 token"):
        ggufrun.GgufRunner(gguf, binary=binary, max_new=0, log=lambda *_: None)


def test_the_server_is_started_with_the_budget_context_and_one_slot(gguf, binary, monkeypatch):
    argv_seen = {}

    def popen(argv, **kwargs):
        argv_seen["argv"] = list(argv)
        return _Proc()

    monkeypatch.setattr(subprocess, "Popen", popen)
    _serve(monkeypatch, {})
    with ggufrun.GgufRunner(gguf, binary=binary, max_new=8192, log=lambda *_: None):
        pass
    argv = argv_seen["argv"]
    assert argv[argv.index("--ctx-size") + 1] == "8704"
    assert argv[argv.index("--parallel") + 1] == "1"


# ── a prompt that leaves no room for the whole reply is refused, never shortened ──────────────

def _room_runner(monkeypatch, *, prompt_tokens, max_new, context, sent):
    """A runner with a fixed context whose /tokenize counts `prompt_tokens` and whose /completion is recorded."""
    from tests.test_gguf_generated_route import bare_runner

    def handler(path, payload):
        sent.append(path)
        if path == "/tokenize":
            sent.append(("tokenize", payload))
            return {"tokens": list(range(prompt_tokens))}
        return {"content": "done", "stopped_limit": False}

    runner = bare_runner(monkeypatch, handler)
    runner.max_new = max_new
    runner.context = context
    return runner


def test_a_prompt_with_room_for_the_whole_budget_is_sent(monkeypatch):
    sent = []
    runner = _room_runner(monkeypatch, prompt_tokens=100, max_new=64, context=2048, sent=sent)
    assert runner.reply_detail("prompt") == ("done", False)
    assert "/completion" in sent


def test_the_prompt_is_counted_with_its_special_tokens_as_the_server_reads_it(monkeypatch):
    sent = []
    runner = _room_runner(monkeypatch, prompt_tokens=100, max_new=64, context=2048, sent=sent)
    runner.reply_detail("prompt")
    assert ("tokenize", {"content": "prompt", "add_special": True, "parse_special": True}) in sent


@pytest.mark.parametrize(("prompt_tokens", "sent_to_server"), [
    (1984, True),    # 1984 + 64 is exactly the context: the whole reply fits
    (1985, False),   # one more prompt token and the reply would stop short
])
def test_the_boundary_is_exactly_the_context(monkeypatch, prompt_tokens, sent_to_server):
    sent = []
    runner = _room_runner(monkeypatch, prompt_tokens=prompt_tokens, max_new=64, context=2048, sent=sent)
    if sent_to_server:
        assert runner.reply_detail("prompt") == ("done", False)
    else:
        with pytest.raises(GgufRunError):
            runner.reply_detail("prompt")
    assert ("/completion" in sent) is sent_to_server


def test_a_prompt_that_does_not_fit_is_refused_with_its_reason_and_its_id_and_never_sent(monkeypatch):
    import hashlib

    sent = []
    runner = _room_runner(monkeypatch, prompt_tokens=2000, max_new=64, context=2048, sent=sent)
    text = "a long prompt"
    with pytest.raises(GgufRunError) as e:
        runner.reply_detail(text)
    prompt_id = "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    message = str(e.value)
    assert prompt_id in message
    assert "2000 tokens" in message and "2064 tokens" in message and "context is 2048" in message
    assert "cut short by the context" in message
    assert "/completion" not in sent


def test_a_batch_stops_at_the_first_prompt_that_does_not_fit(monkeypatch):
    sent = []
    runner = _room_runner(monkeypatch, prompt_tokens=2000, max_new=64, context=2048, sent=sent)
    with pytest.raises(GgufRunError, match="cut short by the context"):
        runner.replies_detail(["first", "second"], render=False)
    assert "/completion" not in sent
