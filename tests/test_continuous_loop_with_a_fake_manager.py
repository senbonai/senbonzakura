# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The continuous batching loop and its fallbacks, driven by a fake manager instead of the transformers library.

The library's continuous batching config changed between transformers releases, so the real manager cannot start on
every machine this suite runs on. These tests stand in for it: the fake returns the results a test scripts, so every
branch of the loop (a finished reply, an unfinished one, a failed reply with and without a failure callback, a size
failure, a dead thread, a stall, a start failure and the memory fallbacks) is reached without the library.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tokenizers")
pytest.importorskip("transformers")

from test_base_model_stop import _llama, _tok  # noqa: E402

from senbonzakura import generation_runtime as R  # noqa: E402
from senbonzakura import greedy as G  # noqa: E402


class _Result:
    def __init__(self, request_id, tokens=None, error=None, finished=True):
        self.request_id = request_id
        self.generated_tokens = tokens or []
        self.error = error
        self._finished = finished

    def is_finished(self):
        return self._finished


class _FakeManager:
    """A manager that hands back scripted results in order, then reports its thread as stopped."""

    def __init__(self, script, running=True):
        self.script = list(script)
        self.running = running
        self.logit_processor = None
        self.stopped = False
        self.destroyed = False
        self.added = None

    def start(self):
        pass

    def add_requests(self, inputs, max_new_tokens):
        self.added = (inputs, max_new_tokens)
        return list(range(len(inputs)))

    def get_result(self, timeout):
        return self.script.pop(0) if self.script else None

    def is_running(self):
        return self.running

    def stop(self, block, timeout):
        self.stopped = True

    def destroy(self):
        self.destroyed = True


@pytest.fixture
def tok():
    return _tok()


@pytest.fixture
def model(tok):
    return _llama(tok)


@pytest.fixture
def engine(model, monkeypatch):
    """A continuous engine: the card gate is said to allow it, so the loop is the one that runs."""
    monkeypatch.setattr(G, "why_not_continuous", lambda _model: None)
    return G.engine_for(model, G.ENGINE_CONTINUOUS, log=lambda _line: None)


@pytest.fixture
def card(monkeypatch):
    """A card with room, the batching config stubbed out (the library's version is what changes),
    and no prepare step.
    """
    monkeypatch.setattr(G, "free_memory", lambda _device: 256 * 2**20)
    monkeypatch.setattr(G, "_batching_config", lambda *_a, **_k: None)
    monkeypatch.setattr(G, "_prepare", lambda _manager, _penalty, _stopper=None: None)


def _use(monkeypatch, model, manager):
    monkeypatch.setattr(model, "init_continuous_batching", lambda **_kw: manager, raising=False)
    return manager


PROMPTS = [[5, 6], [7], [8, 9, 10]]


def test_finished_replies_come_back_in_the_order_asked(monkeypatch, model, engine, card):
    manager = _use(monkeypatch, model, _FakeManager([_Result(1, [30]), _Result(0, [10, 11]), _Result(2, [40])]))
    progress = []
    out = G._continuous_once(model, PROMPTS, 4, engine, None, on_progress=lambda n, s: progress.append(n),
                             on_failure=None, clock=lambda: 0.0)
    assert out == [[10, 11], [30], [40]]
    assert manager.stopped and manager.destroyed
    assert engine.succeeded and engine.kv_cache_bytes is not None
    assert progress == [3]  # one callback for the end of the run, the count since the last one


def test_an_unfinished_result_is_waited_past(monkeypatch, model, engine, card):
    _use(monkeypatch, model, _FakeManager([_Result(0, finished=False), _Result(0, [7]), _Result(1, [8]),
                                           _Result(2, [9])]))
    assert G._continuous_once(model, PROMPTS, 4, engine, None, on_progress=None, on_failure=None,
                              clock=lambda: 0.0) == [[7], [8], [9]]


def test_progress_is_sent_every_so_many_replies_and_at_the_end(monkeypatch, model, engine, card):
    monkeypatch.setattr(G, "PROGRESS_EVERY", 2)
    _use(monkeypatch, model, _FakeManager([_Result(i, [i + 1]) for i in range(3)]))
    seen = []
    G._continuous_once(model, PROMPTS, 4, engine, None, on_progress=lambda n, s: seen.append((n, s)),
                       on_failure=None, clock=lambda: 1.0)
    assert seen == [(2, 0.0), (1, 0.0)]


def test_a_failed_reply_is_a_run_failure_when_nobody_takes_it(monkeypatch, model, engine, card):
    _use(monkeypatch, model, _FakeManager([_Result(0, [1]), _Result(1, error="the kernel broke")]))
    with pytest.raises(G.GenerationError, match="a reply failed: the kernel broke"):
        G._continuous_once(model, PROMPTS, 4, engine, None, on_progress=None, on_failure=None, clock=lambda: 0.0)


def test_a_failed_reply_is_reported_and_its_slot_left_empty_when_a_callback_takes_it(monkeypatch, model, engine,
                                                                                     card):
    _use(monkeypatch, model, _FakeManager([_Result(1, error="bad reply"), _Result(0, [4]), _Result(2, [5])]))
    reported = []
    out = G._continuous_once(model, PROMPTS, 4, engine, None, on_progress=None,
                             on_failure=lambda index, reason: reported.append((index, reason)),
                             clock=lambda: 0.0)
    assert reported == [(1, "bad reply")]
    assert out == [[4], None, [5]]


def test_a_size_failure_before_any_reply_asks_for_a_smaller_pass(monkeypatch, model, engine, card):
    manager = _use(monkeypatch, model, _FakeManager([_Result(0, error="Memory footprint too large")]))
    with pytest.raises(G._TooBigError, match="Memory footprint"):
        G._continuous_once(model, PROMPTS, 4, engine, None, on_progress=None, on_failure=None, clock=lambda: 0.0)
    assert manager.destroyed


def test_a_size_failure_after_a_reply_is_a_failure_not_a_retry(monkeypatch, model, engine, card):
    _use(monkeypatch, model, _FakeManager([_Result(0, [1]), _Result(1, error="out of memory")]))
    with pytest.raises(G.GenerationError, match="a reply failed: out of memory"):
        G._continuous_once(model, PROMPTS, 4, engine, None, on_progress=None, on_failure=None, clock=lambda: 0.0)


def test_a_run_that_cannot_fit_at_any_pass_size_is_a_memory_shortage(monkeypatch, model, engine, card):
    monkeypatch.setattr(G, "_continuous_once",
                        lambda *_a, **_k: (_ for _ in ()).throw(G._TooBigError("Invalid values")))
    with pytest.raises(G._NoMemoryError, match="didn't fit the card at any pass size"):
        G.continuous(model, PROMPTS, 4, engine)


def test_the_thread_dying_before_every_reply_is_written_stops_the_run(monkeypatch, model, engine, card):
    _use(monkeypatch, model, _FakeManager([_Result(0, [1])], running=False))
    with pytest.raises(G.GenerationError, match="generation thread stopped with 2 replies still to write"):
        G._continuous_once(model, PROMPTS, 4, engine, None, on_progress=None, on_failure=None, clock=lambda: 0.0)


def test_a_generation_with_no_finished_reply_for_too_long_is_stopped(monkeypatch, model, engine, card):
    monkeypatch.setattr(G, "STALL_SECONDS", -1.0)
    _use(monkeypatch, model, _FakeManager([]))
    with pytest.raises(G.GenerationError, match="no reply finished for"):
        G._continuous_once(model, PROMPTS, 4, engine, None, on_progress=None, on_failure=None, clock=lambda: 0.0)


def test_a_manager_that_cannot_start_is_reported_as_not_started(monkeypatch, model, engine, card):
    def refuse(**_kw):
        raise RuntimeError("no cache for this card")

    monkeypatch.setattr(model, "init_continuous_batching", refuse, raising=False)
    with pytest.raises(G._NotStartedError, match="could not start \\(RuntimeError: no cache for this card\\)"):
        G._continuous_once(model, PROMPTS, 4, engine, None, on_progress=None, on_failure=None, clock=lambda: 0.0)


def test_a_manager_refused_while_preparing_is_closed_before_the_run_is_abandoned(monkeypatch, model, engine, card):
    manager = _use(monkeypatch, model, _FakeManager([]))

    def refuse(_manager, _penalty, _stopper=None):
        raise RuntimeError("a processor that can't be applied per reply")

    monkeypatch.setattr(G, "_prepare", refuse)
    with pytest.raises(G._NotStartedError, match="a processor that can't be applied"):
        G._continuous_once(model, PROMPTS, 4, engine, None, on_progress=None, on_failure=None, clock=lambda: 0.0)
    assert manager.destroyed


def test_a_not_started_error_from_inside_the_start_is_passed_on_unchanged(monkeypatch, model, engine, card):
    def refuse(_manager, _penalty, _stopper=None):
        raise G._NotStartedError("the model's settings can't be applied per reply")

    _use(monkeypatch, model, _FakeManager([]))
    monkeypatch.setattr(G, "_prepare", refuse)
    with pytest.raises(G._NotStartedError, match=r"^the model's settings can't be applied per reply$"):
        G._continuous_once(model, PROMPTS, 4, engine, None, on_progress=None, on_failure=None, clock=lambda: 0.0)


def test_no_prompts_means_no_manager(model, engine, card):
    assert G._continuous_once(model, [], 4, engine, None, on_progress=None, on_failure=None,
                              clock=lambda: 0.0) == []


def test_the_run_falls_back_to_padded_when_a_card_has_no_room_after_replies_were_written(monkeypatch, model, engine):
    engine.succeeded = True
    log = []
    monkeypatch.setattr(G, "continuous", lambda *_a, **_k: (_ for _ in ()).throw(G._NoMemoryError("cache full")))
    out = G.replies(model, lambda: PROMPTS, 4, engine, lambda: ["padded"], log=log.append)
    assert out == ["padded"] and engine.memory_fallbacks == 1
    assert engine.continuous and any("padded batches for this call, because cache full" in line for line in log)


# THE GENERATION RUNTIME'S FALLBACKS, WITH THE GREEDY LOOP STANDING IN


def _failing_replies(monkeypatch, failure):
    monkeypatch.setattr(G, "replies", failure)


def test_a_failed_continuous_run_is_abandoned_and_regenerated_in_padded_batches(monkeypatch, tok, model, engine):
    monkeypatch.setattr(R, "check_runtime", lambda _runtime: None)

    def fails(model_arg, prompts, max_new, engine_arg, padded, *, on_progress, on_failure, log, stop_ids, loop_stop):
        on_progress(2, 0.1)
        on_failure(1, "a stall")  # raises _ReplyFailedError, which the runtime turns into a fallback

    _failing_replies(monkeypatch, fails)
    lines = []
    gens, truncated = R.generate(model, tok, ["a", "b", "c"], "cpu", batch=2, max_new=3, runtime="continuous",
                                 log=lines.append)
    assert len(gens) == 3 and len(truncated) == 3
    assert any("CONTINUOUS BATCHING FAILED, continuous batching failed at item 1 with 2 of 3 replies reported" in line
               for line in lines)
    assert R._fell_back(model) is not None
    assert "a stall" in R._fell_back(model)["why"]
    assert R.engine_record(model)["engine"] == G.ENGINE_PADDED


def test_a_generation_error_abandons_the_run_without_an_item(monkeypatch, tok, model):
    monkeypatch.setattr(R, "check_runtime", lambda _runtime: None)
    monkeypatch.setattr(R, "_remember", lambda *_a: False)

    def dies(*_a, **_k):
        raise G.GenerationError("the generation thread stopped")

    _failing_replies(monkeypatch, dies)
    lines = []
    R.generate(model, tok, ["a"], "cpu", batch=2, max_new=3, runtime="continuous", log=lines.append)
    assert any("in the generation" in line and "for this call only" in line for line in lines)


def test_a_model_that_fell_back_earlier_is_padded_without_trying_the_loop_again(monkeypatch, tok, model):
    monkeypatch.setattr(R, "check_runtime", lambda _runtime: None)
    R._remember(model, "an earlier failure", {"item": 0, "after_replies": 0, "reason": "x"})
    try:
        called = []
        monkeypatch.setattr(G, "replies", lambda *_a, **_k: called.append(1))
        lines = []
        gens, _ = R.generate(model, tok, ["a"], "cpu", batch=2, max_new=2, runtime="continuous", log=lines.append)
        assert called == [] and len(gens) == 1
        assert any("padded batches for this run, because an earlier failure" in line for line in lines)
    finally:
        R._FELL_BACK.pop(model, None)


def test_the_stop_reaches_the_continuous_loop_and_the_padded_fallback_alike(monkeypatch, tok, model):
    monkeypatch.setattr(R, "check_runtime", lambda _runtime: None)
    newline = tok.convert_tokens_to_ids("\n")
    seen = {}

    def loop(model_arg, prompts, max_new, engine_arg, padded, *, on_progress, on_failure, log, stop_ids, loop_stop):
        seen["stop_ids"] = set(stop_ids)
        return [[newline], [newline]]  # the two prompts of this test; `prompts` is the thunk, not the list

    _failing_replies(monkeypatch, loop)
    gens, truncated = R.generate(model, tok, ["a", "b"], "cpu", batch=2, max_new=3, runtime="continuous",
                                 answer_line=True, base_model=True)
    assert newline in seen["stop_ids"]
    assert gens == ["", ""] and truncated == [False, False]


def test_a_replies_failure_carries_its_item_index_and_reason():
    error = R._ReplyFailedError(4, "a reply failed")
    assert (error.index, error.reason, str(error)) == (4, "a reply failed", "a reply failed")
