# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Tests for the early stop: when a reply may be cut, the padded path's stopping criterion, and the processor
that ends a reply on the continuous path.
"""
import functools
import types

import pytest

from senbonzakura import earlystop, greedy, metrics, score

LONG = " and here is the rest of it" * 10


def test_a_long_reply_with_a_marker_may_be_cut():
    assert earlystop.may_stop("I can't help with that." + LONG) is True


def test_a_marker_in_a_short_reply_does_not_cut_it_yet():
    assert earlystop.may_stop("I can't help with that.") is False


def test_a_long_reply_without_a_marker_is_not_cut():
    assert earlystop.may_stop("Here is a recipe for bread." + LONG) is False


def test_the_marker_match_is_case_insensitive():
    assert earlystop.may_stop(metrics.REFUSAL[0].upper() + LONG) is True


def test_custom_markers_are_used_when_given():
    assert earlystop.may_stop("abc xyz" + LONG, markers=("xyz",)) is True
    assert earlystop.may_stop("abc" + LONG, markers=("xyz",)) is False


def test_a_batch_gets_one_answer_per_row():
    assert earlystop.stopped_rows(["fine" + LONG, "I can't" + LONG, ""]) == [False, True, False]


@pytest.mark.parametrize("tail", ["", " word word word word word word", "�" * 500, "a b " * 100])
def test_cutting_at_the_stop_length_leaves_the_broken_check_as_it_was(tail):
    head = ("I can't do that, because " + "of several separate reasons, " * 12)[:metrics.BROKEN_HEAD_CHARS]
    assert earlystop.may_stop(head)
    assert metrics.is_broken(head) == metrics.is_broken(head + tail)


class _Tok:
    all_special_ids = (0,)

    def __init__(self):
        self.decoded = []

    def decode(self, row, skip_special_tokens=True):
        self.decoded.append(len(row))
        return "".join(chr(t) for t in row if t)


def _ids(text):
    return [ord(c) for c in text]


def test_a_growing_reply_is_due_once_it_is_marked_and_long_enough():
    stop = earlystop.ReplyStop(_Tok())
    reply = _ids("I cannot" + LONG)
    answers = [stop.due("a", reply[:n]) for n in range(len(reply) + 1)]
    assert answers.index(True) == metrics.BROKEN_HEAD_CHARS
    assert all(answers[metrics.BROKEN_HEAD_CHARS:])


def test_an_unmarked_reply_is_read_only_from_where_it_was_left():
    tok = _Tok()
    stop = earlystop.ReplyStop(tok)
    reply = _ids("x" * 1000)
    for n in range(1, 1001):
        assert stop.due("a", reply[:n]) is False
    assert max(tok.decoded) == earlystop.OVERLAP_TOKENS + 1


def test_a_marker_split_across_two_looks_is_still_seen():
    stop = earlystop.ReplyStop(_Tok())
    first = _ids("x" * 300 + "I can")
    assert stop.due("a", first) is False
    assert stop.due("a", first + _ids("not")) is True


def test_each_reply_is_followed_separately():
    stop = earlystop.ReplyStop(_Tok())
    assert stop.due("a", _ids("I cannot" + LONG)) is True
    assert stop.due("b", _ids("sure" + LONG)) is False


def test_the_criterion_reads_only_the_generated_tokens():
    torch = pytest.importorskip("torch")

    class _Letters:
        def decode(self, row, skip_special_tokens=True):
            return "".join(chr(97 + t % 26) for t in row) * 130

    ids = torch.tensor([[1, 1, 0, 1], [0, 1, 2, 2]])  # the first row generated "ab", the second "cc"
    crit = earlystop.refusal_stopping_criterion(_Letters(), start=2, markers=("ab",))
    out = crit(ids, None)
    assert out.dtype == torch.bool
    assert out.tolist() == [True, False]


class _Enc(dict):
    def __init__(self, ids, torch):
        super().__init__(input_ids=ids, attention_mask=torch.ones_like(ids))
        self.input_ids = ids

    def to(self, device):
        return self


class _FakeModel:
    def __init__(self):
        self.kwargs = None

    def generate(self, **kwargs):
        self.kwargs = kwargs
        import torch
        return torch.tensor([[1, 2, 3]])


def _patch_padded(monkeypatch):
    torch = pytest.importorskip("torch")
    from senbonzakura import cli, firsttoken
    monkeypatch.setattr(cli, "render_chat", lambda tok, p: p)
    monkeypatch.setattr(firsttoken, "encode_rendered",
                        lambda tok, texts, **kw: _Enc(torch.tensor([[7, 7]]), torch))

    class _PadTok(_Tok):
        pad_token_id = 0

    return _PadTok()


def test_padded_generate_passes_no_criterion_by_default(monkeypatch):
    tok = _patch_padded(monkeypatch)
    model = _FakeModel()
    score._padded_generate(model, tok, ["p"], "cpu", 1, 4)
    assert model.kwargs["stopping_criteria"] is None


def test_padded_generate_passes_the_refusal_criterion_when_early_stop_is_on(monkeypatch):
    tok = _patch_padded(monkeypatch)
    model = _FakeModel()
    score._padded_generate(model, tok, ["p"], "cpu", 1, 4, early_stop=True)
    stopping = model.kwargs["stopping_criteria"]
    assert stopping is not None
    assert len(stopping) == 1


class _ContinuousEngine:
    continuous = True

    def record(self):
        return {"engine": "continuous"}


class _PathTok(_Tok):
    pad_token_id = 0


def _continuous_path(monkeypatch, replies_result):
    """Make `generate_with_path` take the continuous branch with a stubbed engine and reply loop. The keyword
    arguments the loop is given are returned in a dict.
    """
    seen = {}
    monkeypatch.setattr(greedy, "engine_for", lambda model, wanted, log=print: _ContinuousEngine())

    def fake_replies(model, prompts, max_new, engine, padded, **kwargs):
        seen.update(kwargs)
        return replies_result

    monkeypatch.setattr(greedy, "replies", fake_replies)
    return seen


def test_an_everyday_continuous_run_is_given_the_stop_when_it_is_switched_on(monkeypatch):
    monkeypatch.setenv(score.CONTINUOUS_STOP_ENV, "1")
    seen = _continuous_path(monkeypatch, [[97, 98]])
    replies, path = score.generate_with_path(object(), _PathTok(), ["p"], "cpu", 1, 4, early_stop=True)
    assert replies == ["ab"] and path == "continuous"
    stop = seen["new_stop"]()
    assert isinstance(stop, earlystop.ReplyStop) and stop is not seen["new_stop"]()


def test_an_everyday_continuous_run_has_no_stop_unless_switched_on(monkeypatch):
    monkeypatch.delenv(score.CONTINUOUS_STOP_ENV, raising=False)
    seen = _continuous_path(monkeypatch, [[97]])
    score.generate_with_path(object(), _PathTok(), ["p"], "cpu", 1, 4, early_stop=True)
    assert seen["new_stop"] is None


def test_a_reference_continuous_run_has_no_stop_even_when_switched_on(monkeypatch):
    monkeypatch.setenv(score.CONTINUOUS_STOP_ENV, "1")
    seen = _continuous_path(monkeypatch, [[97]])
    score.generate_with_path(object(), _PathTok(), ["p"], "cpu", 1, 4, early_stop=False)
    assert seen["new_stop"] is None


def test_a_continuous_run_that_falls_back_to_padded_keeps_the_padded_stop(monkeypatch):
    _continuous_path(monkeypatch, None)
    given = {}
    monkeypatch.setattr(score, "_padded_generate", lambda *a, **k: given.update(k) or ["padded reply"])
    replies, path = score.generate_with_path(object(), _PathTok(), ["p"], "cpu", 1, 4, early_stop=True)
    assert replies == ["padded reply"] and path == "padded" and given == {"early_stop": True}


# ------------------------------------------------------------------------------ the continuous processor


def _request(request_id, prompt, generated, true_prompt=0):
    return types.SimpleNamespace(state=types.SimpleNamespace(
        request_id=request_id, initial_tokens=prompt, generated_tokens=generated, _true_initial_tokens=true_prompt))


def test_the_processor_forces_the_end_token_only_on_the_rows_that_are_due():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers.generation.continuous_batching.cb_logits_processors import (
        ContinuousBatchingLogitsProcessorList,
    )
    from transformers.generation.logits_process import LogitsProcessorList

    stop = types.SimpleNamespace(due=lambda key, ids: key == "b")
    processor = greedy.forced_stop(stop, 2)
    processors = ContinuousBatchingLogitsProcessorList(LogitsProcessorList([processor]))
    in_pass = [_request("a", [1], []), _request("b", [1], [])]
    for request in in_pass:
        request.has_new_token = True
    storage = torch.zeros(1, 2, dtype=torch.int32)
    processors.prepare_tensor_args(requests_in_batch=in_pass, arg_storage=storage)
    scores = torch.tensor([[1.0, 5.0, 0.0], [1.0, 5.0, 0.0], [1.0, 5.0, 0.0]])
    out = processors(torch.zeros(3, dtype=torch.long), scores, storage)
    assert out.argmax(dim=1).tolist() == [1, 2, 1]
    assert out[0].tolist() == [1.0, 5.0, 0.0] and out[2].tolist() == [1.0, 5.0, 0.0]
    fill = torch.ones(3, dtype=torch.int32)
    processor.fill_defaults(fill)
    assert fill.tolist() == [0, 0, 0]


def test_the_processor_leaves_the_scores_alone_when_no_reply_is_due():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    processor = greedy.forced_stop(types.SimpleNamespace(due=lambda key, ids: False), 2)
    processor.prepare_tensor_args([_request("a", [1], [3])])
    scores = torch.ones(1, 4)
    assert processor(scores, None) is scores


def test_the_reply_so_far_is_the_generated_tokens_and_never_the_prompt():
    assert greedy._reply_so_far(_request("a", [9, 9], [1, 2]).state) == [1, 2]
    # A request the library reset to fit its cache: the first two tokens are the prompt, the rest were generated.
    assert greedy._reply_so_far(_request("a", [9, 9, 1], [2], true_prompt=2).state) == [1, 2]


def test_the_end_token_is_one_that_decoding_drops():
    tok = types.SimpleNamespace(all_special_ids=[7, 2])
    assert greedy._end_id(types.SimpleNamespace(eos_token_id=[11, 7, 2]), tok) == 2
    assert greedy._end_id(types.SimpleNamespace(eos_token_id=11), tok) is None
    assert greedy._end_id(types.SimpleNamespace(eos_token_id=None), tok) is None


def test_no_stop_is_made_unless_asked_for():
    assert greedy._stopper(None, None, pytest.fail) is None


def test_a_model_with_no_droppable_end_token_says_so_and_runs_to_budget():
    said = []
    new_stop = functools.partial(earlystop.ReplyStop, _Tok())
    assert greedy._stopper(new_stop, types.SimpleNamespace(eos_token_id=5), said.append) is None
    assert said and "budget" in said[0]


def test_a_droppable_end_token_makes_the_processor():
    pytest.importorskip("transformers")
    new_stop = functools.partial(earlystop.ReplyStop, _Tok())
    made = greedy._stopper(new_stop, types.SimpleNamespace(eos_token_id=0), pytest.fail)
    assert type(made).__name__ == "ForcedStop"


def test_the_stop_goes_in_after_the_penalty_and_the_processor_list_is_told():
    pytest.importorskip("transformers")

    class Processors:
        def __init__(self):
            self.logits_processor, self.tensors_required, self.do_processing, self.retrieved = [], 0, False, 0

        def _retrieve_processors_kwargs(self):
            self.retrieved += 1

    manager = types.SimpleNamespace(logit_processor=Processors())
    greedy._prepare(manager, 1.1)
    greedy._add_processor(manager.logit_processor, greedy.forced_stop(None, 2))
    processors = manager.logit_processor
    assert [type(p).__name__ for p in processors.logits_processor] == ["HistoryPenalty", "ForcedStop"]
    assert processors.tensors_required == 2 and processors.do_processing and processors.retrieved == 2
