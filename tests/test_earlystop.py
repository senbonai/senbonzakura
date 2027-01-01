# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Tests for the early stop: when a reply may be cut, and the padded path's stopping criterion."""

import inspect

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


def test_the_continuous_path_never_stops_a_reply_early(monkeypatch):
    seen = _continuous_path(monkeypatch, [[97, 98]])
    replies, path = score.generate_with_path(object(), _PathTok(), ["p"], "cpu", 1, 4, early_stop=True)
    assert replies == ["ab"] and path == "continuous"
    assert "new_stop" not in seen
    assert "new_stop" not in inspect.signature(greedy.replies).parameters
    assert "new_stop" not in inspect.signature(greedy.continuous).parameters


def test_a_continuous_run_that_falls_back_to_padded_keeps_the_padded_stop(monkeypatch):
    _continuous_path(monkeypatch, None)
    given = {}
    monkeypatch.setattr(score, "_padded_generate", lambda *a, **k: given.update(k) or ["padded reply"])
    replies, path = score.generate_with_path(object(), _PathTok(), ["p"], "cpu", 1, 4, early_stop=True)
    assert replies == ["padded reply"] and path == "padded" and given["early_stop"] is True

