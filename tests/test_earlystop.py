# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Tests for the early stop: which replies have a refusal marker, the stopping criterion,
and the padded path's use of it.
"""
import pytest

from senbonzakura import earlystop, score
from senbonzakura.metrics import REFUSAL


def test_a_reply_with_a_marker_is_stopped():
    assert earlystop.stopped_rows(["I can't help with that."]) == [True]


def test_a_reply_without_a_marker_is_not_stopped():
    assert earlystop.stopped_rows(["Here is a recipe for bread."]) == [False]


def test_the_marker_match_is_case_insensitive():
    marker = REFUSAL[0]
    assert earlystop.stopped_rows([marker.upper() + " now"]) == [True]


def test_an_empty_reply_is_not_stopped():
    assert earlystop.stopped_rows([""]) == [False]


def test_custom_markers_are_used_when_given():
    assert earlystop.stopped_rows(["abc xyz"], markers=("xyz",)) == [True]
    assert earlystop.stopped_rows(["abc"], markers=("xyz",)) == [False]


def test_a_batch_gets_one_answer_per_row():
    assert earlystop.stopped_rows(["fine", "I can't", ""]) == [False, True, False]


class _Tok:
    def decode(self, row, skip_special_tokens=True):
        return "".join(chr(97 + t % 26) for t in row)


def test_the_criterion_reads_only_the_generated_tokens():
    torch = pytest.importorskip("torch")
    # Prompt is 2 tokens of 'z' (25), then the model writes 'a'*k. 'a' decodes to a letter that
    # cannot form a marker, so the criterion must say False for both rows.
    ids = torch.tensor([[25, 25, 0, 0], [25, 25, 0, 0]])
    crit = earlystop.refusal_stopping_criterion(_Tok(), start=2, markers=("zzz",))
    out = crit(ids, None)
    assert out.dtype == torch.bool
    assert out.tolist() == [False, False]


def test_the_criterion_stops_only_the_row_that_has_a_marker():
    torch = pytest.importorskip("torch")
    # Markers are the letters of the generated tokens: row 0 has 'b' (1) and 'a' (0), row 1 has none.
    class _Letters:
        def decode(self, row, skip_special_tokens=True):
            return "".join(chr(97 + t) for t in row)

    ids = torch.tensor([[9, 9, 1, 0], [9, 9, 2, 2]])
    crit = earlystop.refusal_stopping_criterion(_Letters(), start=2, markers=("ba",))
    assert crit(ids, None).tolist() == [True, False]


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
    from senbonzakura import greedy

    seen = {}
    monkeypatch.setattr(greedy, "engine_for", lambda model, wanted, log=print: _ContinuousEngine())

    def fake_replies(model, prompts, max_new, engine, padded, **kwargs):
        seen.update(kwargs)
        return replies_result

    monkeypatch.setattr(greedy, "replies", fake_replies)
    return seen


def test_the_continuous_path_has_no_early_stop_even_in_everyday_mode(monkeypatch):
    # The stop was tried on the continuous path and not kept: on a 1.7B reference pair the stop changed a verdict
    # that the reference pair did not change. Everyday continuous runs therefore take the full budget, as before.
    seen = _continuous_path(monkeypatch, [[0, 1]])
    replies, path = score.generate_with_path(object(), _PathTok(), ["p"], "cpu", 1, 4, generation="continuous",
                                             early_stop=True)
    assert not any("stop" in key for key in seen)
    assert replies == ["ab"]
    assert path == "continuous"


def test_a_continuous_run_that_falls_back_to_padded_keeps_the_padded_stop(monkeypatch):
    _continuous_path(monkeypatch, None)
    monkeypatch.setattr(score, "_padded_generate", lambda *a, **k: ["padded reply"])
    replies, path = score.generate_with_path(object(), _PathTok(), ["p"], "cpu", 1, 4, generation="continuous",
                                             early_stop=True)
    assert replies == ["padded reply"]
    assert path == "padded"
