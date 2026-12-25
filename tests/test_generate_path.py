# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Tests for generate_with_path: the generation path the replies came from, fallback included."""
from senbonzakura import greedy, score


class _Tok:
    def decode(self, row, skip_special_tokens=True):
        return "".join(chr(97 + t) for t in row)


def _engine(kind):
    return greedy.Engine(kind, None)


def _patch(monkeypatch, *, kind, rows, padded_out=("padded-reply",)):
    monkeypatch.setattr(greedy, "engine_for", lambda model, wanted, log=print: _engine(kind))
    monkeypatch.setattr(greedy, "replies", lambda model, unpadded, max_new, engine, hb, log=print: rows)
    monkeypatch.setattr(score, "_padded_generate", lambda *a, **k: list(padded_out))


def test_continuous_replies_report_the_continuous_path(monkeypatch):
    _patch(monkeypatch, kind=greedy.ENGINE_CONTINUOUS, rows=[[0, 1], [2]])
    replies, path = score.generate_with_path(object(), _Tok(), ["p1", "p2"], "cpu")
    assert replies == ["ab", "c"]
    assert path == greedy.ENGINE_CONTINUOUS


def test_a_continuous_request_that_falls_back_reports_padded(monkeypatch):
    _patch(monkeypatch, kind=greedy.ENGINE_CONTINUOUS, rows=None)
    replies, path = score.generate_with_path(object(), _Tok(), ["p1"], "cpu")
    assert replies == ["padded-reply"]
    assert path == greedy.ENGINE_PADDED


def test_a_padded_engine_reports_padded(monkeypatch):
    _patch(monkeypatch, kind=greedy.ENGINE_PADDED, rows=None)
    replies, path = score.generate_with_path(object(), _Tok(), ["p1"], "cpu")
    assert replies == ["padded-reply"]
    assert path == greedy.ENGINE_PADDED


def test_generate_keeps_its_old_return_shape(monkeypatch):
    _patch(monkeypatch, kind=greedy.ENGINE_CONTINUOUS, rows=[[0]])
    assert score.generate(object(), _Tok(), ["p1"], "cpu") == ["a"]


def test_the_refusal_result_is_stamped_with_the_path_it_used():
    from senbonzakura import reference
    stamped = reference.stamp({"n": 1}, greedy.ENGINE_PADDED)
    assert reference.recorded_path(stamped) == greedy.ENGINE_PADDED

