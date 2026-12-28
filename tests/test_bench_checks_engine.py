# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The engine switch for the IFEval checks: which engine answers, what the fallback does, and what is refused.

The parity of the two engines is proven in `test_bench_checks_parity.py`. These tests cover the switch
itself: the default is Python, an unknown value is refused loudly, the Rust engine is the one called
when it is chosen, and an item the Rust scans cannot take is marked by Python with the same record.
"""

import unicodedata

import pytest

from senbonzakura import _native
from senbonzakura.scorers import ifeval as m
from senbonzakura.scorers import score_ifeval
from senbonzakura.scorers._core import ScorerError


@pytest.fixture
def compiled_tables_match_this_python(monkeypatch):
    # The engine switch is what these tests check. Whether the compiled tables match the interpreter is
    # checked in test_ifeval_engine_unicode.py, so the switch is tested here on any Python version.
    monkeypatch.setattr(_native, "bench_checks_unicode_version", lambda: unicodedata.unidata_version)


def test_the_default_engine_is_python(monkeypatch):
    monkeypatch.delenv(m.ENGINE_ENV, raising=False)
    assert m._engine() == "python"


def test_an_unknown_engine_is_refused_with_its_name(monkeypatch):
    monkeypatch.setenv(m.ENGINE_ENV, "fortran")
    with pytest.raises(ScorerError, match=r"SENBONZAKURA_IFEVAL_ENGINE must be one of .*'fortran'"):
        score_ifeval("text", ["punctuation:no_comma"], [{}])


def test_the_rust_engine_is_the_one_called_when_chosen(monkeypatch, compiled_tables_match_this_python):
    calls = []
    real = _native.bench_checks_score

    def spy(text, ids, kwargs):
        calls.append((text, list(ids)))
        return real(text, ids, kwargs)

    monkeypatch.setattr(_native, "bench_checks_score", spy)
    monkeypatch.setenv(m.ENGINE_ENV, "rust")
    result = score_ifeval("a, b", ["punctuation:no_comma"], [{}])
    assert calls == [("a, b", ["punctuation:no_comma"])]
    assert result.detail["strict"] == [False]


def test_the_python_engine_never_calls_the_rust_one(monkeypatch):
    def boom(*args):
        raise AssertionError("the Python engine must not call the Rust checks")

    monkeypatch.setattr(_native, "bench_checks_score", boom)
    monkeypatch.setenv(m.ENGINE_ENV, "python")
    assert score_ifeval("a, b", ["punctuation:no_comma"], [{}]).detail["strict"] == [False]


def test_an_item_the_rust_scans_refuse_is_marked_by_python(monkeypatch):
    monkeypatch.setattr(_native, "bench_checks_score", lambda *a: None)
    monkeypatch.setenv(m.ENGINE_ENV, "rust")
    fell_back = score_ifeval("hello there", ["punctuation:no_comma"], [{}]).to_dict()
    monkeypatch.setenv(m.ENGINE_ENV, "python")
    plain = score_ifeval("hello there", ["punctuation:no_comma"], [{}]).to_dict()
    assert fell_back == plain


def test_a_language_record_comes_back_as_the_python_dict(monkeypatch):
    monkeypatch.setenv(m.ENGINE_ENV, "rust")
    result = score_ifeval("les des est pour dans", ["language:response_language"], [{"language": "fr"}])
    assert result.detail["language"] == {"code": "fr", "basis": "function_words"}


def test_a_blank_reply_has_no_language_record(monkeypatch):
    monkeypatch.setenv(m.ENGINE_ENV, "rust")
    result = score_ifeval("  ", ["language:response_language"], [{"language": "fr"}])
    assert "language" not in result.detail and result.detail["empty"] is True


def test_the_arguments_are_clamped_and_converted_for_rust():
    clamped = m._clamped({"n": 10 ** 30, "m": -(10 ** 30), "b": True, "l": ("a", "b"), "t": "x", "k": 3})
    assert clamped == {"n": m._INT_CLAMP, "m": -m._INT_CLAMP, "b": True, "l": ["a", "b"], "t": "x", "k": 3}
    assert type(clamped["b"]) is bool


def test_the_engine_reads_its_setting_from_the_environment_on_each_call(monkeypatch, compiled_tables_match_this_python):
    monkeypatch.setenv(m.ENGINE_ENV, "python")
    assert m._engine() == "python"
    monkeypatch.setenv(m.ENGINE_ENV, "rust")
    assert m._engine() == "rust"
