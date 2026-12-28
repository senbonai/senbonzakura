# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The IFEval engine switch takes the compiled checks only when their Unicode version is this interpreter's."""

import unicodedata
import warnings

import pytest

from senbonzakura import _native
from senbonzakura.scorers import ifeval as m
from senbonzakura.scorers import score_ifeval

ITEM = ("ALL CAPS ARE HERE.", ["change_case:english_capital"], [{}])


def _refuse(*_args):
    raise AssertionError("the compiled checks were used")


def test_another_unicode_version_falls_back_to_python_and_says_so(monkeypatch):
    monkeypatch.setenv(m.ENGINE_ENV, "rust")
    monkeypatch.setattr(_native, "bench_checks_unicode_version", lambda: "0.0.0")
    monkeypatch.setattr(_native, "bench_checks_score", _refuse)
    with pytest.warns(RuntimeWarning, match="so the Python checks are used"):
        result = score_ifeval(*ITEM)
    assert result.scores["prompt_strict"] == 1.0


def test_the_same_unicode_version_takes_the_compiled_checks(monkeypatch):
    monkeypatch.setenv(m.ENGINE_ENV, "rust")
    monkeypatch.setattr(_native, "bench_checks_unicode_version", lambda: unicodedata.unidata_version)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert m._engine() == "rust"


def test_the_python_engine_does_not_ask_about_the_tables(monkeypatch):
    monkeypatch.delenv(m.ENGINE_ENV, raising=False)
    monkeypatch.setattr(_native, "bench_checks_unicode_version", _refuse)
    assert m._engine() == "python"
