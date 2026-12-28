# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Every generated-set scorer hands its model path to the generator.

The generator is replaced by one that records its keyword arguments and stops the run there. Each scorer
gets the smallest item list that passes its own checks, so the test reaches the generator and no further.
A scorer that drops `model_path` on the way down would hand vLLM no path, and this file would say which.
"""
from __future__ import annotations

import pytest

from senbonzakura import (
    benchmarks,
    benchmarks_answers,
    benchmarks_following,
    benchmarks_forms,
    benchmarks_marking,
    capability,
)


class Captured(Exception):
    """Raised by the stand-in generator, carrying the keyword arguments the scorer passed it."""

    def __init__(self, kwargs):
        super().__init__("captured")
        self.kwargs = kwargs


def _stop_at_the_generator(monkeypatch):
    def generate(model, tok, prompts, device, **kwargs):
        raise Captured(kwargs)

    monkeypatch.setattr(capability, "generate_with_truncation", generate)


def _run(scorer, record, items, monkeypatch):
    _stop_at_the_generator(monkeypatch)
    with pytest.raises(Captured) as caught:
        scorer(record, items, None, None, "cpu", batch=2, max_new=4, log=lambda _line: None,
               model_path="/models/tiny")
    return caught.value.kwargs


SCORERS = [
    pytest.param(
        benchmarks.score_generated_set, {"kind": "numeric"},
        [{"id": "n", "prompt": "2 + 2?", "answer": "4"}], id="generated"),
    pytest.param(
        benchmarks_answers.score_alias_set, {"kind": "alias"},
        [{"id": "a", "prompt": "Who wrote it?", "answer": "x", "meta": {"aliases": ["x"]}}], id="alias"),
    pytest.param(
        benchmarks_answers.score_maths_set, {"kind": "maths"},
        [{"id": "m", "prompt": "What is 2 + 2?", "answer": "4"}], id="maths"),
    pytest.param(
        benchmarks_forms.score_phrase_set, {"kind": "phrases"},
        [{"id": "p", "prompt": "Is it there?", "meta": {"accept": ["no"]}}], id="phrases"),
    pytest.param(
        benchmarks_forms.score_schema_set, {"kind": "schema"},
        [{"id": "s", "prompt": "Give JSON.", "answer": {"type": "object"}}], id="schema"),
    pytest.param(
        benchmarks_following.score_constraint_set, {"kind": "constraints"},
        [{"id": "c", "prompt": "Write a poem.",
          "meta": {"instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]}}], id="constraints"),
    pytest.param(
        benchmarks_marking.score_mixed_set, {"kind": "mixed"},
        [{"id": "x", "prompt": "Pick one.", "answer": "A", "meta": {"grader": "letter"}}], id="mixed"),
]


@pytest.mark.parametrize(("scorer", "record", "items"), SCORERS)
def test_the_model_path_reaches_the_generator(scorer, record, items, monkeypatch):
    kwargs = _run(scorer, record, items, monkeypatch)
    assert kwargs["model_path"] == "/models/tiny"


@pytest.mark.parametrize(("scorer", "record", "items"), SCORERS)
def test_the_runtime_still_reaches_the_generator_beside_the_path(scorer, record, items, monkeypatch):
    _stop_at_the_generator(monkeypatch)
    with pytest.raises(Captured) as caught:
        scorer(record, items, None, None, "cpu", batch=2, max_new=4, log=lambda _line: None,
               runtime="vllm", model_path="/models/tiny")
    assert caught.value.kwargs["runtime"] == "vllm"
