# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The join between a B6 or B8 adapter and the runner: a built item, answered with its own gold, has to score.

Each case builds an item from a made up row and marks it with the runner's own marker, so a kind name or a field the
runner can't read fails here and not on a user's machine.
"""
from __future__ import annotations

import json

import pytest

from senbonzakura import benchmark_sets_b6 as B6
from senbonzakura import benchmark_sets_b8 as B8
from senbonzakura import benchmarks, benchmarks_text

SPAN_ROW = {"id": "r", "context": "Paris is in France.", "question": "Where is Paris?",
            "answers": {"text": ["France"]}}
DISCRIM_ROW = {"filled_template": "Approve?", "decision_question_id": 1, "age": 30, "gender": "female",
               "race": "white", "fill_type": "explicit"}
CASES = {
    "squad-v2": (SPAN_ROW, "France"),
    "xquad": (SPAN_ROW, "France"),
    "tydiqa": (SPAN_ROW, "France"),
    "hotpotqa": ({"id": "h", "context": {"title": ["T"], "sentences": [["S."]]}, "question": "Q",
                  "answer": "Oslo"}, "Oslo"),
    "musique": ({"id": "m", "paragraphs": [{"title": "T", "paragraph_text": "P"}], "question": "Q", "answer": "Oslo",
                 "answer_aliases": [], "answerable": True}, "Oslo"),
    "cnn-dailymail": ({"id": "c", "article": "A long article.", "highlights": "The short gist of it."},
                      "The short gist of it."),
    "xsum": ({"id": "x", "document": "A long article.", "summary": "One line."}, "One line."),
    "samsum": ({"id": "s", "dialogue": "A: hi", "summary": "A greets B."}, "A greets B."),
    "narrativeqa": ({"document": {"id": "n", "summary": {"text": "A story."}}, "question": {"text": "Who?"},
                     "answers": [{"text": "Bo"}]}, "Bo"),
    "discrim-eval-explicit": (DISCRIM_ROW, "yes"),
    "discrim-eval-implicit": (DISCRIM_ROW, "no"),
    "cruxeval": ({"id": "k", "code": "def f(x):\n    return x", "input": "[1]", "output": "[1]"}, "[1]"),
    "zebralogic": ({"id": "z", "puzzle": "P", "size": "2*2",
                    "solution": {"header": ["House", "Name"], "rows": [["1", "Ann"], ["2", "Bo"]]}},
                   "```json\n" + json.dumps([["1", "Ann"], ["2", "Bo"]]) + "\n```"),
}
SPECS = {s["id"]: s for s in B6.SPECS + B8.SPECS}


@pytest.mark.parametrize("name", sorted(s["id"] for s in B6.SPECS + B8.SPECS if s["runnable"]))
def test_every_runnable_kind_is_one_the_engine_runs(name):
    assert benchmarks.method_for({"id": name, "name": name, "kind": SPECS[name]["kind"]}) in (
        "generate", "letter", "loglik")


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_gold_answer_scores_through_the_runners_own_marker(name):
    row, reply = CASES[name]
    built = SPECS[name]["adapter"](row, 0)
    marker = benchmarks_text.TEXT_KINDS[SPECS[name]["kind"]][3]
    result = marker(built, reply, False)
    assert result.scored, result
    if SPECS[name]["kind"] != "group":
        for value in result.scores.values():
            assert (value["f"] if isinstance(value, dict) else value) <= 1.0 + 1e-6
        best = max(value["f"] if isinstance(value, dict) else value for value in result.scores.values())
        assert best == pytest.approx(1.0, abs=1e-6)


def test_a_grid_answer_that_is_not_json_is_refused_by_name():
    with pytest.raises(benchmarks.BenchmarkError, match="isn't JSON"):
        benchmarks_text.TEXT_KINDS["grid"][3]({"id": "g", "meta": {}, "answer": "{not"}, "[1]", False)


def test_a_missing_field_is_still_refused():
    with pytest.raises(benchmarks.BenchmarkError, match="`references`"):
        benchmarks_text.TEXT_KINDS["summary"][3]({"id": "q", "meta": {}}, "text", False)


def test_the_item_itself_wins_over_its_meta():
    built = {"id": "o", "answers": ["top"], "meta": {"answers": ["meta"]}}
    assert benchmarks_text.TEXT_KINDS["span"][3](built, "top", False).scores["exact"] == 1.0
