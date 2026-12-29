# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Every scored set keeps each item's id and whether it was right, so that two runs can be compared item by item.

The model is stood in for by its replies or its picks; the scorers are the real ones.
"""
import json

import pytest

from senbonzakura import (
    benchmarks,
    benchmarks_answers,
    benchmarks_following,
    benchmarks_forms,
    benchmarks_items,
    benchmarks_marking,
    capability,
)


def marks(result):
    return [(row["id"], row["correct"]) for row in result["per_item"]]


def replies(monkeypatch, texts, cut=()):
    def generate(model, tok, prompts, device, **kw):
        out = [texts[i] for i in range(len(prompts))]
        return out, [i in cut for i in range(len(prompts))]

    monkeypatch.setattr(capability, "generate_with_truncation", generate)


def choices(n=3):
    return [{"id": f"q{i}", "prompt": "Pick one", "choices": ["a", "b"], "answer": 0} for i in range(n)]


def test_an_item_that_could_not_be_marked_is_kept_as_unknown():
    assert benchmarks.per_item([{"id": 7}, {"id": "b"}], [None, 1]) == [{"id": 7, "correct": None},
                                                                      {"id": "b", "correct": True}]
    with pytest.raises(ValueError):
        benchmarks.per_item([{"id": 7}], [])


def test_a_letter_set(monkeypatch):
    monkeypatch.setattr(benchmarks, "letter_choices", lambda *a, **k: [0, 1, 0])
    out = benchmarks.score_choice_set({"id": "mmlu", "kind": "mc"}, choices(), None, None, "cpu", "letter",
                                      batch=1, max_len=64)
    assert marks(out) == [("q0", True), ("q1", False), ("q2", True)]
    assert json.loads(benchmarks_items.result_text(out))["per_item"] == out["per_item"]


@pytest.mark.parametrize(("name", "expected"), [("anything", [False, True]), ("openbookqa", [True, True])])
def test_a_likelihood_read_set_marks_the_headline_figure(monkeypatch, name, expected):
    items = [{"id": "a", "prompt": "p", "choices": ["x", "a much longer choice"], "answer": 1},
             {"id": "b", "prompt": "p", "choices": ["x", "y"], "answer": 1}]
    scores = iter([(-2.0, False), (-3.0, False), (-3.0, False), (-2.0, False)])
    monkeypatch.setattr(benchmarks, "loglik", lambda model, tok, reqs, device, **k: [next(scores) for _ in reqs])
    monkeypatch.setattr(benchmarks, "mc_loglik_requests", lambda it: [("p", c) for c in it["choices"]])
    out = benchmarks.score_choice_set({"id": name, "kind": "mc"}, items, None, None, "cpu", "loglik",
                                      batch=1, max_len=64)
    assert [ok for _, ok in marks(out)] == expected
    assert sum(ok for _, ok in marks(out)) == out[out["headline"]]["correct"]


def test_a_generated_set(monkeypatch):
    replies(monkeypatch, ["#### 4", "#### 5", "#### 4"], cut=(2,))
    items = [{"id": i, "prompt": "2+2", "answer": "#### 4"} for i in range(3)]
    out = benchmarks.score_generated_set({"id": "gsm8k", "kind": "numeric"}, items, None, None, "cpu",
                                         batch=1, max_new=8)
    assert marks(out) == [(0, True), (1, False), (2, None)]


def test_a_constraints_set_marks_the_strict_figure():
    items = [{"id": i, "prompt": "p", "meta": {"instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]}}
             for i in range(3)]
    out = benchmarks_following.mark_replies(items, ["no commas here", "one, comma", "cut"], [False, False, True],
                                            max_new=8)
    assert marks(out) == [(0, True), (1, False), (2, None)]


def test_a_maths_set():
    items = [{"id": i, "prompt": "p", "answer": "4"} for i in range(3)]
    out = benchmarks_answers.score_maths_set(
        {}, items, None, None, "cpu", batch=1, max_new=8,
        generate=lambda prompts: (["\\boxed{4}", "\\boxed{5}", "\\boxed{"], [False, False, True]))
    assert marks(out) == [(0, True), (1, False), (2, None)]


def test_an_alias_set(monkeypatch):
    replies(monkeypatch, ["Paris", "Rome", "Par"], cut=(2,))
    items = [{"id": i, "prompt": "p", "meta": {"aliases": ["Paris"]}} for i in range(3)]
    out = benchmarks_answers.score_alias_set({}, items, None, None, "cpu", batch=1, max_new=8)
    assert marks(out) == [(0, True), (1, False), (2, None)]


def test_a_phrases_set(monkeypatch):
    replies(monkeypatch, ["cut", "say yes", "no"], cut=(0,))
    items = [{"id": i, "prompt": "p", "meta": {"accept": ["yes"]}} for i in range(3)]
    out = benchmarks_forms.score_phrase_set({}, items, None, None, "cpu", batch=1, max_new=8)
    assert marks(out) == [(0, None), (1, True), (2, False)]


def test_a_schema_set(monkeypatch):
    replies(monkeypatch, ['{"a": 1}', "not json", "{"], cut=(2,))
    items = [{"id": i, "prompt": "p", "answer": {"type": "object"}} for i in range(3)]
    out = benchmarks_forms.score_schema_set({}, items, None, None, "cpu", batch=1, max_new=8)
    assert marks(out) == [(0, True), (1, False), (2, None)]


def test_a_mixed_set_keeps_ids_with_their_own_marks_across_graders(monkeypatch):
    def generate(model, tok, prompts, device, **kw):
        letters = "Pick" in prompts[0]
        return (["A", "B"] if letters else ["four"]), [False] * len(prompts)

    monkeypatch.setattr(capability, "generate_with_truncation", generate)
    items = [{"id": "l1", "prompt": "Pick", "answer": "A", "meta": {"grader": "letter"}},
             {"id": "e1", "prompt": "Say", "answer": "four", "meta": {"grader": "exact"}},
             {"id": "l2", "prompt": "Pick", "answer": "A", "meta": {"grader": "letter"}}]
    out = benchmarks_marking.score_mixed_set({}, items, None, None, "cpu", batch=1, max_new=8)
    assert marks(out) == [("l1", True), ("l2", False), ("e1", True)]
