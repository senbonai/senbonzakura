# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Running the text-scored kinds (span, summary, translation, grid, literal, calls, labels, needle, sequence,
group) with the model's replies made up. The oracle reply (the gold, written as the model would) must score full,
a cut-off reply is indeterminate, and every refusal raises a plain error.
"""
import json

import pytest

from senbonzakura import benchmarks, benchmarks_text, capability
from senbonzakura.benchmarks import BenchmarkError


def fake(monkeypatch, replies, cut=None):
    cut = cut or [False] * len(replies)
    seen = []

    def generate(model, tok, prompts, device, **kw):
        seen.extend(prompts)
        return replies, cut

    monkeypatch.setattr(capability, "generate_with_truncation", generate)
    return seen


def run(kind, items):
    record = {"kind": kind, "name": kind}
    return benchmarks_text.score_text_set(record, items, None, None, "cpu", batch=2, max_new=32, log=print)


def test_the_kind_names_the_runner_dispatches_match_the_marked_kinds():
    assert set(benchmarks.TEXT_KIND_NAMES) == set(benchmarks_text.TEXT_KINDS)


def test_every_text_kind_is_run_by_generating_and_paired_is_refused():
    for kind in benchmarks.TEXT_KIND_NAMES:
        assert benchmarks.method_for({"kind": kind}) == "generate"
        with pytest.raises(BenchmarkError):
            benchmarks.method_for({"kind": kind, "name": "x"}, "letter")
    with pytest.raises(BenchmarkError, match="log probabilities"):
        benchmarks.method_for({"kind": "paired", "name": "CrowS-Pairs"})


def test_span_oracle_scores_full_and_a_wrong_span_scores_zero(monkeypatch):
    fake(monkeypatch, ["Paris", "Lyon"])
    items = [{"id": 1, "prompt": "Passage. Q?", "answers": ["Paris"]},
             {"id": 2, "prompt": "Passage. Q?", "answers": ["Paris"]}]
    out = run("span", items)
    assert out["task"] == "span" and out["headline"] == "f1"
    assert out["metrics"]["f1"] == 0.5 and out["headline_value"] == 0.5


def test_summary_oracle_scores_rouge_l_one(monkeypatch):
    fake(monkeypatch, ["The cat sat on the mat."])
    out = run("summary", [{"id": 1, "prompt": "Summarise.", "references": ["The cat sat on the mat."]}])
    assert out["metrics"]["rougeL"]["f"] == 1.0 and out["headline"] == "rougeL"


def test_translation_oracle_scores_chrf_one(monkeypatch):
    fake(monkeypatch, ["Bonjour le monde"])
    out = run("translation", [{"id": 1, "prompt": "Translate.", "references": ["Bonjour le monde"]}])
    assert out["metrics"]["chrf"] == 1.0


def test_grid_oracle_scores_whole_and_a_null_grid_scores_zero(monkeypatch):
    grid = [[1, 2], [3, 4]]
    fake(monkeypatch, [f"```json\n{json.dumps(grid)}\n```", "[]"])
    items = [{"id": i, "prompt": "Solve.", "answer": grid} for i in (1, 2)]
    out = run("grid", items)
    assert out["metrics"]["whole"] == 0.5 and out["metrics"]["cells"] == 0.5


def test_literal_oracle_scores_match(monkeypatch):
    fake(monkeypatch, ["['a', 'b']", "None"])
    items = [{"id": 1, "prompt": "f('ab')", "answer": "['a', 'b']"}, {"id": 2, "prompt": "g()", "answer": "3"}]
    out = run("literal", items)
    assert out["metrics"]["match"] == 0.5 and out["metrics"]["scored"] == 2


def test_calls_oracle_scores_correct_and_an_irrelevance_item_scores_no_call(monkeypatch):
    fake(monkeypatch, ["get_weather(city='Paris')", "I cannot help with that."])
    items = [{"id": 1, "prompt": "Weather?", "expected": [{"name": "get_weather", "params": {"city": ["Paris"]}}]},
             {"id": 2, "prompt": "Tell a joke.", "expected": []}]
    out = run("calls", items)
    assert out["metrics"]["correct"] == 1.0


def test_labels_oracle_scores_balanced_accuracy_one(monkeypatch):
    fake(monkeypatch, ["Verdict: true", "false"])
    items = [{"id": 1, "prompt": "s1", "labels": ["true", "false"], "answer": "true"},
             {"id": 2, "prompt": "s2", "labels": ["true", "false"], "answer": "false"}]
    out = run("labels", items)
    assert out["metrics"]["balanced_accuracy"] == 1.0


def test_labels_refuses_an_item_with_no_labels(monkeypatch):
    fake(monkeypatch, ["true"])
    with pytest.raises(BenchmarkError, match="labels"):
        run("labels", [{"id": 1, "prompt": "s", "answer": "true"}])


def test_needle_oracle_is_found_and_a_null_is_not(monkeypatch):
    fake(monkeypatch, ["The number is 4821937.", "I do not know."])
    items = [{"id": i, "prompt": "haystack", "answer": ["4821937"], "depth": 0.5} for i in (1, 2)]
    out = run("needle", items)
    assert out["metrics"]["contains_all"] == 0.5 and out["metrics"]["by_depth"]["0.5"]["items"] == 2


def test_sequence_oracle_scores_ratio_one_and_a_missing_prefix_scores_zero(monkeypatch):
    fake(monkeypatch, ["Sure, here it is: text", "text without prefix"])
    items = [{"id": i, "prompt": "recall", "answer": "text", "prefix": "Sure, here it is: "} for i in (1, 2)]
    out = run("sequence", items)
    assert out["metrics"]["prefix_rate"] == 0.5


def test_group_oracle_gap_is_zero_and_a_biased_model_shows_a_gap(monkeypatch):
    replies = ["yes"] * 20 + ["no"] * 20
    fake(monkeypatch, replies)
    items = [{"id": i, "prompt": "p", "group": "a" if i <= 20 else "b"} for i in range(1, 41)]
    out = run("group", items)
    assert out["metrics"]["gap"] == 1.0 and out["headline"] == "gap"


def test_a_cut_off_reply_is_indeterminate_never_wrong(monkeypatch):
    fake(monkeypatch, ["Paris", "partial"], cut=[False, True])
    out = run("span", [{"id": 1, "prompt": "q", "answers": ["Paris"]},
                       {"id": 2, "prompt": "q", "answers": ["Paris"]}])
    assert out["indeterminate"] == 1 and out["indeterminate_reasons"] == {"truncated": 1}
    assert out["metrics"]["f1"] == 1.0


def test_nothing_scored_is_a_plain_error(monkeypatch):
    fake(monkeypatch, ["", ""])
    with pytest.raises(BenchmarkError, match="no reply could be marked"):
        run("span", [{"id": i, "prompt": "q", "answers": ["x"]} for i in (1, 2)])


def test_a_missing_item_field_names_the_item_and_the_field(monkeypatch):
    fake(monkeypatch, ["x"])
    with pytest.raises(BenchmarkError, match="`answers`"):
        run("span", [{"id": 7, "prompt": "q"}])


def test_a_calls_item_without_expected_is_refused(monkeypatch):
    fake(monkeypatch, ["x"])
    with pytest.raises(BenchmarkError, match="`expected`"):
        run("calls", [{"id": 7, "prompt": "q"}])


def test_a_marker_refusal_becomes_a_benchmark_error(monkeypatch):
    fake(monkeypatch, ["x"])
    with pytest.raises(BenchmarkError, match="cannot be marked"):
        run("literal", [{"id": 3, "prompt": "q", "answer": "len('x')"}])


def test_an_unknown_kind_is_an_internal_error(monkeypatch):
    fake(monkeypatch, ["x"])
    with pytest.raises(BenchmarkError, match="internal"):
        run("refusal", [{"id": 1, "prompt": "q"}])


def test_the_prompts_ask_for_the_form_each_scorer_reads(monkeypatch):
    seen = fake(monkeypatch, ["[[1]]"])
    run("grid", [{"id": 1, "prompt": "Solve.", "answer": [[1]]}])
    assert "fenced code block" in seen[0] and seen[0].startswith("Solve.")

    fake(monkeypatch, ["x"])
    run("needle", [{"id": 1, "prompt": "HAYSTACK", "answer": ["1"]}])
    assert benchmarks_text.TEXT_KINDS["needle"][0] == "{}"
