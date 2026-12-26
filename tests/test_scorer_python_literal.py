# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""S10 Python literal: the oracle (the gold text scores itself), the null (empty, prose, a call), strict types,
the answer line rules, and the refusal of a gold that is not a literal. Nothing in these tests runs code.
"""
import pytest

from senbonzakura.scorers import ScorerError, aggregate_literal, score_literal
from senbonzakura.scorers import python_literal as m


def test_oracle_every_gold_scores_itself():
    for gold in ("['a', 'b']", "42", "None", "(1, 2)", "{'k': [1, 2.5]}", "'text'", "True"):
        r = score_literal(gold, gold)
        assert r.scored and r.scores["match"] == 1.0, gold


def test_the_assert_and_answer_tag_forms_are_read_the_same_as_a_bare_literal():
    gold = "['a', 'b']"
    for reply in (f"assert f('ab') == {gold}", f"[ANSWER]{gold}[/ANSWER]", f"Answer: {gold}",
                  f"```python\n{gold}\n```", f"`{gold}`"):
        assert score_literal(reply, gold).scores["match"] == 1.0, reply


def test_the_last_line_is_the_answer_so_reasoning_above_it_is_ignored():
    assert score_literal("I think it is 3.\nSo the answer is\n3", "3").scores["match"] == 1.0


def test_strict_types_one_is_not_true_or_one_point_zero_or_a_tuple():
    assert score_literal("1", "True").scores["match"] == 0.0
    assert score_literal("1.0", "1").scores["match"] == 0.0
    assert score_literal("(1, 2)", "[1, 2]").scores["match"] == 0.0
    assert score_literal("{'a': 1}", "{'a': True}").scores["match"] == 0.0
    assert score_literal("[1, [2]]", "[1, [2]]").scores["match"] == 1.0


def test_strict_equal_on_sets_and_mappings_with_different_keys():
    assert m.strict_equal({1, 2}, {2, 1}) is True
    assert m.strict_equal({"a": 1}, {"b": 1}) is False
    assert m.strict_equal([1], [1, 2]) is False
    assert m.strict_equal(1, "1") is False


def test_a_wrong_value_scores_zero():
    r = score_literal("['b', 'a']", "['a', 'b']")
    assert r.scored and r.scores["match"] == 0.0


def test_a_call_or_a_name_is_not_a_literal_and_is_never_run():
    for reply in ("len('abc')", "__import__('os')", "x + 1", "print(1)"):
        r = score_literal(reply, "3")
        assert not r.scored and r.reason == "not_a_literal", reply


def test_empty_and_long_replies_are_indeterminate():
    assert score_literal("   ", "1").reason == "empty_answer"
    assert score_literal(None, "1").reason == "empty_answer"
    assert score_literal("1" + " " * 20_000, "1").reason == "too_long"


def test_an_answer_line_that_is_only_fences_is_not_a_literal():
    assert score_literal("```\n```", "1").reason == "not_a_literal"


def test_a_line_that_is_only_an_answer_tag_is_empty_after_stripping():
    assert score_literal("[ANSWER]", "1").reason == "not_a_literal"


@pytest.mark.parametrize("bad", ["len(x)", "", "not a literal", None, 3])
def test_gold_must_be_a_python_literal_or_the_run_stops(bad):
    with pytest.raises(ScorerError):
        score_literal("1", bad)


def test_reply_must_be_text_or_none():
    with pytest.raises(ScorerError):
        score_literal(3, "3")


def test_null_constant_wrong_answer_scores_zero_and_aggregate_reports_it():
    agg = aggregate_literal([score_literal("0", str(i)) for i in range(1, 11)])
    assert agg["match"] == 0.0 and agg["scored"] == 10


def test_aggregate_of_nothing_is_none():
    assert aggregate_literal([score_literal("", "1")])["match"] is None
