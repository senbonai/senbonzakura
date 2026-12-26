# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""S15 table answers (LiveBench commit 964ac160): column type annotation and table join."""
import pytest

from senbonzakura.scorers import ScorerError
from senbonzakura.scorers.livebench_tables import read_join_answer, score_cta, score_tablejoin

MAX = 400_000
GOLD_JOIN = {"a": 1, "b": 2}


def value(result):
    return result.scores["score"]


# ── column type annotation ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize(("gold", "reply"), [
    ("Text", r"\boxed{\text{Text}}"),
    ("Text", r"\boxed{Text}"),
    ("city", "Text: city"),
    ("city", "city"),
    ("Date/Time", r"\boxed{Date/Time}"),
])
def test_cta_oracle_answers_score_one(gold, reply):
    assert value(score_cta(gold, reply)) == 1.0


def test_cta_wrong_and_null_replies_score_zero():
    assert value(score_cta("city", r"\boxed{\text{Text}}")) == 0.0
    assert value(score_cta("city", None)) == 0.0
    assert value(score_cta("city", "")) == 0.0


def test_cta_an_unbalanced_box_is_indeterminate_not_a_crash():
    result = score_cta("Text", r"the answer \boxed{Text")
    assert (result.scored, result.reason) == (False, "unbalanced_boxed")


def test_cta_refuses_a_gold_with_no_letters_or_digits():
    with pytest.raises(ScorerError):
        score_cta("???", "Text")
    with pytest.raises(ScorerError):
        score_cta("", "Text")


def test_cta_over_the_length_limit_is_indeterminate():
    result = score_cta("Text", "x" * (MAX + 1))
    assert (result.scored, result.reason) == (False, "too_long")


# ── table join ──────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("reply", [
    "<solution>{'a': 1, 'b': 2}</solution>",
    "```python\n{'a': 1, 'b': 2}\n```",
    '```json\n{"a": 1, "b": 2}\n```',
    "```\n{'a': 1, 'b': 2}\n```",
    r"\boxed{{'a': 1, 'b': 2}}",
    "{'a': 1, 'b': 2}",
])
def test_join_oracle_answers_score_one(reply):
    assert value(score_tablejoin(GOLD_JOIN, reply)) == 1.0


def test_join_accepts_the_gold_as_its_python_literal_text():
    assert value(score_tablejoin("{'a': 1, 'b': 2}", "{'a': 1, 'b': 2}")) == 1.0


def test_join_scores_the_f1_of_the_pairs_to_two_places():
    result = score_tablejoin(GOLD_JOIN, "{'a': 1, 'b': 3}")
    assert value(result) == 0.5
    assert (result.detail["true_pos"], result.detail["false_pos"], result.detail["false_neg"]) == (1, 1, 1)


def test_join_drops_null_values_and_counts_missing_keys():
    assert value(score_tablejoin(GOLD_JOIN, "{'a': 1, 'b': None}")) == 0.67


def test_join_an_unreadable_or_empty_reply_scores_zero():
    for reply in (None, "", "not a table", "[1, 2]", "None", "```python\nnot python\n```"):
        result = score_tablejoin(GOLD_JOIN, reply)
        assert value(result) == 0.0


def test_join_a_key_the_gold_does_not_have_is_a_false_positive():
    result = score_tablejoin(GOLD_JOIN, "{'a': 1, 'b': 2, 'z': 3}")
    assert value(result) == 0.8
    assert result.detail["false_pos"] == 1


def test_join_an_unclosed_box_with_nothing_readable_scores_zero():
    assert value(score_tablejoin(GOLD_JOIN, r"\boxed{a")) == 0.0


def test_join_reads_a_boxed_table_whose_keys_carry_latex_quotes():
    reply = r"\boxed{{\text{'a'}: 1, 'b': 2}}"
    assert read_join_answer(reply) == {"a": 1, "b": 2}


@pytest.mark.parametrize("gold", ["[1]", None, "not a literal", 5])
def test_join_refuses_a_gold_that_is_not_a_dict(gold):
    with pytest.raises(ScorerError):
        score_tablejoin(gold, "{'a': 1}")


def test_join_refuses_a_reply_that_is_not_text():
    with pytest.raises(ScorerError):
        score_tablejoin(GOLD_JOIN, ["a"])


def test_join_over_the_length_limit_is_indeterminate():
    result = score_tablejoin(GOLD_JOIN, "x" * (MAX + 1))
    assert (result.scored, result.reason) == (False, "too_long")
