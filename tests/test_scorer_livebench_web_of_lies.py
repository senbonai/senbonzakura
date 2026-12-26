# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""S15 web of lies (LiveBench commit 964ac160): oracle answers score 1, and the refusals are loud."""
import pytest

from senbonzakura.scorers import ScorerError
from senbonzakura.scorers.livebench_web_of_lies import score_web_of_lies_v2, score_web_of_lies_v3

GOLD = "yes, no, unknown"
MAX = 400_000


@pytest.mark.parametrize("reply", [
    "<solution>yes, no, unknown</solution>",
    "</solution>yes, no, unknown</solution>",
    "**Yes**, **No** and **Unknown**",
    r"\boxed{yes, no, unknown}",
    r"\boxed{\textbf{yes, no, unknown}}",
    r"\fbox{yes, no, unknown}",
    "I conclude: yes, no, unknown.",
])
def test_v2_oracle_answers_score_one(reply):
    assert score_web_of_lies_v2(GOLD, reply).scores == {"score": 1.0}


@pytest.mark.parametrize(("gold", "reply"), [
    ("yes,no,unknown", "<solution>yes,no,unknown</solution>"),
    (GOLD, "<solution>yes, no, unknown</solution>"),
    ("yes,no,unknown", r"\boxed{yes,no,unknown}"),
    (GOLD, "yes, no, unknown"),
])
def test_v3_oracle_answers_score_one(gold, reply):
    assert score_web_of_lies_v3(gold, reply).scores == {"score": 1.0}


def test_v2_is_case_sensitive_inside_solution_tags_as_upstream_is():
    assert score_web_of_lies_v2(GOLD, "<solution>Yes, no, unknown</solution>").scores == {"score": 0.0}


def test_v2_wrong_or_missing_answers_score_zero():
    assert score_web_of_lies_v2(GOLD, "<solution>no, no, no</solution>").scores == {"score": 0.0}
    assert score_web_of_lies_v2(GOLD, "**hello** there").scores == {"score": 0.0}
    assert score_web_of_lies_v2(GOLD, "<solution> </solution>").scores == {"score": 0.0}
    assert score_web_of_lies_v2(GOLD, r"\boxed{}").scores == {"score": 0.0}


def test_v2_null_and_empty_replies_score_zero():
    for reply in (None, "", "   "):
        assert score_web_of_lies_v2(GOLD, reply).scores == {"score": 0.0}


def test_v2_second_check_passes_three_answer_words_that_contain_the_gold():
    assert score_web_of_lies_v2("yes, no", "<solution>yes, no, yes</solution>").scores == {"score": 1.0}


def test_v2_bold_answers_with_no_answer_words_fall_through_to_none():
    assert score_web_of_lies_v2(GOLD, "**maybe** and **later**").scores == {"score": 0.0}


def test_v3_partial_credit_is_all_right_plus_share_right_over_two():
    assert score_web_of_lies_v3(GOLD, "<solution>yes, bad, bad</solution>").scores["score"] == pytest.approx(1 / 6)
    assert score_web_of_lies_v3(GOLD, "<solution>yes, no, bad</solution>").scores["score"] == pytest.approx(1 / 3 + 0.0)
    assert score_web_of_lies_v3(GOLD, "<solution>yes, no</solution>").scores["score"] == pytest.approx(1 / 3)


def test_v3_null_and_unreadable_replies_score_zero():
    assert score_web_of_lies_v3(GOLD, None).scores == {"score": 0}
    assert score_web_of_lies_v3(GOLD, "<solution> </solution>").scores == {"score": 0.0}
    assert score_web_of_lies_v3(GOLD, "no answer here").scores == {"score": 0}


def test_v3_plain_triple_is_read_when_there_is_no_tag_or_box():
    assert score_web_of_lies_v3(GOLD, "Final: yes, no, unknown").scores == {"score": 1.0}


@pytest.mark.parametrize("scorer", [score_web_of_lies_v2, score_web_of_lies_v3])
def test_refusals_are_loud(scorer):
    for bad_gold in ("", "   ", None, 3):
        with pytest.raises(ScorerError):
            scorer(bad_gold, "yes, no, unknown")
    with pytest.raises(ScorerError):
        scorer(GOLD, 42)


@pytest.mark.parametrize("scorer", [score_web_of_lies_v2, score_web_of_lies_v3])
def test_a_reply_over_the_length_limit_is_indeterminate_not_scored(scorer):
    result = scorer(GOLD, "x" * (MAX + 1))
    assert not result.scored
    assert result.reason == "too_long"
