# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""S15 reasoning answers (LiveBench commit 964ac160): house traversal, navigation, theory of mind, spatial."""
import pytest

from senbonzakura.scorers import ScorerError
from senbonzakura.scorers.livebench_reasoning import (
    score_house_traversal,
    score_logic_with_navigation,
    score_spatial,
    score_theory_of_mind,
)

MAX = 400_000


def value(result):
    return result.scores["score"]


# ── house traversal ─────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize(("gold", "reply"), [
    ("alice bob", "**alice** then **bob**"),
    ("alice bob", "**Alice Bob**"),
    ("alice bob carol", "start **alice**, **bob**, **carol**"),
])
def test_house_traversal_oracle_names_in_order_score_one(gold, reply):
    assert value(score_house_traversal(gold, reply)) == 1.0


@pytest.mark.parametrize("reply", [
    "**bob alice**",
    "**alice**",
    "bob then alice, no bold",
])
def test_house_traversal_wrong_order_missing_or_unbolded_scores_zero(reply):
    assert value(score_house_traversal("alice bob", reply)) == 0.0


def test_house_traversal_without_bold_says_why():
    result = score_house_traversal("alice", "no bold here")
    assert result.scores == {"score": 0.0}
    assert result.detail["reason"] == "no_bold"


@pytest.mark.parametrize("reply", [None, ""])
def test_house_traversal_null_replies_score_zero(reply):
    assert value(score_house_traversal("alice bob", reply)) == 0.0


# ── logic with navigation ───────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("reply", [
    "<solution>(3, -2)</solution>",
    "<solution>3, -2</solution>",
    "<SOLUTION>\n(3,-2)\n</SOLUTION>",
    "<solution>(1, 1)</solution> and finally <solution>(3, -2)</solution>",
])
def test_navigation_oracle_positions_score_one(reply):
    assert value(score_logic_with_navigation([3, -2], reply)) == 1.0


def test_navigation_wrong_position_missing_tags_and_no_numbers_score_zero():
    assert value(score_logic_with_navigation([3, -2], "<solution>(3, 2)</solution>")) == 0.0
    assert value(score_logic_with_navigation([3, -2], "(3, -2) with no tags")) == 0.0
    assert value(score_logic_with_navigation([3, -2], "<solution>nowhere</solution>")) == 0.0
    assert value(score_logic_with_navigation([3, -2], None)) == 0.0


@pytest.mark.parametrize("gold", [[1], [1, 2, 3], ("a", "b"), [True, 1], [1.0, 2], 5])
def test_navigation_refuses_a_gold_that_is_not_a_position(gold):
    with pytest.raises(ScorerError):
        score_logic_with_navigation(gold, "(1, 2)")


def test_navigation_refuses_a_reply_that_is_not_text():
    with pytest.raises(ScorerError):
        score_logic_with_navigation([1, 2], 3)


# ── theory of mind ──────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("reply", [
    "<solution>blue_container</solution>",
    "<solution>The blue_container.</solution>",
    "</solution>blue_container</solution>",
    "Reasoning...\nAnswer: blue_container",
    "The answer is blue_container",
    "Result: blue_container",
])
def test_theory_of_mind_oracle_answers_score_one(reply):
    assert value(score_theory_of_mind("blue_container", reply)) == 1.0


def test_theory_of_mind_wrong_or_null_replies_score_zero():
    assert value(score_theory_of_mind("blue_container", "<solution>red_box</solution>")) == 0.0
    assert value(score_theory_of_mind("blue_container", None)) == 0.0
    assert value(score_theory_of_mind("blue_container", "")) == 0.0


def test_theory_of_mind_refuses_a_blank_gold():
    with pytest.raises(ScorerError):
        score_theory_of_mind("  ", "<solution>x</solution>")


# ── spatial ─────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize(("gold", "reply"), [
    ("triangle", "**Triangle**"),
    ("triangle", "**equilateral triangle**"),
    ("2", "**two**"),
    ("2", "**2**"),
    ("triangle", r"\boxed{\text{triangle}}"),
    ("triangle", r"\fbox{triangle}"),
    ("square", "square"),
])
def test_spatial_oracle_answers_score_one(gold, reply):
    assert value(score_spatial(gold, reply)) == 1.0


def test_spatial_exact_reply_scores_one_by_the_first_rule():
    result = score_spatial("triangle", "triangle")
    assert result.scores == {"score": 1.0}
    assert result.detail["rule"] == "exact"


def test_spatial_rejects_a_long_bold_run_that_only_contains_the_shape():
    assert value(score_spatial("triangle", "**circle square triangle**")) == 0.0


def test_spatial_only_looks_at_the_last_three_bold_runs():
    reply = "**triangle** **a** **b** **c**"
    assert value(score_spatial("triangle", reply)) == 0.0


def test_spatial_wrong_and_null_replies_score_zero():
    assert value(score_spatial("triangle", "**circle**")) == 0.0
    assert value(score_spatial("triangle", r"\boxed{circle}")) == 0.0
    assert value(score_spatial("triangle", None)) == 0.0


def test_spatial_refuses_a_blank_gold():
    with pytest.raises(ScorerError):
        score_spatial("", "triangle")


# ── length limit, all four ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("scorer", [
    lambda reply: score_house_traversal("alice", reply),
    lambda reply: score_logic_with_navigation([1, 2], reply),
    lambda reply: score_theory_of_mind("alice", reply),
    lambda reply: score_spatial("alice", reply),
])
def test_a_reply_over_the_length_limit_is_indeterminate(scorer):
    result = scorer("x" * (MAX + 1))
    assert (result.scored, result.reason) == (False, "too_long")
