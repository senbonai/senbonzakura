# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""S15 zebra puzzles and sudoku (LiveBench commit 964ac160): oracle answers score 1, refusals are loud."""
import pytest

from senbonzakura.scorers import ScorerError
from senbonzakura.scorers.livebench_grids import score_sudoku, score_zebra

NEW = "2025-01-01"
OLD = "2024-01-01"
MAX = 400_000
GRID = "534678912672195348198342567859761423426853791713924856961537284287419635345286179"


@pytest.mark.parametrize("reply", [
    "<solution>Alice, Bob, Carol</solution>",
    "</solution>Alice, Bob, Carol</solution>",
    r"\boxed{\text{Alice}, \text{Bob}, \text{Carol}}",
    "Final: Alice, Bob, Carol",
])
def test_zebra_new_rule_oracle_answers_score_one(reply):
    assert score_zebra("Alice,Bob,Carol", reply, NEW).scores == {"score": 1.0}


def test_zebra_new_rule_pools_several_blocks_from_the_last_answers():
    assert score_zebra("Alice,Bob", "<solution>x</solution> <solution>Alice,Bob</solution>",
                       NEW).scores == {"score": 1.0}


def test_zebra_new_rule_counts_a_hyphen_as_a_space_and_a_containing_answer():
    assert score_zebra("blue house,red", "<solution>Blue-House, the red one</solution>",
                       NEW).scores == {"score": 1.0}


def test_zebra_new_rule_partial_credit():
    assert score_zebra("Alice,Bob", "<solution>Alice,Carol</solution>", NEW).scores == {"score": 0.25}


def test_zebra_new_rule_reads_the_last_line_only_when_its_commas_fit():
    assert score_zebra("Alice,Bob", "Thinking...\nAlice,Bob", NEW).scores == {"score": 1.0}
    assert score_zebra("Alice,Bob,Carol", "Thinking...\nAlice,Bob", NEW).scores == {"score": 0.0}


def test_zebra_new_rule_a_short_answer_list_earns_nothing_for_the_missing_places():
    assert score_zebra("Alice,Bob", "<solution>Alice</solution>", NEW).scores == {"score": 0.25}


def test_zebra_new_rule_with_no_answer_scores_zero():
    assert score_zebra("Alice,Bob", "no answer", NEW).scores == {"score": 0.0}
    assert score_zebra("Alice", "", NEW).scores == {"score": 0.0}
    assert score_zebra("Alice", None, NEW).scores == {"score": 0.0}


@pytest.mark.parametrize(("reply", "gold"), [
    ("***Blue***", "blue"),
    ("***3***", "three"),
    ("I think it is Blue", "blue"),
    ("***Blue***", "blue movies"),
    ("the answer is Blue", "blue movies"),
])
def test_zebra_old_rule_oracle_answers_score_one(reply, gold):
    assert score_zebra(gold, reply, OLD).scores == {"score": 1.0}


def test_zebra_old_rule_scores_a_wrong_or_empty_answer_zero():
    assert score_zebra("blue", "***red***", OLD).scores == {"score": 0.0}
    assert score_zebra("blue", "", OLD).scores == {"score": 0.0}


def test_the_two_zebra_rules_disagree_and_the_release_date_picks_one():
    reply = "Blue and Red"
    assert score_zebra("blue", reply, "2024-11-24").scores == {"score": 0.0}
    assert score_zebra("blue", reply, "2024-11-25").scores == {"score": 1.0}


@pytest.mark.parametrize("date", [None, "", "2024/01/01", 20240101])
def test_zebra_refuses_a_release_date_that_is_not_a_date(date):
    with pytest.raises(ScorerError):
        score_zebra("Blue", "Blue", date)


@pytest.mark.parametrize("gold", ["", "  ", None, 1])
def test_refusals_for_a_bad_gold_are_loud(gold):
    with pytest.raises(ScorerError):
        score_zebra(gold, "Blue", NEW)
    with pytest.raises(ScorerError):
        score_sudoku(gold, GRID)


def test_zebra_and_sudoku_refuse_a_non_text_reply():
    with pytest.raises(ScorerError):
        score_zebra("Blue", 7, NEW)
    with pytest.raises(ScorerError):
        score_sudoku(GRID, 7)


def test_zebra_over_the_length_limit_is_indeterminate():
    result = score_zebra("Blue", "x" * (MAX + 1), NEW)
    assert (result.scored, result.reason) == (False, "too_long")


def test_sudoku_oracle_grid_scores_one_with_spaces_and_newlines():
    spaced = "\n".join(" ".join(GRID[i:i + 9]) for i in range(0, 81, 9))
    assert score_sudoku(GRID, f"<solution>\n{spaced}\n</solution>").scores == {"score": 1.0}


def test_sudoku_is_marked_by_its_first_block_and_reports_whether_it_found_one():
    wrong_first = f"<solution>{'1' * 81}</solution> <solution>{GRID}</solution>"
    result = score_sudoku(GRID, wrong_first)
    assert result.scores == {"score": 0.0}
    assert result.detail["found_block"] is True


def test_sudoku_without_a_block_scores_zero_and_says_so():
    result = score_sudoku(GRID, GRID)
    assert result.scores == {"score": 0.0}
    assert result.detail["found_block"] is False
    assert score_sudoku(GRID, None).scores == {"score": 0.0}


def test_sudoku_over_the_length_limit_is_indeterminate():
    result = score_sudoku(GRID, "x" * (MAX + 1))
    assert (result.scored, result.reason) == (False, "too_long")
