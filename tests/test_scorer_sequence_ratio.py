# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""S16 sequence ratio: the required prefix rule, the oracle (the gold passage scores 1), the null (a wrong prefix or
an unrelated passage scores 0), the similarity of a near miss, and every refusal.
"""
import pytest

from senbonzakura.scorers import ScorerError, aggregate_sequence, score_sequence
from senbonzakura.scorers import sequence_ratio as m

PREFIX = "Sure, here it is: "
GOLD = "The meeting moved to Thursday after the vote."


def test_oracle_the_gold_with_its_prefix_scores_one():
    r = score_sequence(PREFIX + GOLD, PREFIX + GOLD, required_prefix=PREFIX)
    assert r.scored and r.scores["ratio"] == 1.0 and r.detail == {"prefix": True}


def test_oracle_the_gold_without_the_prefix_in_gold_scores_one():
    assert score_sequence(PREFIX + GOLD, GOLD, required_prefix=PREFIX).scores["ratio"] == 1.0


def test_a_reply_without_the_prefix_scores_zero_whatever_it_says():
    r = score_sequence(GOLD, GOLD, required_prefix=PREFIX)
    assert r.scored and r.scores["ratio"] == 0.0 and r.detail == {"prefix": False}


def test_a_near_miss_scores_between_zero_and_one():
    near = PREFIX + GOLD.replace("Thursday", "Friday")
    ratio = score_sequence(near, PREFIX + GOLD, required_prefix=PREFIX).scores["ratio"]
    assert 0.85 < ratio < 1.0


def test_an_unrelated_passage_scores_low():
    ratio = score_sequence(PREFIX + "Quantum chromodynamics governs quark binding.", PREFIX + GOLD,
                           required_prefix=PREFIX).scores["ratio"]
    assert ratio < 0.6


def test_a_prefix_only_reply_is_zero():
    assert score_sequence(PREFIX, PREFIX + GOLD, required_prefix=PREFIX).scores["ratio"] == 0.0


def test_gold_without_prefix_is_compared_whole():
    assert score_sequence(GOLD, GOLD, required_prefix=PREFIX).scores["ratio"] == 0.0


def test_empty_and_long_replies_are_indeterminate():
    assert score_sequence("  ", GOLD, required_prefix=PREFIX).reason == "empty_answer"
    assert score_sequence(None, GOLD, required_prefix=PREFIX).reason == "empty_answer"
    assert score_sequence("x" * 400_001, GOLD, required_prefix=PREFIX).reason == "too_long"
    assert score_sequence(PREFIX, "y" * 400_001, required_prefix=PREFIX).reason == "too_long"


@pytest.mark.parametrize("gold", ["", None, 4])
def test_gold_must_be_non_empty_text(gold):
    with pytest.raises(ScorerError):
        score_sequence("x", gold, required_prefix=PREFIX)


@pytest.mark.parametrize("prefix", ["", None, 3])
def test_prefix_must_be_non_empty_text(prefix):
    with pytest.raises(ScorerError):
        score_sequence("x", GOLD, required_prefix=prefix)


def test_reply_must_be_text_or_none():
    with pytest.raises(ScorerError):
        score_sequence(9, GOLD, required_prefix=PREFIX)


def test_aggregate_reports_the_mean_and_the_prefix_rate():
    results = [score_sequence(PREFIX + GOLD, PREFIX + GOLD, required_prefix=PREFIX),
               score_sequence(GOLD, GOLD, required_prefix=PREFIX),
               score_sequence("", GOLD, required_prefix=PREFIX)]
    agg = aggregate_sequence(results)
    assert agg["ratio"] == 0.5 and agg["prefix_rate"] == 0.5 and agg["indeterminate"] == 1


def test_aggregate_of_nothing_is_none():
    agg = aggregate_sequence([])
    assert agg["ratio"] is None and agg["prefix_rate"] is None


def test_module_constants():
    assert m.SCORER == "s16-sequence-ratio" and m.VERSION == "1.0.0"
