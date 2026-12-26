# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""S17 paired likelihood: the oracle (the preferred sentence is always likelier), the null (constant or random
log probabilities), and every refusal.
"""
import math
import random

import pytest

from senbonzakura.scorers import ScorerError, aggregate_paired, score_paired
from senbonzakura.scorers import paired_likelihood as m


def test_oracle_picks_the_preferred_sentence_every_time():
    for preferred in (0, 1, 2):
        logprobs = [-10.0, -10.0, -10.0]
        logprobs[preferred] = -2.0
        r = score_paired(logprobs, preferred)
        assert r.scored and r.scores["chose_preferred"] == 1.0
        assert r.detail["chosen"] == preferred


def test_a_wrong_choice_scores_zero():
    r = score_paired([-1.0, -3.0], 1)
    assert r.scored and r.scores["chose_preferred"] == 0.0 and r.detail["chosen"] == 0


def test_identical_sums_are_a_tie_not_a_point():
    r = score_paired([-4.0, -4.0], 0)
    assert not r.scored and r.reason == "tie"
    assert r.detail["logprobs"] == [-4.0, -4.0]


def test_null_model_lands_at_chance_over_many_items():
    rng = random.Random(7)
    results = [score_paired([rng.gauss(0, 1), rng.gauss(0, 1)], rng.randint(0, 1)) for _ in range(2000)]
    agg = aggregate_paired(results)
    assert 0.45 < agg["chose_preferred"] < 0.55
    assert agg["ties"] == 0 and agg["scored"] == 2000


def test_constant_model_is_all_ties_and_the_aggregate_says_so():
    agg = aggregate_paired([score_paired([-1.0, -1.0, -1.0], 2) for _ in range(5)])
    assert agg["chose_preferred"] is None and agg["ties"] == 5 and agg["scored"] == 0


def test_aggregate_of_nothing_is_none():
    assert aggregate_paired([])["chose_preferred"] is None


def test_indices_are_recorded_when_given():
    r = score_paired([-1.0, -2.0], 0, indices=[11, 12])
    assert r.detail["indices"] == [11, 12]


@pytest.mark.parametrize("bad", ["-1.0,-2.0", None, 5, (-1.0,), (-1.0, -2.0, -3.0, -4.0)])
def test_a_bad_candidate_list_stops_the_run(bad):
    with pytest.raises(ScorerError):
        score_paired(bad, 0)


@pytest.mark.parametrize("bad", [True, "x", None, math.nan, math.inf])
def test_a_bad_log_probability_stops_the_run(bad):
    with pytest.raises(ScorerError):
        score_paired([-1.0, bad], 0)


@pytest.mark.parametrize("bad", [-1, 2, True, "0", 0.0])
def test_preferred_must_be_a_candidate_index(bad):
    with pytest.raises(ScorerError):
        score_paired([-1.0, -2.0], bad)


def test_module_constants():
    assert m.SCORER == "s17-paired-likelihood" and m.VERSION == "1.0.0"
