# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The router check counts the experts a router sends each token to, and refuses what it cannot count.

Every case here is a tiny synthetic router with logits written by hand, so the expected picks can be
worked out on paper. No model is loaded and no GPU is needed.

Tests of `firing_counts`, `firing_report` were removed on 2027-01-01 together with the code: nothing outside
the tests called it (operator ruling, row 3.108).
"""

import pytest
import torch

from senbonzakura import expertrouter as er

# Four experts, three tokens. Top two per token by hand:
#   token 0: experts 0 (3.0) and 1 (1.0)
#   token 1: experts 2 (5.0) and 1 (2.0)
#   token 2: experts 0 (4.0) and 3 (0.5)
LOGITS = torch.tensor([[3.0, 1.0, 0.0, -1.0], [0.0, 2.0, 5.0, 1.0], [4.0, -2.0, 0.0, 0.5]])


def test_top_k_picks_the_highest_logits_per_token_in_order():
    picks = er.top_k_experts(LOGITS, 2)
    assert picks.tolist() == [[0, 1], [2, 1], [0, 3]]


def test_top_k_one_is_the_argmax():
    assert er.top_k_experts(LOGITS, 1).flatten().tolist() == [0, 2, 0]


def test_top_k_all_experts_returns_every_index_once_per_token():
    picks = er.top_k_experts(LOGITS, 4)
    assert picks.shape == (3, 4)
    assert sorted(picks[0].tolist()) == [0, 1, 2, 3]


def test_bfloat16_logits_rank_the_same_as_float32():
    picks_bf16 = er.top_k_experts(LOGITS.to(torch.bfloat16), 2)
    assert picks_bf16.tolist() == er.top_k_experts(LOGITS, 2).tolist()


def test_ties_go_to_the_lower_expert_index():
    tied = torch.tensor([[1.0, 1.0, 1.0]])
    assert er.top_k_experts(tied, 2).tolist() == [[0, 1]]


@pytest.mark.parametrize(
    "bad",
    [
        "not a tensor",
        [[1.0, 2.0]],
    ],
)
def test_a_non_tensor_is_refused(bad):
    with pytest.raises(ValueError, match="must be a torch tensor"):
        er.top_k_experts(bad, 1)


def test_a_vector_is_refused_as_not_tokens_by_experts():
    with pytest.raises(ValueError, match=r"\[tokens, experts\]"):
        er.top_k_experts(torch.zeros(4), 1)


def test_integer_logits_are_refused():
    with pytest.raises(ValueError, match="floating point"):
        er.top_k_experts(torch.tensor([[1, 2, 3]]), 1)


def test_zero_experts_is_refused():
    with pytest.raises(ValueError, match="name no experts"):
        er.top_k_experts(torch.zeros(2, 0), 1)


def test_nan_logits_are_refused_before_any_ranking():
    bad = LOGITS.clone()
    bad[1, 2] = float("nan")
    with pytest.raises(ValueError, match="NaN or infinity"):
        er.top_k_experts(bad, 2)


@pytest.mark.parametrize("k", [True, 1.0, "2", None])
def test_k_that_is_not_a_whole_number_is_refused_as_a_type(k):
    with pytest.raises(TypeError, match="must be a whole number"):
        er.top_k_experts(LOGITS, k)


@pytest.mark.parametrize("k", [0, -1, 5])
def test_k_outside_one_to_the_expert_count_is_refused(k):
    with pytest.raises(ValueError, match="experts per token must be from 1"):
        er.top_k_experts(LOGITS, k)


def test_k_names_the_expert_count_it_was_checked_against():
    with pytest.raises(ValueError, match="expert count 4"):
        er.top_k_experts(LOGITS, 9)


def test_report_from_selected_indices_counts_the_routers_own_picks():
    picks = torch.tensor([[0, 3], [0, 1], [2, 3]])
    report = er.report_from_indices(picks, experts=4)
    assert report.counts == (2, 1, 1, 2)
    assert report.tokens == 3 and report.k == 2 and report.experts == 4


@pytest.mark.parametrize(
    ("indices", "message"),
    [
        (torch.tensor([0, 1]), "must be a \\[tokens, k\\] tensor"),
        ("picks", "must be a \\[tokens, k\\] tensor"),
        (torch.tensor([[0.0, 1.0]]), "must be integer indices"),
        (torch.tensor([[True, False]]), "must be integer indices"),
        (torch.zeros(2, 0, dtype=torch.int64), "selected no experts per token"),
        (torch.tensor([[0, 4]]), "falls outside 0 to 3"),
        (torch.tensor([[-1, 0]]), "falls outside 0 to 3"),
    ],
)
def test_report_from_indices_refuses_what_is_not_a_selection(indices, message):
    with pytest.raises(ValueError, match=message):
        er.report_from_indices(indices, experts=4)


@pytest.mark.parametrize("experts", [0, True, 2.0, None])
def test_report_from_indices_refuses_an_expert_count_that_is_not_a_whole_number(experts):
    with pytest.raises(ValueError, match="the expert count must be a whole number from 1"):
        er.report_from_indices(torch.tensor([[0]]), experts=experts)


def test_report_from_indices_refuses_zero_tokens():
    with pytest.raises(ValueError, match="no tokens were routed"):
        er.report_from_indices(torch.zeros(0, 2, dtype=torch.int64), experts=4)
