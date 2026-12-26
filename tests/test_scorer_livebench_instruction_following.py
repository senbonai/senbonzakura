# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""S15 instruction following (LiveBench commit 964ac160): the IFEval checks scored as upstream's score_results."""
import pytest

from senbonzakura.scorers import LIVEBENCH_SCORERS, ScorerError
from senbonzakura.scorers._livebench import MAX_ANSWER_CHARS
from senbonzakura.scorers.livebench_instruction_following import SCORER, score_instruction_following

NO_COMMA = (["punctuation:no_comma"], [{}])
AT_LEAST_THREE = (["length_constraints:number_words"], [{"num_words": 3, "relation": "at least"}])
LESS_THAN_THREE = (["length_constraints:number_words"], [{"num_words": 3, "relation": "less than"}])


def value(result):
    return result.scores["score"]


def test_a_reply_that_follows_every_instruction_scores_one():
    assert value(score_instruction_following("alpha beta gamma delta", *NO_COMMA)) == 1.0


def test_a_reply_that_follows_no_instruction_scores_zero():
    assert value(score_instruction_following("one, two", *NO_COMMA)) == 0.0


def test_a_partly_followed_list_is_the_mean_of_the_prompt_and_the_instruction_share():
    ids = NO_COMMA[0] + LESS_THAN_THREE[0]
    kwargs = NO_COMMA[1] + LESS_THAN_THREE[1]
    result = score_instruction_following("alpha beta gamma delta", ids, kwargs)
    assert value(result) == 0.25
    assert result.detail["strict"] == [True, False]
    assert (result.detail["prompt_strict"], result.detail["instruction_strict"]) == (0.0, 0.5)


def test_the_result_is_named_as_the_s15_scorer_and_says_it_ports_livebench():
    result = score_instruction_following("alpha beta gamma delta", *AT_LEAST_THREE)
    assert result.scorer == SCORER
    assert result.detail["upstream"].startswith("LiveBench ")
    assert value(result) == 1.0


def test_an_empty_or_missing_reply_follows_nothing():
    for reply in ("", "   ", None):
        assert value(score_instruction_following(reply, *NO_COMMA)) == 0.0


def test_a_tuple_of_ids_is_accepted_like_a_list():
    assert value(score_instruction_following("alpha beta", tuple(NO_COMMA[0]), tuple(NO_COMMA[1]))) == 1.0


def test_an_ifbench_instruction_is_indeterminate_and_names_the_ids_not_ported():
    result = score_instruction_following("alpha", ["punctuation:no_comma", "words:repeats"], [{}, {}])
    assert not result.scored
    assert result.reason == "instruction_not_ported"
    assert result.detail["not_ported"] == ["words:repeats"]


def test_a_reply_over_the_length_limit_is_indeterminate():
    result = score_instruction_following("x" * (MAX_ANSWER_CHARS + 1), *NO_COMMA)
    assert (result.scored, result.reason) == (False, "too_long")


def test_a_reply_cut_off_by_the_token_budget_is_indeterminate():
    result = score_instruction_following("alpha beta", *NO_COMMA, truncated=True)
    assert (result.scored, result.reason) == (False, "cut_off")


@pytest.mark.parametrize(("ids", "kwargs"), [
    ([], []),
    ("punctuation:no_comma", [{}]),
    (None, None),
])
def test_an_item_with_no_usable_id_list_stops_the_run(ids, kwargs):
    with pytest.raises(ScorerError):
        score_instruction_following("alpha", ids, kwargs)


def test_a_missing_argument_for_an_ifeval_check_stops_the_run():
    with pytest.raises(ScorerError):
        score_instruction_following("alpha beta", ["length_constraints:number_words"], [{}])


def test_the_scorer_is_in_the_s15_registry_at_one_zero_zero():
    assert SCORER in LIVEBENCH_SCORERS
