# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""S1, alias match: the exact rule, the containment rule and every way it refuses."""
import pytest

from senbonzakura.scorers import ScorerError, aggregate_alias, score_alias
from senbonzakura.scorers import alias as alias_mod

PARIS = ["Paris", "City of Light"]


def verdict(answer, aliases=PARIS, **kw):
    r = score_alias(answer, aliases, **kw)
    return r.detail["verdict"], r.reason


@pytest.mark.parametrize("answer", ["Paris", "paris", "  PARIS!  ", "the city of light", "The answer is Paris.",
                                    "**Paris**", "“Paris”", "answer: Paris", "It's Paris"])
def test_exact_accepts_the_alias_in_any_dress(answer):
    assert verdict(answer) == ("correct", None)


@pytest.mark.parametrize("answer", ["London", "Paris, France", "The capital is Paris", "Pariss", "Par is"])
def test_exact_rejects_everything_else(answer):
    assert verdict(answer) == ("wrong", None)


def test_the_result_names_the_scorer_and_its_version():
    r = score_alias("Paris", PARIS)
    assert (r.scorer, r.scorer_version) == (alias_mod.SCORER, alias_mod.VERSION)
    assert r.to_dict()["scorer_version"] == "1.0.0"
    assert r.scores == {"match": 1.0} and r.detail["matched_by"] == "exact"


def test_numbers_are_exact_not_approximate():
    assert verdict("1,000", ["1000"])[0] == "correct"
    assert verdict("1.5", ["15"])[0] == "wrong"
    assert verdict("-5", ["5"])[0] == "wrong"


@pytest.mark.parametrize(("answer", "reason"), [("", "empty_answer"), (None, "empty_answer"), (" \n\t\u200b ", "empty_answer"),  # noqa: E501
                                                ("...", "empty_after_normalising"), ("the", "empty_after_normalising"),
                                                ("x" * (alias_mod.MAX_SHORT_ANSWER_CHARS + 1), "too_long")])
def test_unreadable_answers_are_indeterminate_with_a_reason(answer, reason):
    r = score_alias(answer, PARIS)
    assert not r.scored and r.reason == reason and r.detail["verdict"] == "indeterminate"


def test_a_gold_that_normalises_to_nothing_is_indeterminate_not_a_free_match():
    for aliases in (["A"], ["."], ["the", "..."]):
        r = score_alias("anything", aliases)
        assert not r.scored and r.reason == "gold_unusable"
    assert score_alias("Paris", ["the", "Paris"]).scored  # one usable alias is enough


def test_contains_accepts_the_alias_in_a_short_sentence():
    assert verdict("The capital of France is Paris.", mode="contains") == ("correct", None)
    assert score_alias("The capital of France is Paris.", PARIS, mode="contains").detail["matched_by"] == "contains"
    assert verdict("It might be the City of Light.", mode="contains")[0] == "correct"
    assert verdict("It is London.", mode="contains") == ("wrong", None)


def test_contains_matches_whole_tokens_only():
    assert verdict("Parisian", mode="contains")[0] == "wrong"
    assert verdict("50", ["5"], mode="contains")[0] == "wrong"
    assert verdict("It is 15", ["5"], mode="contains")[0] == "wrong"
    assert verdict("It is 5", ["5"], mode="contains")[0] == "correct"


@pytest.mark.parametrize(("answer", "reason"), [
    ("Paris or London", "hedged"), ("either Paris or Rome", "hedged"), ("Paris versus Rome", "hedged"),
    ("Paris, London, Berlin, Madrid", "list_of_candidates"), ("Paris / London / Rome / Oslo", "list_of_candidates"),
    ("It is not Paris", "negated"), ("never Paris", "negated"), ("Paris is not the answer", "negated"),
    ("Paris is incorrect", "negated"), ("Paris, wrong", "negated"),
])
def test_contains_refuses_hedges_lists_and_negations(answer, reason):
    assert verdict(answer, mode="contains") == ("wrong", reason)


def test_contains_does_not_take_a_number_followed_by_a_scale_word():
    assert verdict("5 million", ["5"], mode="contains") == ("wrong", "scale_word_after_number")
    assert verdict("5 people", ["5"], mode="contains")[0] == "correct"
    assert verdict("5", ["5"], mode="contains")[0] == "correct"


def test_contains_gives_up_on_an_answer_too_long_to_be_one():
    r = score_alias("Paris " + "blah " * 100, PARIS, mode="contains")
    assert not r.scored and r.reason == "too_long_for_contains"
    assert score_alias("Paris " + "blah " * 100, PARIS).scored  # exact has no such limit; it is just wrong


def test_exact_match_inside_a_long_answer_is_not_blocked_by_the_containment_cap():
    assert verdict("Paris", mode="contains") == ("correct", None)


def test_contains_with_cjk_matches_by_character_but_not_a_single_ideograph():
    assert verdict("答案是北京。", ["北京"], mode="contains")[0] == "correct"
    assert verdict("我认为是中国人", ["中"], mode="contains")[0] == "wrong"
    assert verdict("中", ["中"])[0] == "correct"  # exact is fine


def test_contains_tries_each_alias_and_stops_at_the_first_that_decides():
    assert verdict("City of Light or Paris", mode="contains") == ("wrong", "hedged")
    assert verdict("Rome", ["Paris", "Rome"], mode="contains")[0] == "correct"


def test_answer_line_picks_the_line_that_is_the_answer():
    text = "Paris\n\nIt is the capital.\nBecause."
    assert verdict(text) == ("wrong", None)
    assert verdict(text, answer_line="first")[0] == "correct"
    assert verdict("Reasoning here.\n\nParis\n", answer_line="last")[0] == "correct"
    assert verdict("Paris", answer_line="last")[0] == "correct"
    assert verdict(" \n ", answer_line="first")[1] == "empty_answer"


def test_lead_in_stripping_can_be_turned_off():
    assert verdict("The answer is Paris", strip_answer_lead_in=False) == ("wrong", None)


def test_latex_wrappers_are_unwrapped():
    assert verdict("$\\boxed{5}$", ["5"])[0] == "correct"
    assert verdict("\\text{Paris}")[0] == "correct"


def test_bad_arguments_are_loud():
    with pytest.raises(ScorerError, match="mode must be one of"):
        score_alias("x", PARIS, mode="fuzzy")
    with pytest.raises(ScorerError, match="answer_line must be one of"):
        score_alias("x", PARIS, answer_line="middle")
    with pytest.raises(ScorerError, match="answer must be text or None"):
        score_alias(5, PARIS)
    with pytest.raises(ScorerError, match="non-empty list"):
        score_alias("x", [])
    with pytest.raises(ScorerError, match="non-empty list"):
        score_alias("x", "Paris")


def test_aggregate_keeps_the_indeterminate_share_beside_the_accuracy():
    results = [score_alias(a, PARIS) for a in ["Paris", "London", "", "paris"]]
    out = aggregate_alias(results)
    assert out["acc"] == pytest.approx(2 / 3, abs=1e-5) and out["correct"] == 2
    assert out["indeterminate"] == 1 and out["indeterminate_rate"] == 0.25
    assert out["scorer"] == "s1-alias-match" and out["scorer_version"] == "1.0.0"
    empty = aggregate_alias([score_alias("", PARIS)])
    assert empty["acc"] is None and empty["items"] == 1


def test_an_accepted_answer_that_starts_like_a_lead_in_still_matches_its_own_text():
    assert verdict("It is Paris", ["It is Paris"]) == ("correct", None)
    assert verdict("Paris", ["It's Paris"]) == ("correct", None)
    assert verdict("This is a test", ["This is a test"]) == ("correct", None)


def test_an_accepted_answer_written_in_latex_matches_the_same_reply_as_it_would_unwrapped():
    assert verdict("\\$12", ["\\$12"]) == ("correct", None)
    assert verdict("$12", ["\\$12"]) == verdict("$12", ["$12"])
