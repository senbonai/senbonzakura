# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""What the S15 scorers share: the boxed reader, the gold and reply checks, the aggregate, the version record."""
import pytest

from senbonzakura import scorers
from senbonzakura.scorers import LIVEBENCH_SCORERS, ScorerError, ScoreResult, aggregate_livebench
from senbonzakura.scorers._livebench import (
    answer_text,
    boxed_content,
    last_boxed_only_string,
    require_gold,
    scored_value,
)


def test_the_last_box_is_the_balanced_span_from_the_last_boxed_command():
    assert last_boxed_only_string(r"x \boxed{a} and \boxed{b{c}}") == r"\boxed{b{c}}"


def test_a_fbox_is_read_when_there_is_no_boxed_command():
    assert last_boxed_only_string(r"x \fbox{a}") == r"\boxed{a}"


def test_a_box_that_never_closes_has_no_span():
    assert last_boxed_only_string(r"x \boxed{a") is None


def test_a_boxed_command_with_a_space_is_read_to_the_first_dollar_after_the_last_one():
    assert last_boxed_only_string(r"a \boxed 5$ and \boxed 7 done$") == r"\boxed 7 done"
    assert last_boxed_only_string(r"\boxed 5}") == r"\boxed 5}"


def test_dollar_signs_are_removed_from_a_brace_span():
    assert last_boxed_only_string(r"so \boxed{$x$}") == r"\boxed{x}"


def test_a_fbox_span_is_rewritten_to_boxed_as_upstream_does():
    assert last_boxed_only_string(r"x \fbox{a}") == r"\boxed{a}"
    assert boxed_content(r"x \fbox{a}") == "a"


def test_a_boxed_word_with_no_brace_or_space_after_it_has_no_content():
    assert boxed_content(r"\boxedx{a}") is None


def test_boxed_content_reads_the_space_form_as_the_rest_of_the_span():
    assert boxed_content(r"answer \boxed 5$") == "5"
    assert boxed_content(r"\boxed x{a}") == "x{a}"


def test_no_box_at_all_has_no_span_and_no_content():
    assert last_boxed_only_string("plain text") is None
    assert boxed_content("plain text") is None


def test_boxed_content_is_what_is_inside_the_last_complete_box():
    assert boxed_content(r"\boxed{\text{Text}}") == r"\text{Text}"


def test_a_last_box_that_never_closes_gives_no_content_even_after_a_closed_one():
    assert boxed_content(r"\boxed{a}\boxed{") is None


def test_require_gold_refuses_anything_but_non_blank_text():
    assert require_gold("gold", "g") == "gold"
    for bad in ("", "  \n", None, 4, ["gold"]):
        with pytest.raises(ScorerError):
            require_gold(bad, "g")


def test_answer_text_reads_none_as_an_empty_reply_and_refuses_other_types():
    assert answer_text(None) == ""
    assert answer_text("reply") == "reply"
    with pytest.raises(ScorerError):
        answer_text(3)


def test_a_scored_value_holds_its_number_under_score_and_its_detail():
    result = scored_value("s15-test", "1.0.0", 1, why="because")
    assert result.scored
    assert result.scores == {"score": 1.0}
    assert result.detail == {"why": "because"}


def test_the_aggregate_counts_scored_and_unscored_and_averages_the_scored():
    results = [
        scored_value("s15-test", "1.0.0", 1.0),
        scored_value("s15-test", "1.0.0", 0.5),
        ScoreResult("s15-test", "1.0.0", "indeterminate", {}, "too_long"),
    ]
    out = aggregate_livebench(results, "s15-test", "1.0.0")
    assert out["items"] == 3
    assert out["scored"] == 2
    assert out["indeterminate"] == 1
    assert out["indeterminate_reasons"] == {"too_long": 1}
    assert out["mean_score"] == 0.75
    assert (out["scorer"], out["scorer_version"]) == ("s15-test", "1.0.0")


def test_the_aggregate_of_nothing_scored_has_no_mean():
    assert aggregate_livebench([], "s15-test", "1.0.0")["mean_score"] is None


def test_every_s15_scorer_is_in_the_version_record_at_one_zero_zero():
    assert len(LIVEBENCH_SCORERS) == 13
    for name in LIVEBENCH_SCORERS:
        assert scorers.VERSIONS[name] == "1.0.0"
        assert name.startswith("s15-livebench-")
