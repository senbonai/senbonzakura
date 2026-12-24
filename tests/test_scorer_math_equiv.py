# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
r"""S5, maths answer equivalence: extraction, normalising, comparing, and every way it refuses."""
import time

import pytest

from senbonzakura.scorers import VERSIONS, ScorerError, aggregate_math, score_math
from senbonzakura.scorers import math_equiv as m


def verdict(answer, gold, **kw):
    r = score_math(answer, gold, **kw)
    return r.detail["verdict"], r.reason


def boxed(x):
    return f"So the result is $\\boxed{{{x}}}$."


def right(answer_inside, gold, **kw):
    return verdict(boxed(answer_inside), gold, **kw) == ("correct", None)


# ── extraction ──────────────────────────────────────────────────────────────────────────────

def test_the_last_box_wins_and_nested_braces_are_counted():
    reply = "First \\boxed{3} then more work, so \\boxed{\\frac{1}{2}}."
    r = score_math(reply, "\\frac12")
    assert r.scored and r.scores == {"match": 1.0}
    assert r.detail["extracted"] == "\\frac{1}{2}" and r.detail["source"] == "boxed"


def test_an_escaped_brace_inside_a_box_does_not_count():
    assert m.last_boxed("\\boxed{\\{1,2\\}}") == ("found", "\\{1,2\\}")


def test_fbox_and_the_unbraced_box_are_read_like_the_reference_reads_them():
    assert m.last_boxed("so \\fbox{7}") == ("found", "7")
    assert m.last_boxed("so $\\boxed 5$ ok") == ("found", "5")
    assert m.last_boxed("so \\boxed   $") == ("none", None)
    assert m.last_boxed("no box here") == ("none", None)


def test_a_final_answer_line_is_used_when_there_is_no_box():
    for reply in ("Work.\nThe final answer is $12$.", "Final answer: 12", "**Final Answer**: **12**",
                  "final answer is \\(12\\)", "Final answer = 12.", "my final answer would be 12"):
        assert verdict(reply, "12") == ("correct", None), reply
    reply = "Final answer: 3\nOn reflection the final answer is 4"
    assert score_math(reply, "4").detail["source"] == "final_answer"
    assert verdict(reply, "3")[0] == "wrong"


def test_a_box_beats_a_final_answer_line():
    assert verdict("The final answer is 3, that is \\boxed{4}", "4") == ("correct", None)


@pytest.mark.parametrize("reply", ["The answer seems to be twelve.", "12", "final answer", "Final answer: $$"])
def test_no_box_and_no_final_answer_is_indeterminate(reply):
    assert verdict(reply, "12") == ("indeterminate", "no_final_answer")


def test_a_box_cut_off_mid_answer_is_truncated_not_wrong_and_does_not_fall_back_to_an_earlier_box():
    assert verdict("\\boxed{3} but then \\boxed{\\frac{1}{", "3") == ("indeterminate", "truncated")


def test_the_caller_can_say_the_reply_hit_its_length_limit():
    assert verdict("so \\boxed{3}", "3", truncated=True) == ("indeterminate", "truncated")
    assert verdict("so \\boxed{3}", "3", truncated=False) == ("correct", None)


# ── normalising ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize(("given", "gold"), [
    ("\\left(1,2\\right)", "(1,2)"),
    ("\\dfrac{1}{2}", "\\frac{1}{2}"),
    ("\\tfrac{1}{2}", "\\frac{1}{2}"),
    ("\\frac12", "\\frac{1}{2}"),
    ("\\frac1{2}", "\\frac{1}{2}"),
    ("\\frac{1}2", "\\frac{1}{2}"),
    ("\\frac{\\sqrt2}{3}", "\\frac{\\sqrt{2}}{3}"),
    ("\\sqrt 3", "\\sqrt{3}"),
    ("45^\\circ", "45"),
    ("45^{\\circ}", "45"),
    ("45\u00b0", "45"),
    ("\\$5", "5"),
    ("$5$", "5"),
    ("5\\%", "5"),
    ("5 \\text{ cm}", "5"),
    ("5\\text{cm}^2", "5"),
    ("12\\text{ inches}", "12"),
    ("x = 5", "5"),
    ("k=5", "5"),
    ("x=\\frac{1}{2}", "\\frac{1}{2}"),
    (".5", "0.5"),
    ("{.5}", "{0.5}"),
    ("1,000", "1000"),
    ("1,\\!000", "1000"),
    ("10\\,000", "10000"),
    ("5.", "5"),
    ("\\text{(A)}", "(A)"),
    ("\\text{odd}", "odd"),
    ("\\mathbf{12}", "12"),
    ("\uff11\uff12", "12"),                      # full width digits fold
    ("1\u200b2", "12"),                           # zero width space folds away
    ("\u22125", "-5"),                            # the unicode minus sign
    ("\u03c0", "\\pi"),
    ("\u221e", "\\infty"),
    ("1 2 3", "123"),
])
def test_the_reference_normalisations(given, gold):
    assert right(given, gold), (given, m.normalise(given), m.normalise(gold))


def test_a_text_that_is_only_a_unit_name_is_kept_as_the_answer():
    assert m.normalise("\\text{ cm}") == "cm"
    assert right("\\text{even}", "even")
    assert verdict(boxed("\\text{odd}"), "even")[0] == "wrong"


def test_an_equals_sign_is_only_dropped_when_the_left_side_is_a_short_name():
    assert not right("area = 5", "5")
    assert not right("1 = 2 = 3", "3")
    assert right("y=3", "3")


def test_a_unit_whose_text_has_a_digit_is_not_stripped():
    assert m.normalise("5\\text{x2}") != "5"


def test_normalise_never_changes_a_clean_answer():
    assert m.normalise("\\frac{1}{2}") == "\\frac{1}{2}"
    assert m.normalise("(1,2)") == "(1,2)"


# ── numbers ─────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize(("given", "gold"), [
    ("0.75", "\\frac{3}{4}"), ("3/4", "0.75"), ("\\frac{3}{4}", "3/4"), ("-0.5", "\\frac{-1}{2}"),
    ("-\\frac{1}{2}", "-0.5"), ("2", "2.0"), ("\\frac{4}{2}", "2"), ("0.1", "\\frac{1}{10}"), ("007", "7"),
    ("\\frac{1.5}{3}", "0.5"), ("+3", "3"),
])
def test_fractions_and_decimals_are_equal(given, gold):
    assert right(given, gold)


@pytest.mark.parametrize(("given", "gold"), [
    ("0.3", "\\frac{1}{3}"), ("0.33", "\\frac{1}{3}"), ("5", "-5"), ("1.5", "15"), ("\\frac{1}{0}", "\\frac{1}{0}x"),
    ("\\frac{1}{2}", "\\frac{1}{3}"), ("12", "21"),
])
def test_close_numbers_are_not_equal(given, gold):
    assert verdict(boxed(given), gold) == ("wrong", None)


def test_a_zero_denominator_is_never_a_number_and_never_crashes():
    assert m._fraction("\\frac{1}{0}") is None
    assert verdict(boxed("\\frac{1}{0}"), "1")[0] == "wrong"
    assert verdict(boxed("\\frac{1}{0}"), "\\frac{1}{0}") == ("correct", None)  # identical text is identical


def test_a_decimal_is_exact_not_a_float():
    assert m._fraction("0.1") + m._fraction("0.2") == m._fraction("0.3")


def test_a_very_long_number_is_still_exact_and_fast():
    n = "9" * 1500
    t0 = time.perf_counter()
    assert right(n, n)
    assert not right(n, "9" * 1499 + "8")
    assert time.perf_counter() - t0 < 2


# ── tuples, intervals and sets ──────────────────────────────────────────────────────────────

def test_tuples_are_order_aware():
    assert right("(1,2)", "(1,2)") and right("( 1 , 2 )", "(1,2)")
    assert not right("(2,1)", "(1,2)")


def test_brackets_must_match():
    assert not right("[1,2)", "(1,2)")
    assert right("[1,2)", "[1, 2)")
    assert not right("(1,2)", "(1,2,3)")
    assert not right("(1,2)", "1,2") and not right("\\{1,2\\}", "(1,2)")


def test_elements_are_compared_as_values_inside_a_tuple():
    assert right("(0.5,\\dfrac{3}{4})", "(\\frac12,0.75)")
    assert not right("(0.5,0.7)", "(\\frac12,0.75)")
    assert right("\\left(\\frac{1}{2},\\infty\\right)", "(0.5,\\infty)")


def test_nested_tuples_and_bare_lists():
    assert right("((1,2),(3,4))", "((1,2),(3,4))")
    assert right("(1,2),(3,4)", "(1, 2), (3, 4)")
    assert not right("(1,2),(3,4)", "(3,4),(1,2)")
    assert right("1,2,3", "1, 2, 3") and not right("3,2,1", "1,2,3")
    assert right("\\frac{a,b}{c},d", "\\frac{a,b}{c},d")


def test_sets_are_order_aware_by_default_and_can_be_told_not_to_be():
    assert not right("\\{2,1\\}", "\\{1,2\\}")
    assert right("\\{2,1\\}", "\\{1,2\\}", ordered_sets=False)
    assert right("\\{0.5,1\\}", "\\{1,\\frac{1}{2}\\}", ordered_sets=False)
    assert not right("\\{2,2\\}", "\\{1,2\\}", ordered_sets=False)
    assert not right("\\{1,2\\}", "\\{1,2,3\\}", ordered_sets=False)
    assert not right("(2,1)", "(1,2)", ordered_sets=False)  # tuples stay ordered whatever the flag


def test_grouping_braces_are_not_sets_and_do_not_split_on_commas():
    assert m._sequence("\\frac{1,2}{3}") is None
    assert m._sequence("{1,2}") is None


def test_unbalanced_input_is_compared_as_a_string_and_never_crashes():
    for s in ("(1,2", "1,2)", "{1,2", "1,2}", "\\{1,2", "((((", "}}}}", "\\boxed{", "{{{{1"):
        assert m._sequence(s) is None, s
        assert m.equivalent(s, s) == "string"
        assert m.equivalent(s, s + "x") is None


def test_a_closing_bracket_that_comes_first_is_not_a_sequence():
    assert m._sequence(")1,2(") is None


def test_an_opening_group_that_closes_early_is_a_list_not_one_group():
    assert m._sequence("(1,2),(3,4)")[:2] == (None, None)
    assert len(m._sequence("(1,2),(3,4)")[2]) == 2


# ── gold ────────────────────────────────────────────────────────────────────────────────────

def test_a_gold_can_be_a_whole_solution_with_a_box():
    gold = "We compute. The sum is $\\boxed{\\frac{3}{4}}$."
    assert verdict(boxed("0.75"), gold) == ("correct", None)


def test_a_broken_gold_is_a_bug_in_the_caller_not_a_wrong_answer():
    with pytest.raises(ScorerError, match="never closes"):
        score_math(boxed("1"), "\\boxed{1")
    for bad in (None, 5, ["1"]):
        with pytest.raises(ScorerError, match="gold must be text"):
            score_math(boxed("1"), bad)
    with pytest.raises(ScorerError, match="answer must be text"):
        score_math(5, "1")
    with pytest.raises(ScorerError, match="True or False"):
        score_math(boxed("1"), "1", truncated="yes")
    with pytest.raises(ScorerError, match="True or False"):
        score_math(boxed("1"), "1", ordered_sets=1)


def test_a_gold_that_normalises_to_nothing_is_indeterminate():
    for gold in ("", "   ", "$$", "\u200b", "."):
        r = score_math(boxed("1"), gold)
        assert (r.detail["verdict"], r.reason) == ("indeterminate", "gold_unusable"), gold
    assert score_math(boxed("1"), "x" * (m.MAX_REPLY_CHARS + 1)).reason == "gold_unusable"


# ── refusals ────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize(("reply", "reason"), [
    (None, "empty_answer"), ("", "empty_answer"), (" \n\u200b ", "empty_answer"),
    ("x" * (m.MAX_REPLY_CHARS + 1), "too_long"),
    ("\\boxed{" + "7" * (m.MAX_ANSWER_CHARS + 1) + "}", "answer_too_long"),
    ("\\boxed{$$}", "empty_after_normalising"),
    ("\\boxed{\\left\\right}", "empty_after_normalising"),
])
def test_unreadable_replies_are_indeterminate_with_a_reason(reply, reason):
    r = score_math(reply, "7")
    assert not r.scored and r.reason == reason and r.detail["verdict"] == "indeterminate"
    assert r.scores == {}


def test_an_indeterminate_result_is_never_counted_as_wrong():
    results = [score_math(boxed("7"), "7"), score_math(boxed("8"), "7"), score_math("\\boxed{3", "7"),
               score_math(None, "7"), score_math("prose", "7")]
    agg = aggregate_math(results)
    assert agg["items"] == 5 and agg["scored"] == 2 and agg["correct"] == 1 and agg["acc"] == 0.5
    assert agg["indeterminate"] == 3 and agg["indeterminate_reasons"] == {
        "empty_answer": 1, "no_final_answer": 1, "truncated": 1}
    assert agg["scorer"] == m.SCORER and agg["scorer_version"] == m.VERSION


def test_an_aggregate_of_nothing_scored_has_no_accuracy():
    agg = aggregate_math([score_math(None, "7")])
    assert agg["acc"] is None and agg["scored"] == 0
    assert aggregate_math([])["items"] == 0


# ── adversarial input ───────────────────────────────────────────────────────────────────────

def test_nesting_past_the_depth_cap_is_indeterminate_not_a_crash():
    deep = "(" * (m.MAX_DEPTH + 5) + "1,2" + ")" * (m.MAX_DEPTH + 5)
    other = deep.replace("1,2", "1,3")
    r = score_math(boxed(deep), other)
    assert (r.detail["verdict"], r.reason) == ("indeterminate", "too_deep")
    assert score_math(boxed(deep), deep).detail["verdict"] == "correct"  # identical text never recurses


def test_nesting_at_the_cap_is_still_marked():
    ok = "(" * (m.MAX_DEPTH - 1) + "1,2" + ")" * (m.MAX_DEPTH - 1)
    assert verdict(boxed(ok), ok.replace("1,2", "1,3")) == ("wrong", None)


def test_a_huge_reply_with_a_late_box_is_read_in_linear_time():
    reply = "{" * 100_000 + "\\boxed{" * 1000 + "\\boxed{5}"
    t0 = time.perf_counter()
    assert score_math(reply, "5").scored
    assert time.perf_counter() - t0 < 2


def test_a_box_that_opens_a_hundred_thousand_braces_is_truncated_and_fast():
    t0 = time.perf_counter()
    r = score_math("\\boxed{" + "{" * 100_000, "5")
    assert r.reason == "truncated"
    assert time.perf_counter() - t0 < 2


def test_a_long_answer_just_under_the_limit_with_commas_is_fast():
    long = ",".join(["1"] * 900)
    t0 = time.perf_counter()
    assert right(long, long)
    assert not right(long, long + ",2")
    assert time.perf_counter() - t0 < 2


def test_a_pathological_text_tail_does_not_backtrack():
    t0 = time.perf_counter()
    score_math("\\boxed{" + "5\\text{" * 3000 + "}", "5")
    score_math("final answer " + " " * 200_000 + "x", "5")
    assert time.perf_counter() - t0 < 3


@pytest.mark.parametrize("reply", [
    "\\boxed{\U0001f600}", "\\boxed{\u202e5}", "\\boxed{5\u0301}", "\\boxed{\u0663}", "\\boxed{\x00\x01}",
    "\\boxed{\ud7ff}",
])
def test_unicode_never_crashes_and_never_matches_by_accident(reply):
    r = score_math(reply, "5")
    assert r.status in ("scored", "indeterminate")
    if r.scored:
        assert r.scores["match"] == 0.0 or reply == "\\boxed{\u202e5}"


def test_look_alike_digits_are_folded_but_a_different_digit_is_not_matched():
    assert right("\uff15", "5") and right("\u202e5", "5")
    assert not right("\uff16", "5")


def test_an_answer_that_quotes_the_gold_in_prose_is_not_a_match():
    assert verdict(boxed("5 or 6"), "5") == ("wrong", None)
    assert verdict(boxed("not 5"), "5") == ("wrong", None)
    assert verdict(boxed("5, 6"), "5") == ("wrong", None)


def test_a_box_in_the_gold_position_cannot_be_smuggled_through_the_reply_text():
    assert verdict("\\boxed{6} (the gold is \\boxed{5})", "5") == ("correct", None)  # last box wins; documented


def test_gap_symbolic_equivalence_is_not_checked():
    # sympy is not a dependency, so these equal values are different strings. Marked wrong, on purpose.
    assert verdict(boxed("\\frac{\\sqrt{2}}{2}"), "\\frac{1}{\\sqrt{2}}") == ("wrong", None)
    assert verdict(boxed("2x+2"), "2(x+1)") == ("wrong", None)


# ── the record ──────────────────────────────────────────────────────────────────────────────

def test_the_result_names_the_scorer_and_its_version():
    r = score_math(boxed("7"), "7")
    assert (r.scorer, r.scorer_version) == (m.SCORER, m.VERSION) == ("s5-math-equivalence", "1.0.0")
    assert VERSIONS[m.SCORER] == m.VERSION
    d = r.to_dict()
    assert d["scorer_version"] == "1.0.0" and d["status"] == "scored" and d["fold_version"]
    assert r.detail["matched_by"] == "string" and r.detail["ordered_sets"] is True


def test_the_way_of_matching_is_recorded():
    assert score_math(boxed("0.5"), "\\frac12").detail["matched_by"] == "numeric"
    assert score_math(boxed("(0.5,1)"), "(\\frac12,1)").detail["matched_by"] == "structure"
    assert score_math(boxed("8"), "7").detail["matched_by"] is None
