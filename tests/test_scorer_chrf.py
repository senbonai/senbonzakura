# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""S4, chrF and chrF++: hand worked values, aggregation by summed counts, and every refusal."""
import pytest

from senbonzakura.scorers import ScorerError, aggregate_chrf, score_chrf
from senbonzakura.scorers import chrf as m

REF = "Le chat est assis sur le tapis."


def chrf(h, refs=(REF,), **kw):
    r = score_chrf(h, list(refs), **kw)
    return round(r.scores["chrf"], 4) if r.scored else r.reason


def test_identical_is_one_and_unrelated_is_near_zero():
    assert chrf(REF) == 1.0 and chrf(REF, word_order=0) == 1.0
    assert chrf("zzzzzz qqqq") == 0.0


def test_a_hand_worked_case():
    # "ab" against "ab": orders 1 and 2 match fully, orders 3 to 6 have no n-grams on either side,
    # so the effective order is 2 and the score is 1. "ab" against "ac": order 1 half, order 2 none.
    assert chrf("ab", ["ab"], word_order=0) == 1.0
    r = score_chrf("ab", ["ac"], word_order=0)
    # precision and recall both (0.5 + 0) / 2 = 0.25; F2 of equal p and r is that value
    assert r.scores["chrf"] == pytest.approx(0.25)


def test_whitespace_and_case_rules():
    assert chrf("Lechatestassissurletapis.", word_order=0) == 1.0   # whitespace is ignored in character n-grams
    assert chrf("LE CHAT EST ASSIS SUR LE TAPIS.") < 1.0  # case is kept, as sacreBLEU does by default


def test_word_order_changes_the_score_and_the_split_of_punctuation_matters():
    assert chrf("Le chat (est) assis", ["Le chat est assis"]) != chrf("Le chat (est) assis", ["Le chat est assis"], word_order=0)  # noqa: E501
    assert m._words("hello, (world) a !x") == ["hello", ",", "(world", ")", "a", "!", "x"]


def test_best_reference_wins():
    assert chrf("bonjour", ["au revoir", "bonjour"]) == 1.0
    assert chrf("bonjour", ["bonjour", "au revoir"]) == 1.0


def test_a_zero_width_space_and_a_decomposed_accent_do_not_change_the_score():
    assert chrf("Le chat est assis sur le tapis.") == chrf("Le\u200b chat est assis sur le tapis.")
    assert chrf("café", ["café"]) == 1.0
    assert chrf("cafe\u0301", ["café"]) == 1.0


def test_unreadable_answers_are_indeterminate():
    assert chrf("") == "empty_answer" and chrf("   ") == "empty_answer"
    assert score_chrf(None, [REF]).reason == "empty_answer"
    assert chrf("....") == "empty_after_normalising" and chrf("-- \u200b !") == "empty_after_normalising"
    assert chrf("x", ["   "]) == "gold_unusable"
    assert chrf("x" * (m.MAX_LONG_TEXT_CHARS + 1)) == "too_long"
    assert chrf("x", ["y" * (m.MAX_LONG_TEXT_CHARS + 1)]) == "too_long"


def test_bad_arguments_are_loud():
    with pytest.raises(ScorerError, match="word_order"):
        score_chrf("a", ["a"], word_order=3)
    with pytest.raises(ScorerError):
        score_chrf(1, ["a"])
    with pytest.raises(ScorerError):
        score_chrf("a", [])


def test_corpus_score_sums_counts_and_is_not_the_mean_of_segments():
    a = score_chrf("ab", ["ab"], word_order=0)
    b = score_chrf("xyzxyzxyz", ["qqqqqqqqqqqq"], word_order=0)
    out = aggregate_chrf([a, b])
    assert out["chrf"] != round((a.scores["chrf"] + b.scores["chrf"]) / 2, 6)
    assert out["items"] == 2 and out["scorer"] == "s4-chrf" and out["scorer_version"] == "1.0.0"
    assert "not_quotable" not in out


def test_aggregate_refuses_to_mix_chrf_and_chrfpp_and_handles_nothing_scored():
    with pytest.raises(ScorerError, match="different word orders"):
        aggregate_chrf([score_chrf("a b", ["a b"], word_order=0), score_chrf("a b", ["a b"], word_order=2)])
    out = aggregate_chrf([score_chrf("", ["a"])])
    assert out["chrf"] is None and out["indeterminate"] == 1


def test_padding_is_visible_and_makes_the_corpus_not_quotable():
    padded = score_chrf(REF + " extra words " * 30, [REF])
    assert padded.detail["length_ratio"] > m.OVER_LONG_RATIO
    out = aggregate_chrf([padded, score_chrf(REF, [REF])])
    assert out["over_long_rate"] == 0.5 and "not_quotable" in out


def test_f_score_edge_cases():
    assert m._f_score([0, 0, 0] * 8, 8) == 0.0                 # nothing on either side
    assert m._f_score([5, 5, 0] * 8, 8) == 0.0                 # both sides have n-grams, none shared
