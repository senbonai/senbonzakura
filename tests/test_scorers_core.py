# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The shared pieces of the scorers: folding, the normaliser, the result record and its errors."""
import pytest

from senbonzakura.scorers import _core as core


def test_fold_turns_full_width_into_ascii_and_drops_invisible_characters():
    assert core.fold("１９９８ Ｐａｒｉｓ") == "1998 Paris"
    assert core.fold("Pa\u200bris\u00ad\u202e") == "Paris"
    assert core.fold("a\x00b\x07c") == "abc"
    assert core.fold("a\tb\nc") == "a\tb\nc"  # whitespace survives
    assert core.fold("−5") == "-5"


def test_fold_composes_a_base_letter_with_its_combining_mark():
    assert core.fold("Zoe\u0308") == "Zoë"


def test_normalize_answer_equals_the_published_one_on_plain_ascii():
    for text in ["The Eiffel Tower!", "  a  Cat, an owl; the END.  ", "Hello (world)", "x"]:
        assert core.normalize_answer(text) == core.squad_normalize(text)


@pytest.mark.parametrize(("text", "want"), [
    ("1.5", "1.5"), ("15", "15"), ("-5", "-5"), ("the -5 degrees", "-5 degrees"), ("1,000", "1000"),
    ("1,5", "1 5"), ("Jean-Paul", "jean paul"), ("“Paris”", "paris"), ("«Paris»", "paris"),
    ("$5", "5"), ("5%", "5"), ("İstanbul", "istanbul"), ("2020-21", "2020 21"), ("x - y", "x y"),
])
def test_normalize_answer_repairs(text, want):
    assert core.normalize_answer(text) == want


def test_the_published_normaliser_has_the_holes_the_repairs_close():
    assert core.squad_normalize("1.5") == core.squad_normalize("15")
    assert core.squad_normalize("-5") == core.squad_normalize("5")
    assert core.normalize_answer("1.5") != core.normalize_answer("15")
    assert core.normalize_answer("-5") != core.normalize_answer("5")


def test_word_tokens_makes_each_cjk_character_a_word():
    assert core.word_tokens("hello 北京 world") == ["hello", "北", "京", "world"]
    assert core.word_tokens("") == []
    assert core.is_cjk("北") and not core.is_cjk("a")


@pytest.mark.parametrize(("text", "want"), [
    ("The answer is Paris.", "Paris."), ("answer: Paris", "Paris"), ("Final answer - 5", "5"),
    ("My answer would be Paris", "Paris"), ("So, the answer is Paris", "Paris"), ("It is Paris", "Paris"),
    ("It's Paris", "Paris"), ("That’s Paris", "Paris"), ("Paris", "Paris"), ("The answer is", "The answer is"),
    ("The answer to this question is 42", "42"),
])
def test_strip_lead_in(text, want):
    assert core.strip_lead_in(text) == want


def test_unwrap_latex_removes_wrappers_but_not_maths():
    assert core.unwrap_latex("$\\boxed{5}$").strip() == "5"
    assert core.unwrap_latex("\\text{\\textbf{Paris}}").strip() == "Paris"
    assert "\\frac" in core.unwrap_latex("$\\frac{1}{2}$")


def test_lower_fixes_the_dotted_capital_i():
    assert core.lower("İI") == "ii"


def test_require_text_and_list_fail_loudly():
    assert core.require_text(None, "x") is None
    assert core.require_text("a", "x") == "a"
    with pytest.raises(core.ScorerError, match="answer must be text or None, got int"):
        core.require_text(5, "answer")
    for bad in ("Paris", [], (), None, 5):
        with pytest.raises(core.ScorerError, match="non-empty list"):
            core.require_text_list(bad, "aliases")
    with pytest.raises(core.ScorerError, match="only strings, found int"):
        core.require_text_list(["a", 1], "aliases")
    assert core.require_text_list(("a", "b"), "x") == ["a", "b"]


def test_result_record_is_plain_data_and_names_its_scorer_version():
    r = core.ScoreResult("s", "1.2.3", core.STATUS_SCORED, {"a": 1.0}, None, {"k": 1})
    d = r.to_dict()
    assert d == {"scorer": "s", "scorer_version": "1.2.3", "fold_version": core.FOLD_VERSION, "status": "scored",
                 "reason": None, "scores": {"a": 1.0}, "detail": {"k": 1}}
    assert r.scored
    ind = core.indeterminate("s", "1", "empty_answer", mode="x")
    assert not ind.scored and ind.reason == "empty_answer" and ind.scores == {} and ind.detail == {"mode": "x"}


def test_aggregate_counts_reports_share_and_reasons():
    ok = core.ScoreResult("s", "1", core.STATUS_SCORED)
    out = core.aggregate_counts([ok, core.indeterminate("s", "1", "b"), core.indeterminate("s", "1", "a"),
                                 core.indeterminate("s", "1", "a")])
    assert out == {"items": 4, "scored": 1, "indeterminate": 3, "indeterminate_rate": 0.75,
                   "indeterminate_reasons": {"a": 2, "b": 1}}
    assert core.aggregate_counts([])["indeterminate_rate"] == 0.0
