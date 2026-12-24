# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""S2, F1 span: SQuAD token F1 and DROP's number aware F1."""
import random

import pytest

from senbonzakura.scorers import (
    ScorerError,
    aggregate_drop,
    aggregate_span,
    drop_gold_variants,
    score_drop,
    score_span,
)
from senbonzakura.scorers import span_f1 as m

TOWER = ["the Eiffel Tower"]


def span(answer, golds=TOWER, **kw):
    r = score_span(answer, golds, **kw)
    return (r.scores["exact"], round(r.scores["f1"], 4)) if r.scored else r.reason


def test_exact_and_partial_overlap():
    assert span("Eiffel Tower") == (1.0, 1.0)
    assert span("The Eiffel Tower!") == (1.0, 1.0)
    assert span("Eiffel") == (0.0, 0.6667)
    assert span("It is the Eiffel Tower in Paris.") == (0.0, 0.6667)
    assert span("The answer is the Eiffel Tower.") == (1.0, 1.0)
    assert span("London") == (0.0, 0.0)


def test_the_best_gold_counts():
    assert span("Tour Eiffel", ["Eiffel Tower", "Tour Eiffel"]) == (1.0, 1.0)


def test_token_overlap_is_a_bag_so_word_order_does_not_matter():
    assert span("York Duke of", ["Duke of York"]) == (0.0, 1.0)


def test_repeated_tokens_are_clipped():
    assert span("tower tower tower", ["tower"]) == (0.0, 0.5)


def test_cjk_is_scored_by_character():
    assert span("北京", ["北京"]) == (1.0, 1.0)
    assert span("北京大学", ["北京"]) == (0.0, 0.6667)


def test_unanswerable_items_are_right_only_for_an_explicit_abstention():
    assert span("unanswerable", []) == (1.0, 1.0)
    assert span("The passage does not say.", []) == (1.0, 1.0)
    assert span("Eiffel Tower", []) == (0.0, 0.0)
    assert span("unanswerable", TOWER) == (0.0, 0.0)
    assert span("None", ["None"]) == (1.0, 1.0)  # an answer equal to a gold is not an abstention
    assert span("the", ["the"]) == "empty_after_normalising"
    assert span("anything", ["the"]) == (0.0, 0.0)  # a gold with no tokens is an unanswerable item


def test_an_empty_answer_is_indeterminate_unless_the_caller_says_it_is_an_abstention():
    for blank in ("", None, "  \n"):
        assert span(blank) == "empty_answer"
        assert span(blank, []) == "empty_answer"
    assert span("", [], empty_is_abstention=True) == (1.0, 1.0)
    assert span(None, TOWER, empty_is_abstention=True) == (0.0, 0.0)


def test_unreadable_and_oversize_answers():
    assert span("...") == "empty_after_normalising"
    assert span("x " * m.MAX_SHORT_ANSWER_CHARS) == "too_long"


def test_is_abstention_reads_whole_phrases_and_openings_only():
    assert m.is_abstention("Unanswerable.") and m.is_abstention("No answer") and m.is_abstention("I cannot find it")
    assert not m.is_abstention("none of the above is a tower") and not m.is_abstention("Paris")


def test_lead_in_stripping_can_be_turned_off():
    assert span("The answer is Eiffel Tower", strip_answer_lead_in=False)[0] == 0.0


def test_bad_arguments_are_loud():
    with pytest.raises(ScorerError):
        score_span(5, TOWER)
    with pytest.raises(ScorerError, match="list of strings"):
        score_span("x", "Eiffel")
    with pytest.raises(ScorerError, match="list of strings"):
        score_span("x", ["a", 2])


def test_aggregate_splits_answerable_from_unanswerable_and_reports_abstention():
    rs = [score_span("Eiffel Tower", TOWER), score_span("London", TOWER), score_span("unanswerable", []),
          score_span("Paris", []), score_span("", TOWER)]
    out = aggregate_span(rs)
    assert out["items"] == 5 and out["indeterminate"] == 1 and out["indeterminate_rate"] == 0.2
    assert out["exact"] == 0.5 and out["has_ans_items"] == 2 and out["no_ans_items"] == 2
    assert out["has_ans_exact"] == 0.5 and out["no_ans_f1"] == 0.5
    assert out["abstain_rate"] == 0.25
    assert out["scorer"] == "s2-span-f1" and out["scorer_version"] == "1.0.0"
    none = aggregate_span([score_span("", TOWER)])
    assert none["exact"] is None and none["abstain_rate"] is None and none["has_ans_exact"] is None


# ── DROP ─────────────────────────────────────────────────────────────────────────────────────

def drop(answer, gold, **kw):
    gold = gold if isinstance(gold[0], list) else [gold]
    r = score_drop(answer, gold, **kw)
    return (r.scores["exact"], r.scores["f1"]) if r.scored else r.reason


def test_drop_compares_numbers_as_numbers():
    assert drop("1,000", ["1000"]) == (1.0, 1.0)
    assert drop("1e3", ["1000"]) == (1.0, 1.0)
    assert drop("$5", ["5"]) == (1.0, 1.0)
    assert drop("5%", ["5"]) == (1.0, 1.0)
    assert drop("５", ["5"]) == (1.0, 1.0)
    assert drop("6", ["5"]) == (0.0, 0.0)
    assert drop("five", ["5"]) == (0.0, 0.0)


def test_drop_f1_is_rounded_to_two_places_and_a_number_is_required_when_the_gold_has_one():
    assert drop("5 yards", ["5"]) == (0.0, 0.67)
    assert drop("many yards", ["5 yards"]) == (0.0, 0.0)
    assert drop("5 yards", ["5 yards"]) == (1.0, 1.0)


def test_drop_matches_several_spans_one_to_one():
    assert drop("Paris, London", ["Paris", "London"]) == (1.0, 1.0)
    assert drop("London and Paris", ["Paris", "London"]) == (1.0, 1.0)
    assert drop("Paris; London\nRome", ["Paris", "London"]) == (0.0, 0.67)
    assert drop("Paris", ["Paris", "London"]) == (0.0, 0.5)
    assert drop(["Paris", "London"], ["Paris", "London"]) == (1.0, 1.0)
    assert drop("Paris, France", ["Paris, France"]) == (1.0, 1.0)  # a single span gold is never split
    assert drop("Paris, London", ["Paris", "London"], split_multi_span=False)[0] == 0.0


def test_drop_takes_the_best_of_the_validated_answers():
    out = score_drop("Rome", [["Paris"], ["Rome"]])
    assert out.scores == {"exact": 1.0, "f1": 1.0} and out.detail["variants"] == 2


def test_drop_skips_a_gold_with_no_tokens_and_is_indeterminate_when_none_is_left():
    assert score_drop("x", [["the"], ["x"]]).scores["f1"] == 1.0
    assert score_drop("x", [["the"]]).reason == "gold_unusable"
    assert score_drop("x", [["", "y"]]).reason == "gold_unusable"


def test_drop_unreadable_answers():
    assert drop("", ["5"]) == "empty_answer"
    assert drop(None, ["5"]) == "empty_answer"
    assert drop([], ["5"]) == "empty_answer"
    assert drop("x " * m.MAX_SHORT_ANSWER_CHARS, ["5"]) == "too_long"
    many = ", ".join(f"w{i}" for i in range(m.MAX_SPANS + 1))
    assert drop(many, ["a1", "b1"]) == "too_many_spans"
    assert drop("x", [f"w{i}" for i in range(m.MAX_SPANS + 1)]) == "too_many_spans"


def test_drop_lead_in_and_its_switch():
    assert drop("The answer is 5", ["5"]) == (1.0, 1.0)
    assert drop("The answer is 5", ["5"], strip_answer_lead_in=False) == (0.0, 0.5)


def test_drop_bad_arguments_are_loud():
    with pytest.raises(ScorerError, match="non-empty list of span lists"):
        score_drop("x", [])
    with pytest.raises(ScorerError, match="non-empty list of strings"):
        score_drop("x", [[]])
    with pytest.raises(ScorerError, match="non-empty list of strings"):
        score_drop("x", [["a", 1]])
    with pytest.raises(ScorerError):
        score_drop(5, [["a"]])
    with pytest.raises(ScorerError):
        score_drop(["a", 5], [["a"]])


def test_drop_gold_variants_follow_the_published_order_number_spans_date():
    assert drop_gold_variants({"number": "7", "spans": ["x"], "date": {}}) == [["7"]]
    assert drop_gold_variants({"number": "", "spans": ["a", "b"], "date": {}}, [{"spans": ["c"]}]) == [["a", "b"], ["c"]]  # noqa: E501
    assert drop_gold_variants({"number": "", "spans": [], "date": {"day": "3", "month": "May", "year": "1999"}}) == [["3 May 1999"]]  # noqa: E501
    with pytest.raises(ScorerError, match="none of number, spans or date"):
        drop_gold_variants({"number": "", "spans": []})


def test_drop_normalize_matches_the_published_function_on_tricky_tokens():
    assert m.drop_normalize("The 1,000-year Wars!") == "1000.0 year wars"
    assert m.drop_normalize("  ") == ""
    assert m.drop_normalize("a an the") == ""


def test_max_assignment_finds_the_best_one_to_one_total():
    assert m.max_assignment([]) == 0.0
    assert m.max_assignment([[]]) == 0.0
    assert m.max_assignment([[0.5, 1.0], [1.0, 0.9]]) == pytest.approx(2.0)
    assert m.max_assignment([[1.0, 0.0, 0.5]]) == 1.0           # more columns than rows
    assert m.max_assignment([[0.2], [0.9], [0.4]]) == 0.9       # more rows than columns
    rng = random.Random(7)
    for _ in range(200):  # brute force agreement on small random matrices
        r, c = rng.randint(1, 4), rng.randint(1, 4)
        mat = [[rng.random() for _ in range(c)] for _ in range(r)]
        assert m.max_assignment(mat) == pytest.approx(_brute(mat))


def _brute(mat):
    import itertools

    r, c = len(mat), len(mat[0])
    if r > c:
        mat, r, c = [list(x) for x in zip(*mat, strict=True)], c, r
    return max(sum(mat[i][p[i]] for i in range(r)) for p in itertools.permutations(range(c), r))


def test_aggregate_drop():
    rs = [score_drop("5", [["5"]]), score_drop("6", [["5"]]), score_drop("", [["5"]])]
    out = aggregate_drop(rs)
    assert out["exact"] == 0.5 and out["f1"] == 0.5 and out["indeterminate"] == 1
    assert out["scorer"] == "s2-drop-f1" and out["scorer_version"] == "1.0.0"
    assert aggregate_drop([])["f1"] is None
