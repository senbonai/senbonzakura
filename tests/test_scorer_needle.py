# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""S13 needle containment: the generator (seeded, deterministic, the needle at its depth), the oracle (the gold
number in the reply), the null (an answer with no number, or a fixed wrong one), and every refusal.
"""
import random

import pytest

from senbonzakura.scorers import ScorerError, aggregate_needle, make_needle, score_contains
from senbonzakura.scorers import needle as m


def test_the_generator_is_deterministic_for_a_seed():
    assert make_needle(3, filler_count=50, depth=0.5) == make_needle(3, filler_count=50, depth=0.5)
    assert make_needle(3, filler_count=50, depth=0.5) != make_needle(4, filler_count=50, depth=0.5)


def test_the_needle_sits_at_its_depth_and_the_gold_is_its_number():
    item = make_needle(9, filler_count=10, depth=0.0)
    city_sentence = item["prompt"].split(".", 1)[0] + "."
    assert city_sentence.startswith("The special magic number for ")
    assert item["gold"][0] in item["prompt"]
    assert item["depth"] == 0.0 and item["filler_count"] == 10
    end = make_needle(9, filler_count=10, depth=1.0)
    assert end["prompt"].index(end["gold"][0]) > item["prompt"].index(item["gold"][0])


def test_the_question_names_the_city_in_the_needle():
    item = make_needle(12, filler_count=5, depth=0.3)
    city = item["prompt"].split("What is the special magic number for ", 1)[1].split(" mentioned", 1)[0]
    assert f"The special magic number for {city} is {item['gold'][0]}." in item["prompt"]
    assert item["prompt"].endswith("Answer with the number only.")


def test_the_gold_is_a_seven_digit_number():
    for seed in range(20):
        number = make_needle(seed, filler_count=3, depth=0.2)["gold"][0]
        assert len(number) == 7 and number.isdigit() and number[0] != "0"


@pytest.mark.parametrize(("seed", "count", "depth"), [(True, 5, 0.5), ("1", 5, 0.5), (1, 0, 0.5), (1, True, 0.5),
                                              (1, 5, -0.1), (1, 5, 1.5), (1, 5, "0.5"), (1, 5, True)])
def test_bad_generator_arguments_stop_the_run(seed, count, depth):
    with pytest.raises(ScorerError):
        make_needle(seed, filler_count=count, depth=depth)


def test_oracle_a_reply_with_the_number_is_found_whatever_the_sentence_around_it():
    item = make_needle(5, filler_count=20, depth=0.7)
    assert score_contains(f"The magic number is {item['gold'][0]}.", item["gold"]).scores["contains_all"] == 1.0
    assert score_contains(item["gold"][0], item["gold"]).scores["contains_all"] == 1.0


def test_containment_ignores_case_and_unicode_spelling():
    assert score_contains("ABC is it", ["abc"]).scores["contains_all"] == 1.0
    assert score_contains("ＡＢＣ", ["abc"]).scores["contains_all"] == 1.0


def test_every_gold_must_be_in_the_reply():
    assert score_contains("only one", ["one", "two"]).scores["contains_all"] == 0.0
    assert score_contains("one and two", ["one", "two"]).scores["contains_all"] == 1.0


def test_null_an_answer_with_no_number_or_a_fixed_wrong_one_scores_zero():
    item = make_needle(5, filler_count=20, depth=0.7)
    assert score_contains("I do not know.", item["gold"]).scores["contains_all"] == 0.0
    rng = random.Random(2)
    fixed = [score_contains("1234567", [str(rng.randint(1_000_000, 9_999_999))]) for _ in range(500)]
    assert aggregate_needle(fixed)["contains_all"] < 0.01


def test_empty_and_long_replies_are_indeterminate():
    assert score_contains("  ", ["1"]).reason == "empty_answer"
    assert score_contains(None, ["1"]).reason == "empty_answer"
    assert score_contains("x" * 400_001, ["1"]).reason == "too_long"


@pytest.mark.parametrize("bad", ["1", [], [""], [3], None])
def test_golds_must_be_non_empty_text(bad):
    with pytest.raises(ScorerError):
        score_contains("1", bad)


def test_reply_must_be_text_or_none():
    with pytest.raises(ScorerError):
        score_contains(7, ["7"])


def test_aggregate_breaks_the_score_down_by_depth():
    results = [score_contains("42", ["42"], depth=0.0), score_contains("no", ["42"], depth=0.0),
               score_contains("42", ["42"], depth=1.0), score_contains("", ["42"], depth=1.0),
               score_contains("42", ["42"])]
    agg = aggregate_needle(results)
    assert agg["contains_all"] == 0.75 and agg["indeterminate"] == 1
    assert agg["by_depth"]["0.0"] == {"contains_all": 0.5, "items": 2}
    assert agg["by_depth"]["1.0"] == {"contains_all": 1.0, "items": 1}
    assert agg["by_depth"]["None"] == {"contains_all": 1.0, "items": 1}


def test_aggregate_of_nothing_is_none():
    agg = aggregate_needle([])
    assert agg["contains_all"] is None and agg["by_depth"] == {}


def test_module_constants():
    assert m.SCORER == "s13-needle-containment" and len(m.CITIES) == 8
