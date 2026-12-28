# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""S12 label F1: the reader, the oracle (every label right gives F1 and balanced accuracy of 1), the null (one
constant label on unequal classes lands at 1 over the number of labels), the hand worked values, and refusals.
"""
import pytest

from senbonzakura.scorers import ScorerError, aggregate_labels, score_label
from senbonzakura.scorers import label_f1 as m

LABELS = ["true", "false"]


def run(pairs, labels=LABELS):
    return [score_label(f"Verdict: {pred}", labels, gold) for gold, pred in pairs]


def test_oracle_every_label_right_scores_one_on_every_measure():
    pairs = [("true", "true"), ("false", "false")] * 10
    agg = aggregate_labels(run(pairs), LABELS)
    assert agg["accuracy"] == 1.0 and agg["macro_f1"] == 1.0 and agg["balanced_accuracy"] == 1.0


def test_reader_takes_the_last_line_and_ignores_case_and_punctuation():
    assert m.read_label("Reasoning first.\n**True.**", LABELS) == "true"
    assert m.read_label("FALSE", LABELS) == "false"
    assert m.read_label("label: false", LABELS) == "false"


def test_a_line_naming_no_label_or_two_is_unreadable():
    assert score_label("I am not sure", LABELS, "true").reason == "unreadable_label"
    assert score_label("true or false", LABELS, "true").reason == "unreadable_label"


def test_empty_and_long_replies_are_indeterminate():
    assert score_label("  ", LABELS, "true").reason == "empty_answer"
    assert score_label(None, LABELS, "true").reason == "empty_answer"
    assert score_label("true " * 10_000, LABELS, "true").reason == "too_long"


def test_reader_on_nothing_is_none():
    assert m.read_label("", LABELS) is None and m.read_label(None, LABELS) is None


def test_hand_worked_values_for_an_unequal_set():
    # gold: 4 true, 1 false. predicted: true, true, true, false, false
    pairs = [("true", "true"), ("true", "true"), ("true", "true"), ("true", "false"), ("false", "false")]
    pairs = [(g, p) for g, p in pairs]
    agg = aggregate_labels(run(pairs), LABELS)
    assert agg["per_label"]["true"] == {"precision": 1.0, "recall": 0.75, "f1": pytest.approx(0.857143, abs=1e-6),
                                        "gold_items": 4}
    assert agg["per_label"]["false"]["precision"] == 0.5 and agg["per_label"]["false"]["recall"] == 1.0
    assert agg["balanced_accuracy"] == pytest.approx((0.75 + 1.0) / 2)
    assert agg["accuracy"] == 0.8


def test_always_saying_the_common_label_scores_one_over_the_label_count_on_balanced_accuracy():
    pairs = [("true", "true")] * 90 + [("false", "true")] * 10
    agg = aggregate_labels(run(pairs), LABELS)
    assert agg["accuracy"] == 0.9
    assert agg["balanced_accuracy"] == 0.5


def test_a_label_only_guessed_and_never_in_gold_has_no_recall_and_is_not_averaged_in():
    pairs = [("true", "true")] * 5
    agg = aggregate_labels([*run(pairs), score_label("false", LABELS, "true")], LABELS)
    assert agg["per_label"]["false"]["recall"] is None
    assert agg["balanced_accuracy"] == pytest.approx(0.833333, abs=1e-6)


def test_a_label_never_seen_is_left_out_of_the_report():
    agg = aggregate_labels(run([("true", "true")]), LABELS)
    assert set(agg["per_label"]) == {"true"}
    assert agg["macro_f1"] == 1.0


def test_no_scored_items_gives_none_everywhere():
    agg = aggregate_labels([score_label("", LABELS, "true")], LABELS)
    assert agg["macro_f1"] is None and agg["balanced_accuracy"] is None and agg["accuracy"] is None


def test_null_constant_predictions_land_at_chance_on_balanced_accuracy():
    pairs = [("true", "false")] * 50 + [("false", "false")] * 50
    agg = aggregate_labels(run(pairs), LABELS)
    assert agg["balanced_accuracy"] == 0.5


def test_three_labels_null_is_one_third():
    labels = ["yes", "no", "maybe"]
    results = [score_label("no", labels, g) for g in labels * 20]
    assert aggregate_labels(results, labels)["balanced_accuracy"] == pytest.approx(1 / 3, abs=1e-6)


@pytest.mark.parametrize("bad", ["true", ["one"], [], ["true", "true"], [3, "x"], ["", "x"], ["not sure", "x"]])
def test_bad_label_lists_stop_the_run(bad):
    with pytest.raises(ScorerError):
        score_label("true", bad, "true")


def test_gold_must_be_one_of_the_labels():
    with pytest.raises(ScorerError):
        score_label("true", LABELS, "maybe")


def test_reply_must_be_text_or_none():
    with pytest.raises(ScorerError):
        score_label(5, LABELS, "true")


def test_aggregate_refuses_a_scored_gold_that_is_not_a_label():
    with pytest.raises(ScorerError):
        aggregate_labels([score_label("true", ["true", "false"], "true")], ["yes", "no"])
