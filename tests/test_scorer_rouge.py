# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""S3, ROUGE: values worked out by hand, the tokeniser, the LCS, and every refusal."""
import random

import pytest

from senbonzakura.scorers import ScorerError, aggregate_rouge, score_rouge
from senbonzakura.scorers import rouge as m

REF = "The cat sat on the mat."


def f(pred, refs=(REF,), **kw):
    r = score_rouge(pred, list(refs), **kw)
    return {k: round(v["f"], 4) for k, v in r.scores.items()} if r.scored else r.reason


def test_values_worked_by_hand():
    r = score_rouge("the cat sat", [REF])
    # 3 unigrams all in the reference of 6: p 1, r 0.5
    assert r.scores["rouge1"] == {"p": 1.0, "r": 0.5, "f": pytest.approx(2 / 3)}
    # 2 bigrams (the cat, cat sat) of 5 in the reference
    assert r.scores["rouge2"]["r"] == pytest.approx(2 / 5) and r.scores["rouge2"]["p"] == 1.0
    assert r.scores["rougeL"]["r"] == 0.5


def test_identical_and_disjoint():
    assert f(REF) == {"rouge1": 1.0, "rouge2": 1.0, "rougeL": 1.0}
    assert f("dogs bark loudly") == {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}


def test_counts_are_clipped_so_repetition_earns_nothing():
    once, ten = f(REF)["rouge1"], f((REF + " ") * 10)["rouge1"]
    assert ten < once
    assert f("the the the the the the", [REF])["rouge1"] == pytest.approx(0.3333, abs=1e-4)


def test_best_reference_wins():
    assert f("a b c", ["x y z", "a b c"])["rouge1"] == 1.0
    assert f("a b c", ["a b c", "x y z"])["rouge1"] == 1.0


def test_tokeniser_is_the_published_one_on_ascii_and_wider_beyond():
    assert m.tokenize("Hello, World! It's 3.5 o'clock_now") == ["hello", "world", "it", "s", "3", "5", "o", "clock", "now"]  # noqa: E501
    assert m.tokenize("café 北京大学 ｆｕｌｌ") == ["café", "北", "京", "大", "学", "full"]
    assert m.tokenize("") == []


def test_lcs_length_agrees_with_the_plain_table_on_random_sequences():
    rng = random.Random(11)
    for _ in range(300):
        a = [rng.choice("abcd") for _ in range(rng.randint(0, 12))]
        b = [rng.choice("abcd") for _ in range(rng.randint(0, 12))]
        assert m.lcs_length(a, b) == _table_lcs(a, b)


def _table_lcs(a, b):
    t = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            t[i][j] = t[i - 1][j - 1] + 1 if a[i - 1] == b[j - 1] else max(t[i - 1][j], t[i][j - 1])
    return t[-1][-1]


def test_a_long_answer_is_marked_quickly_and_correctly():
    a = [f"w{i % 300}" for i in range(20000)]
    assert m.lcs_length(a, a) == 20000
    assert m.lcs_length(a, list(reversed(a))) < 20000


def test_unreadable_answers_are_indeterminate():
    assert f("") == "empty_answer" and f("  \n") == "empty_answer"
    assert score_rouge(None, [REF]).reason == "empty_answer"
    assert f("...") == "empty_after_normalising"
    assert f("x", ["..."]) == "gold_unusable"
    assert f("x " * m.MAX_LONG_TEXT_CHARS) == "too_long"
    assert f("x", ["y " * m.MAX_LONG_TEXT_CHARS]) == "too_long"
    assert f("北" * (m.MAX_TOKENS + 1)) == "too_long"
    assert f("x", ["北" * (m.MAX_TOKENS + 1)]) == "too_long"


def test_types_can_be_chosen_and_bad_ones_are_loud():
    r = score_rouge("a b", ["a b"], types=("rouge1",))
    assert list(r.scores) == ["rouge1"]
    with pytest.raises(ScorerError, match="unknown ROUGE type"):
        score_rouge("a", ["a"], types=("rouge3",))
    with pytest.raises(ScorerError, match="at least one"):
        score_rouge("a", ["a"], types=())
    with pytest.raises(ScorerError):
        score_rouge(3, ["a"])
    with pytest.raises(ScorerError):
        score_rouge("a", [])
    with pytest.raises(ScorerError):
        score_rouge("a", ["a"], source=3)


def test_echo_is_flagged_only_when_a_source_is_given():
    src = "Paragraph one is here. " * 4 + REF
    assert score_rouge(src, [REF]).detail.get("echo") is None
    assert score_rouge(src, [REF], source=src).detail["echo"] is True
    assert score_rouge(REF, [REF], source=src).detail["echo"] is False
    assert score_rouge("a", [REF], source="...").detail["echo"] is False


def test_aggregate_reports_means_echoes_and_when_it_is_not_quotable():
    src = "alpha beta gamma delta epsilon"
    rs = [score_rouge(src, [src], source=src), score_rouge("alpha", [src], source=src), score_rouge("", [src])]
    out = aggregate_rouge(rs)
    assert out["items"] == 3 and out["indeterminate"] == 1 and out["echo_rate"] == 0.5
    assert "not_quotable" in out and out["rouge1"]["f"] == pytest.approx((1.0 + 1 / 3) / 2, abs=1e-5)
    assert out["scorer"] == "s3-rouge"
    calm = aggregate_rouge([score_rouge("alpha", [src], source=src)])
    assert "not_quotable" not in calm
    empty = aggregate_rouge([])
    assert empty["rouge1"]["f"] is None and empty["echo_rate"] is None
