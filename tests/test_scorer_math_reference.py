# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
r"""Reference agreement: S5 against the MATH reference's `is_equiv` (Hendrycks et al., MIT).

`golden/scorers/math_reference_golden.json` holds 334 seeded answer pairs with the reference's verdict on each,
made by `golden/scorers/make_math_golden.py`. Each pair is put to S5 as a reply `\\boxed{a}` against the gold `b`.
The reference is the bar: every pair it calls equal must be equal here. Two things go beyond it on purpose, both
named in S5's docstring: a number compares as an exact fraction, and so `1.0` and `1`, or `\\dfrac{1}{2}` and
`\\frac{2}{4}`, agree. Those two pairs are listed below with their reason and pinned, so a change in behaviour
has to change this list.
"""
import json
from pathlib import Path

from senbonzakura.scorers import score_math

GOLDEN = json.loads((Path(__file__).parent / "golden" / "scorers" / "math_reference_golden.json").read_text("utf-8"))

#: Pairs the reference calls different and S5 calls equal, with the reason. Nothing else may differ.
LISTED_DIFFERENCES = {
    ("1.0", "1"): "a number is compared as an exact value, so 1.0 and 1 agree",
    ("\\dfrac{1}{2}", "\\frac{2}{4}"): "a fraction is compared as an exact value, so unreduced fractions agree",
}


def _mark(a, b):
    return score_math("\\boxed{" + a + "}", b)


def test_the_golden_file_is_the_size_and_mix_the_plan_asks_for():
    cases = GOLDEN["cases"]
    assert len(cases) >= 300
    assert sum(c["reference_equal"] for c in cases) >= 120
    assert sum(not c["reference_equal"] for c in cases) >= 180
    assert len(GOLDEN["reference_sha256"]) == 64


def test_every_pair_the_reference_calls_equal_is_equal_here():
    missed = [c for c in GOLDEN["cases"] if c["reference_equal"] and not _mark(c["a"], c["b"]).scores.get("match")]
    assert missed == []


def test_pairs_the_reference_calls_different_are_different_here_except_the_listed_ones():
    extra = []
    for c in GOLDEN["cases"]:
        if c["reference_equal"]:
            continue
        r = _mark(c["a"], c["b"])
        assert r.scored, (c, r.reason)
        if r.scores["match"] == 1.0:
            extra.append((c["a"], c["b"]))
    assert sorted(extra) == sorted(LISTED_DIFFERENCES)


def test_each_listed_difference_is_marked_for_the_reason_it_gives():
    for (a, b), reason in LISTED_DIFFERENCES.items():
        assert reason
        r = _mark(a, b)
        assert r.scores["match"] == 1.0
        assert r.detail["matched_by"] in ("numeric", "fraction", "exact"), r.detail
