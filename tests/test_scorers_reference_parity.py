# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Reference agreement: our S2, S3 and S4 against the published implementations.

`golden/scorers/reference_golden.json` holds 220 seeded cases per scorer with what the reference
returned: the official SQuAD 2.0 script, `drop_eval.py` from allenai/allennlp-reading-comprehension,
the `rouge-score` package and `sacrebleu`. It is made by `golden/scorers/make_reference_golden.py`.
These tests read the file, so they need none of those packages. Where our scorers deliberately differ,
the differences are listed below, each with its reason, and pinned so they can't grow unnoticed.
"""
import json
import random
from pathlib import Path

import pytest

from senbonzakura.scorers import _core as core
from senbonzakura.scorers import aggregate_chrf, score_chrf, score_drop, score_rouge, score_span

GOLDEN = json.loads((Path(__file__).parent / "golden" / "scorers" / "reference_golden.json").read_text("utf-8"))


def test_the_golden_file_is_the_size_the_plan_asks_for_and_is_not_trivial():
    for key in ("squad", "drop", "rouge", "chrf"):
        assert len(GOLDEN[key]) >= 200
    f1s = {round(c["f1"], 2) for c in GOLDEN["squad"]}
    assert len(f1s) > 10 and 0.0 in f1s and 1.0 in f1s  # a file of all ones would prove nothing
    assert len({round(c["chrfpp"], 2) for c in GOLDEN["chrf"]}) > 20
    assert any(not c["golds"] for c in GOLDEN["squad"]) and any(len(c["gold"]) > 1 for c in GOLDEN["drop"])


def test_squad_agrees_with_the_official_script_on_every_case():
    skipped = 0
    for c in GOLDEN["squad"]:
        if c["pred"].strip() and not core.squad_normalize(c["pred"]):
            skipped += 1  # a stopword only answer: see the listed difference below
            continue
        r = score_span(c["pred"], c["golds"], empty_is_abstention=True)
        assert r.scored, c
        assert r.scores["exact"] == c["exact"], c
        assert r.scores["f1"] == pytest.approx(c["f1"], abs=1e-9), c


    assert skipped <= 10  # a few of 220, so the comparison above still covers almost all


def test_listed_difference_a_stopword_only_answer_is_not_an_abstention():
    # The official script normalises "the" to "", which equals the empty gold of an unanswerable question,
    # so answering "the" (or "a", or ".") earns full credit there. Here it is indeterminate.
    assert core.squad_normalize("the") == "" == core.squad_normalize("")
    assert score_span("the", []).reason == "empty_after_normalising"
    assert score_span(".", []).reason == "empty_after_normalising"


def test_drop_agrees_with_drop_eval_on_every_case():
    for c in GOLDEN["drop"]:
        r = score_drop(c["pred"], [c["gold"]])
        assert r.scored, c
        assert r.scores["exact"] == c["exact"], c
        assert r.scores["f1"] == c["f1"], c  # both are rounded to two places, so they must be identical


def test_rouge_agrees_with_rouge_score_to_twelve_places():
    for c in GOLDEN["rouge"]:
        r = score_rouge(c["pred"], c["refs"])
        for kind, want in c["scores"].items():
            for k in ("p", "r", "f"):
                assert r.scores[kind][k] == pytest.approx(want[k], abs=1e-12), (kind, k, c)


def test_chrf_and_chrfpp_agree_with_sacrebleu_segment_by_segment():
    for c in GOLDEN["chrf"]:
        assert score_chrf(c["hyp"], c["refs"], word_order=2).scores["chrf"] == pytest.approx(c["chrfpp"], abs=1e-12), c
        assert score_chrf(c["hyp"], c["refs"], word_order=0).scores["chrf"] == pytest.approx(c["chrf"], abs=1e-12), c


def test_corpus_chrf_agrees_with_sacrebleu_corpus_score():
    sel = [GOLDEN["chrf"][i] for i in GOLDEN["chrf_corpus"]["indexes"]]
    assert len(sel) > 100
    for order, key in ((2, "chrfpp"), (0, "chrf")):
        out = aggregate_chrf([score_chrf(c["hyp"], c["refs"], word_order=order) for c in sel])
        assert out["chrf"] == pytest.approx(GOLDEN["chrf_corpus"][key], abs=1e-6)


# ── the published examples, written out so they are checkable by eye ────────────────────────

def test_squad_published_examples():
    assert score_span("Denver Broncos", ["Denver Broncos"]).scores["f1"] == 1.0
    assert score_span("Broncos", ["Denver Broncos"]).scores["f1"] == pytest.approx(2 / 3)
    assert score_span("the Denver Broncos", ["Denver Broncos"]).scores["exact"] == 1.0


def test_drop_published_behaviours():
    # from the drop_eval docstrings and tests: numbers match as numbers; a span with a number needs that number
    assert score_drop("1", [["1.0"]]).scores["exact"] == 1.0
    assert score_drop("2", [["1"]]).scores["f1"] == 0.0


# ── the listed differences ──────────────────────────────────────────────────────────────────

def test_listed_difference_digit_punctuation_and_hyphens_in_squad_style_answers():
    assert core.squad_normalize("1.5") == "15" and core.normalize_answer("1.5") == "1.5"      # reference merges 1.5 and 15  # noqa: E501
    assert core.squad_normalize("-5") == "5" and core.normalize_answer("-5") == "-5"          # reference drops the sign
    assert core.squad_normalize("Jean-Paul") == "jeanpaul" and core.normalize_answer("Jean-Paul") == "jean paul"


def test_listed_difference_unicode_the_references_are_ascii_only():
    assert score_span("１９９８", ["1998"]).scores["exact"] == 1.0
    assert core.squad_normalize("１９９８") != core.squad_normalize("1998")
    assert score_rouge("café", ["café"]).scores["rouge1"]["f"] == 1.0  # rouge-score's tokeniser would see only "caf"
    assert score_rouge("猫坐", ["猫坐"]).scored                           # and would see no tokens at all in this one


def test_listed_difference_cjk_is_scored_by_character_where_the_squad_script_sees_one_word():
    assert score_span("北京大学", ["北京"]).scores["f1"] == pytest.approx(2 / 3)


def test_live_references_agree_on_fresh_random_text_when_installed():
    rouge_scorer = pytest.importorskip("rouge_score.rouge_scorer")
    sacrebleu_chrf = pytest.importorskip("sacrebleu.metrics").CHRF
    rng = random.Random(99)
    words = ["the", "a", "cat", "dog", "ran", "sat", "quickly", "slowly", "over", "under", "mat", "river", "12", "3.5", "bridge", "Paris", "and", "of"]  # noqa: E501
    sc = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    for _ in range(100):
        ref = " ".join(rng.choices(words, k=rng.randint(3, 25)))
        hyp = " ".join(rng.choices(words, k=rng.randint(3, 25)))
        want = sc.score(ref, hyp)
        got = score_rouge(hyp, [ref])
        for kind in want:
            assert got.scores[kind]["f"] == pytest.approx(want[kind].fmeasure, abs=1e-12)
        assert score_chrf(hyp, [ref]).scores["chrf"] == pytest.approx(
            sacrebleu_chrf(word_order=2).sentence_score(hyp, [ref]).score / 100, abs=1e-12)
