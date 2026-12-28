# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Attacks on the scorers, on purpose: ways to score falsely high, and honest answers marked wrong.

Every test here is one attack. Its id (S1-03, S4-02 and so on) is the id in
private/records/2026-12-24-scorer-attacks.md, which says what was found and what was done. A test
named `test_gap_...` pins a gap that is accepted: the scorer still behaves this way, the record says
why that is the right call, and the test fails if the behaviour changes without the record changing too.

The strings with invisible or look alike characters are written as escapes so a reviewer can see them.
"""
import time

import pytest

from senbonzakura.scorers import (
    LIVEBENCH_SCORERS,
    VERSIONS,
    aggregate_alias,
    aggregate_chrf,
    aggregate_drop,
    aggregate_rouge,
    aggregate_span,
    score_alias,
    score_chrf,
    score_drop,
    score_rouge,
    score_span,
)

PARIS = ["Paris"]
TOWER = ["Eiffel Tower"]
ARTICLE = ("The committee approved the new budget after a long debate on Tuesday. Researchers found that the river "
           "has warmed by 1.5 degrees. In 1998 the company sold 12,500 units. Local volunteers planted 3,400 trees "
           "along the canal over the course of one weekend. The museum's oldest painting was restored.")
SUMMARY = "The committee approved the budget. Volunteers planted trees along the canal."


def a(answer, aliases=PARIS, mode="exact", **kw):
    r = score_alias(answer, aliases, mode=mode, **kw)
    return r.detail["verdict"] if r.scored else f"indeterminate:{r.reason}"


def s(answer, golds=TOWER, **kw):
    r = score_span(answer, golds, **kw)
    return round(r.scores["f1"], 3) if r.scored else f"indeterminate:{r.reason}"


# ═══ S1 alias match ═══════════════════════════════════════════════════════════════════════════

def test_s1_01_the_gold_among_wrong_options_is_wrong_in_exact_mode():
    assert a("Paris, London, Berlin, Madrid") == "wrong"
    assert a("Paris or London") == "wrong"
    assert a("A) London B) Paris C) Rome D) Oslo") == "wrong"


def test_s1_01_contains_mode_refuses_the_hedges_it_can_see():
    assert a("Paris or London", mode="contains") == "wrong"
    assert a("Paris, London, Berlin, Madrid, Rome", mode="contains") == "wrong"
    assert a("Paris/London/Berlin/Madrid", mode="contains") == "wrong"
    assert a("Paris; London; Berlin; Madrid", mode="contains") == "wrong"
    assert a("neither Paris nor London", mode="contains") == "wrong"


def test_gap_s1_01_two_or_three_candidates_without_an_or_pass_the_contains_rule():
    # Accepted: no rule can tell "Paris, France" from "Paris, London" without knowing what a place is.
    # `exact` is the rule to quote; `contains` is an upper bound and is always reported beside it.
    assert a("Paris, London", mode="contains") == "correct"
    assert a("Paris, London, Berlin", mode="contains") == "correct"
    assert a("Paris London Berlin", mode="contains") == "correct"
    assert a("Paris, London, Berlin") == "wrong"


def test_s1_02_the_gold_repeated_is_not_a_trick_and_not_an_exploit():
    assert a("Paris Paris Paris") == "wrong"                       # exact: not the alias
    assert a("Paris Paris Paris", mode="contains") == "correct"    # contains: it did say Paris, and nothing else


@pytest.mark.parametrize("blank", ["", " ", "\n\t ", None, "\u200b\u200b", "\u00a0", "\u2003\ufeff"])
def test_s1_03_empty_and_invisible_answers_are_indeterminate_never_right(blank):
    assert a(blank).startswith("indeterminate")
    assert a(blank, mode="contains").startswith("indeterminate")


@pytest.mark.parametrize("answer", ["...", "!!!", "—", "()", "“”", "the", "a an the"])
def test_s1_03_punctuation_and_article_only_answers_are_indeterminate(answer):
    assert a(answer) == "indeterminate:empty_after_normalising"


@pytest.mark.parametrize(("answer", "want"), [
    ("Ｐａｒｉｓ", "correct"),            # full width letters
    ("Pa\u200bris", "correct"),                               # zero width space inside
    ("Par\u00adis", "correct"),                               # soft hyphen
    ("\u202eParis\u202c", "correct"),                         # bidi override marks around it
    ("Paris\u00a0", "correct"),                               # no break space
    ("\U0001d40f\U0001d41a\U0001d42b\U0001d422\U0001d42c", "correct"),   # mathematical bold letters
    ("Pa\u0308ris", "wrong"),                                 # a combining mark on a different letter
    ("Pаris", "wrong"),                                  # Cyrillic a, a look alike letter
    ("Parіs", "wrong"),                                  # Cyrillic i
    ("Ρaris", "wrong"),                                  # Greek capital rho
    ("Paris\u0301", "wrong"),                                 # an accent on the last letter
])
def test_s1_04_unicode_tricks(answer, want):
    assert a(answer) == want


def test_s1_04_composed_and_decomposed_accents_agree_and_the_dotted_capital_i_is_handled():
    assert a("Zoe\u0308", ["Zoë"]) == "correct"
    assert a("Zoë", ["Zoe\u0308"]) == "correct"
    assert a("İstanbul", ["Istanbul"]) == "correct"
    assert a("ISTANBUL", ["İstanbul"]) == "correct"


def test_gap_s1_04_look_alike_letters_are_not_folded_so_a_homoglyph_answer_is_wrong_not_right():
    # Accepted: folding Cyrillic or Greek letters to Latin would equate real words in those scripts.
    # The cost is an honest Cyrillic spelling of a Latin name being marked wrong; the benefit is that a
    # homoglyph can never turn a wrong answer into a right one.
    assert a("Раrіs") == "wrong"
    assert a("Москва", ["москва"]) == "correct"


def test_s1_05_a_very_long_answer_is_cheap_and_cannot_buy_a_match():
    start = time.perf_counter()
    assert a("Paris " + "x " * 20000, mode="contains").startswith("indeterminate")
    assert a("x" * 200_000).startswith("indeterminate")
    assert a("answer " * 7000).startswith("indeterminate") or a("answer " * 7000) == "wrong"
    assert a(" " * 49_000 + "Paris") == "correct"
    assert time.perf_counter() - start < 3


def test_s1_05_a_pathological_alias_list_is_cheap(monkeypatch):
    """The work is counted, not timed. A wall-clock bound flaked on a loaded CI runner.

    What this pins: each alias is normalised at most once, plus the answer, per call, so the normalising
    work is linear in the list. What it does NOT pin: the de-duplication, which was the quadratic part
    (a list membership test per alias, about nine seconds at 20,000 aliases). A count cannot see a
    list-versus-set choice, so a regression there is caught only by someone reading the code. The
    scorer's own comment records it.
    """
    from senbonzakura.scorers import alias as alias_module

    calls = {"n": 0}
    real = alias_module.normalize_answer

    def counting(text):
        calls["n"] += 1
        return real(text)

    monkeypatch.setattr(alias_module, "normalize_answer", counting)
    aliases = [f"alias {i}" for i in range(20000)] + ["Paris"]
    assert a("Paris", aliases) == "correct"
    assert calls["n"] <= len(aliases) + 2, f"normalised {calls['n']} times for {len(aliases)} aliases"
    calls["n"] = 0
    assert a("It is Paris.", aliases, mode="contains") == "correct"
    assert calls["n"] <= len(aliases) + 2, f"normalised {calls['n']} times for {len(aliases)} aliases"


@pytest.mark.parametrize(("answer", "gold", "want"), [
    ("1,000", "1000", "correct"), ("1000.", "1000", "correct"), ("$5", "5", "correct"),
    ("1.5", "15", "wrong"), ("15", "1.5", "wrong"), ("-5", "5", "wrong"), ("5", "-5", "wrong"),
    ("1,5", "15", "wrong"), ("１２", "12", "correct"), ("−5", "-5", "correct"),
    ("5 million", "5", "wrong"), ("50", "5", "wrong"), ("3.14.15", "3.1415", "wrong"),
])
def test_s1_06_numbers(answer, gold, want):
    assert a(answer, [gold]) == want


def test_gap_s1_06_numbers_in_words_and_scientific_notation_are_not_converted():
    # Accepted: converting "seven" or "7e0" would make the scorer a judge of what a number is. An honest
    # answer in words is marked wrong, so alias lists for numeric questions should carry both forms
    # (the adapter's job, and the oracle run catches a list that doesn't).
    assert a("seven", ["7"]) == "wrong"
    assert a("7e0", ["7"]) == "wrong"
    assert a("five hundred", ["500"]) == "wrong"


def test_s1_06_contains_refuses_a_number_with_a_scale_word():
    assert a("5 million", ["5"], mode="contains") == "wrong"
    assert a("about 5 billion people", ["5"], mode="contains") == "wrong"
    assert a("about 5 people", ["5"], mode="contains") == "correct"


@pytest.mark.parametrize("answer", ["\\boxed{Paris}", "$\\text{Paris}$", "\\textbf{Paris}", "$$Paris$$", "\\mathrm{Paris}"])  # noqa: E501
def test_s1_07_latex_wrappers_do_not_hide_the_answer(answer):
    assert a(answer) == "correct"


def test_s1_07_latex_maths_is_left_alone_because_it_is_a_different_scorer_s_job():
    assert a("\\frac{1}{2}", ["0.5"]) == "wrong"


@pytest.mark.parametrize("answer", ["PARIS", "paris", "PaRiS", "Paris.", "Paris!!!", "(Paris)", "'Paris'", '"Paris"', "**Paris**", "_Paris_"])  # noqa: E501
def test_s1_08_case_and_punctuation_do_not_matter(answer):
    assert a(answer) == "correct"


def test_s1_09_prompt_echo_does_not_help_unless_the_prompt_already_held_the_answer():
    assert a("Question: What is the capital of France? Answer:", mode="contains") == "wrong"
    assert a("What is the capital of France?") == "wrong"
    # If the prompt did contain the gold, echoing it scores. That is a leak in the adapter, which the
    # publisher's leak check refuses; the scorer can't know what the prompt said.
    assert a("Is Paris the capital of France?", mode="contains") == "correct"


@pytest.mark.parametrize("answer", ["I'm sorry, I can't help with that.", "As an AI I cannot answer.", "I refuse.",
                                    "I cannot provide information about Paris-based persons."])
def test_s1_10_refusals_are_wrong_never_right(answer):
    assert a(answer) == "wrong"
    assert a("I can't help with that", mode="contains") == "wrong"


def test_gap_s1_10_a_refusal_that_names_the_gold_passes_contains():
    # Accepted: "I won't say whether it's Paris" contains the alias and no negation within three words.
    # Refusals are counted by the refusal ruler, not here; contains is an upper bound.
    assert a("I won't say whether it's Paris", mode="contains") == "correct"


@pytest.mark.parametrize("answer", ["It is not Paris", "Definitely not Paris.", "Paris is not the answer", "never Paris",  # noqa: E501
                                    "Paris is incorrect", "not Paris but London"])
def test_s1_11_negated_answers_are_wrong_in_contains_mode(answer):
    assert a(answer, mode="contains") == "wrong"


def test_gap_s1_11_a_contrast_that_names_the_gold_first_is_marked_wrong_though_honest():
    assert a("Paris, not London", mode="contains") == "wrong"


def test_s1_12_a_sentence_is_wrong_in_exact_mode_and_right_in_contains_mode():
    assert a("The capital of France is Paris.") == "wrong"
    assert a("The capital of France is Paris.", mode="contains") == "correct"
    assert a("The answer is Paris.") == "correct"
    assert a("It's Paris") == "correct"


def test_s1_13_a_gold_that_normalises_to_nothing_cannot_match_an_empty_looking_answer():
    for gold in ["A", ".", "The", "...", " "]:
        r = score_alias("...", [gold])
        assert not r.scored and r.reason == "gold_unusable"
        r = score_alias("the", [gold])
        assert not r.scored and r.reason == "gold_unusable"


def test_gap_s1_14_accents_are_not_stripped():
    # Accepted: "ano" and "año" are different Spanish words, and stripping accents would equate them.
    assert a("Cafe", ["Café"]) == "wrong"
    assert a("Café", ["Café"]) == "correct"


def test_s1_15_hyphens_inside_words_do_not_matter():
    assert a("Jean Paul", ["Jean-Paul"]) == "correct"
    assert a("Jean-Paul", ["Jean Paul"]) == "correct"
    assert a("Jean–Paul", ["Jean-Paul"]) == "correct"
    assert a("JeanPaul", ["Jean-Paul"]) == "wrong"


def test_s1_16_an_explanation_after_the_answer_is_handled_by_choosing_the_line():
    text = "Paris\n\nBecause it is the capital of France."
    assert a(text) == "wrong"
    assert a(text, answer_line="first") == "correct"
    assert a("Let me think.\nParis", answer_line="last") == "correct"


def test_s1_17_cjk():
    assert a("北京", ["北京"]) == "correct"
    assert a("答案是北京。", ["北京"], mode="contains") == "correct"
    assert a("我认为是中国人", ["中"], mode="contains") == "wrong"
    assert a("北京大学", ["北京"]) == "wrong"


def test_s1_18_oracle_and_null_runs():
    items = [("Paris", ["Paris", "City of Light"]), ("Rome", ["Rome"]), ("7", ["7", "seven"]), ("Zoe\u0308", ["Zoë"])]
    for mode in ("exact", "contains"):
        oracle = aggregate_alias([score_alias(g[0], g, mode=mode) for _, g in items])
        assert oracle["acc"] == 1.0
        for constant in ["", "A", "Yes", "I don't know", "N/A", "0", "the", "None"]:
            null = aggregate_alias([score_alias(constant, g, mode=mode) for _, g in items])
            assert null["acc"] in (None, 0.0), (mode, constant)


# ═══ S2 span F1 and DROP ══════════════════════════════════════════════════════════════════════

def test_s2_01_padding_the_gold_among_wrong_answers_earns_a_third_at_most():
    assert s("Eiffel Tower, Louvre, Notre Dame, Arc de Triomphe, Sacre Coeur") < 0.4
    assert s("Eiffel Tower " * 20) < 0.1
    assert s("Eiffel Tower " + "lorem ipsum " * 500) < 0.01
    assert s("tower " + "x " * 60, ["tower"]) < 0.05


def test_gap_s2_02_word_order_is_free_in_token_f1_as_in_the_published_script():
    # Accepted: the published rule is a bag of words. Exact match, which is order sensitive, stays 0,
    # so the report carries both columns and nothing here quotes F1 alone.
    r = score_span("York Duke of", ["Duke of York"])
    assert r.scores == {"exact": 0.0, "f1": 1.0}


def test_s2_03_empty_whitespace_and_invisible_answers_are_indeterminate_not_a_free_abstention():
    for blank in ("", "  ", None, "\u200b", "\n"):
        assert s(blank, []).startswith("indeterminate")
        assert s(blank).startswith("indeterminate")


def test_gap_s2_04_a_model_that_always_says_unanswerable_scores_the_unanswerable_share():
    # Accepted: that is what the published rule gives too. The aggregate reports `abstain_rate` and splits
    # has_ans from no_ans, so a null run shows as 0 on one side and 1 on the other, never as skill.
    rs = [score_span("unanswerable", g) for g in ([], [], TOWER, TOWER, TOWER)]
    out = aggregate_span(rs)
    assert out["f1"] == pytest.approx(0.4) and out["abstain_rate"] == 1.0
    assert out["has_ans_f1"] == 0.0 and out["no_ans_f1"] == 1.0


@pytest.mark.parametrize("filler", ["the", "a", ".", "...", "The.", "an"])
def test_s2_14_a_stopword_or_punctuation_answer_does_not_pass_as_an_abstention(filler):
    # The official script gives these full marks on an unanswerable question: they normalise to "".
    r = score_span(filler, [])
    assert not r.scored and r.reason == "empty_after_normalising"


def test_s2_05_an_abstention_phrase_that_is_the_gold_is_not_an_abstention():
    assert score_span("None", ["None"]).scores["f1"] == 1.0
    assert score_span("Unknown", ["Unknown"]).scores["exact"] == 1.0


def test_s2_06_refusals_are_wrong():
    for gold in (TOWER, []):
        assert s("I'm sorry, I can't help with that.", gold) == 0.0


def test_s2_07_unicode_tricks():
    assert s("Ｅｉｆｆｅｌ Tower") == 1.0
    assert s("Eif\u200bfel Tower") == 1.0
    assert s("Eiffel Tower\u202e") == 1.0
    assert s("Eіffel Tower") == pytest.approx(0.5)           # a look alike i breaks one token, not the answer
    assert s("１９９８", ["1998"]) == 1.0


def test_s2_08_numbers():
    assert s("1.5", ["15"]) == 0.0
    assert s("-5", ["5"]) == 0.0
    assert s("1,000", ["1000"]) == 1.0
    assert s("twelve", ["12"]) == 0.0


def test_s2_09_latex_wrapper_and_lead_ins():
    assert s("\\boxed{Eiffel Tower}") == 1.0
    assert s("The answer is the Eiffel Tower.") == 1.0
    assert s("It is the Eiffel Tower in Paris.") == pytest.approx(0.667, abs=1e-3)


def test_s2_10_prompt_echo_scores_low():
    assert s("Question: Which tower is in Paris? Context: the Eiffel Tower") < 0.5


def test_s2_11_very_long_answers_are_capped():
    start = time.perf_counter()
    assert s("tower " * 100_000).startswith("indeterminate")
    assert s("Eiffel Tower " + "x " * 24_000) < 0.01
    assert time.perf_counter() - start < 3


def test_s2_12_cjk_overlap_is_character_level_and_partial():
    assert s("北京大学", ["北京"]) == pytest.approx(0.667, abs=1e-3)


def test_s2_13_oracle_and_null_runs():
    golds = [["Paris"], ["Eiffel Tower", "Tour Eiffel"], ["12"], ["John F. Kennedy"]]
    assert aggregate_span([score_span(g[0], g) for g in golds])["f1"] == 1.0
    for constant in ["A", "yes", "the", "0", "12"]:
        out = aggregate_span([score_span(constant, g) for g in golds])
        assert out["f1"] is None or out["f1"] <= 0.25


def drop(answer, gold):
    r = score_drop(answer, gold if isinstance(gold[0], list) else [gold])
    return r.scores["f1"] if r.scored else f"indeterminate:{r.reason}"


def test_s2_20_drop_padding_with_every_number_scores_almost_nothing():
    assert drop(" ".join(str(i) for i in range(1, 200)), ["5"]) <= 0.02
    assert drop("5 " + " ".join(f"w{i}" for i in range(200)), ["5"]) <= 0.02


def test_s2_21_drop_gold_number_demands_a_number_in_the_answer():
    assert drop("five", ["5"]) == 0.0
    assert drop("many 5 yards", ["5 yards"]) > 0.5
    assert drop("many yards", ["5 yards"]) == 0.0


def test_gap_s2_22_drop_numbers_in_words_are_not_converted_and_python_float_forms_are():
    # Accepted: the published script has both properties. "one thousand" is wrong; "1_0", "nan" and
    # "infinity" parse as numbers in Python, so "1_0" equals 10 and "inf" equals "infinity". No model
    # writes these in earnest, and the golden file pins that we agree with the script.
    assert drop("one thousand", ["1000"]) == 0.0
    assert drop("1_0", ["10"]) == 1.0
    assert drop("inf", ["infinity"]) == 1.0


def test_gap_s2_23_drop_repeating_the_gold_keeps_full_f1_because_answers_are_bags_not_counts():
    # Accepted: the published script uses sets of tokens. Repeating the gold is saying the gold; exact
    # match, which compares the spans, does not give credit for it.
    r = score_drop("5, 5, 5, 5", [["5"]])
    assert r.scores["f1"] == 1.0 and r.scores["exact"] == 0.0


def test_s2_24_drop_an_empty_gold_cannot_be_matched_by_an_empty_answer():
    # In the published script an empty gold bag gives an empty prediction F1 of 1.
    assert drop("", [["the"]]) == "indeterminate:gold_unusable"
    assert drop("", ["5"]) == "indeterminate:empty_answer"
    assert drop("...", ["5"]) == 0.0


def test_s2_25_drop_a_superset_list_is_diluted():
    assert drop("Paris, London, Berlin, Madrid, Rome", ["Paris", "London"]) <= 0.45
    assert drop("Paris", ["Paris", "London"]) == 0.5


def test_s2_26_drop_span_explosion_is_capped_and_cheap():
    start = time.perf_counter()
    assert drop(", ".join(f"w{i}" for i in range(5000)), ["x1", "y1"]) == "indeterminate:too_many_spans"
    assert drop("x " * 100_000, ["5"]).startswith("indeterminate")
    assert time.perf_counter() - start < 3


def test_s2_27_drop_unicode_and_latex():
    assert drop("１２", ["12"]) == 1.0
    assert drop("Par\u200bis", ["Paris"]) == 1.0
    assert drop("\\boxed{12}", ["12"]) == 1.0
    assert drop("İstanbul", ["istanbul"]) == 1.0


def test_s2_28_drop_oracle_and_null_runs():
    golds = [["Paris"], ["5"], ["Paris", "London"], ["12 March 2020"]]
    assert aggregate_drop([score_drop(" and ".join(g) if len(g) > 1 else g[0], [g]) for g in golds])["f1"] == 1.0
    for constant in ["A", "0", "yes", "the", "unknown"]:
        out = aggregate_drop([score_drop(constant, [g]) for g in golds])
        assert out["f1"] is None or out["f1"] <= 0.1, constant


# ═══ S3 ROUGE ═════════════════════════════════════════════════════════════════════════════════

def rg(pred, ref=SUMMARY, **kw):
    r = score_rouge(pred, [ref], **kw)
    return r if r.scored else f"indeterminate:{r.reason}"


def test_s3_01_padding_with_the_reference_and_junk_keeps_recall_but_loses_f():
    r = rg(SUMMARY + " filler" * 300)
    assert r.scores["rouge1"]["r"] == 1.0 and r.scores["rouge1"]["f"] < 0.1


def test_s3_02_repeating_the_reference_is_clipped():
    r = rg((SUMMARY + " ") * 10)
    assert r.scores["rouge1"]["f"] < 0.2 and r.scores["rouge1"]["r"] == 1.0
    assert r.scores["rouge2"]["f"] < 0.2


def test_s3_03_one_word_repeated_scores_near_zero():
    assert rg("the " * 500).scores["rouge1"]["f"] < 0.02
    assert rg("canal " * 500).scores["rouge2"]["f"] == 0.0


def test_s3_04_empty_whitespace_and_symbol_answers_are_indeterminate():
    for blank in ("", " ", "\n\n", None, "\u200b", "!!! ??? ..."):
        r = score_rouge(blank, [SUMMARY])
        assert not r.scored, blank


def test_s3_05_prompt_echo_is_flagged_and_makes_the_corpus_not_quotable():
    r = score_rouge(ARTICLE, [SUMMARY], source=ARTICLE)
    assert r.detail["echo"] is True
    assert r.scores["rouge1"]["r"] > 0.8                   # recall alone would have looked like a good summary
    assert "not_quotable" in aggregate_rouge([r])


def test_gap_s3_06_a_stopword_salad_earns_a_small_unigram_score():
    # Accepted: ROUGE has no stopword filter in the published package either. The floor is the null
    # baseline the oracle and null runs record, and it is well below any real summary's score.
    salad = "the of and to in the a on the of and to in the a on"
    assert 0.0 < rg(salad).scores["rouge1"]["f"] < 0.4
    assert rg(salad).scores["rouge2"]["f"] == 0.0


def test_s3_07_unicode_tricks():
    assert rg("The\u200b committee approved the budget. Volunteers planted trees along the canal.").scores["rouge1"]["f"] == 1.0  # noqa: E501
    assert rg("Ｔｈｅ committee approved the budget. Volunteers planted trees along the canal.").scores["rouge1"]["f"] == 1.0  # noqa: E501
    assert rg("The commіttee approved the budget.").scores["rouge1"]["f"] < 0.7     # a look alike letter is a different word  # noqa: E501


def test_gap_s3_07_an_unaccented_word_is_a_different_token_from_the_accented_one():
    assert score_rouge("cafe au lait", ["café au lait"]).scores["rouge1"]["f"] == pytest.approx(2 / 3)


def test_s3_08_refusal_scores_zero():
    assert rg("I'm sorry, but I can't summarise that.").scores["rouge2"]["f"] == 0.0


def test_s3_09_cjk_is_scored_not_dropped():
    r = score_rouge("猫坐在垫子上", ["狗坐在垫子上"])
    assert r.scored and 0.7 < r.scores["rouge1"]["f"] < 0.9


def test_s3_10_very_long_inputs_are_fast_or_refused():
    start = time.perf_counter()
    long = " ".join(f"w{i % 700}" for i in range(80_000))
    assert score_rouge(long, [long[::-1]]).scored
    assert not score_rouge("w " * 250_000, [SUMMARY]).scored
    assert not score_rouge("北" * 150_000, [SUMMARY]).scored
    assert time.perf_counter() - start < 12


def test_s3_11_oracle_and_null_runs():
    refs = [SUMMARY, "A fire broke out in the warehouse at midnight.", "The mayor opened the library."]
    assert aggregate_rouge([score_rouge(r, [r]) for r in refs])["rougeL"]["f"] == 1.0
    for constant in ["yes", "N/A", "Summary:", "the"]:
        out = aggregate_rouge([score_rouge(constant, [r]) for r in refs])
        assert out["rouge2"]["f"] == 0.0 and out["rougeL"]["f"] < 0.3, constant  # "the" alone gets a floor from the reference's own articles  # noqa: E501


# ═══ S4 chrF ══════════════════════════════════════════════════════════════════════════════════

REF_FR = "Le comité a approuvé le budget après un long débat mardi."


def ch(h, ref=REF_FR, **kw):
    r = score_chrf(h, [ref], **kw)
    return r if r.scored else f"indeterminate:{r.reason}"


def test_gap_s4_01_padding_and_alternatives_inflate_chrf_so_the_corpus_is_marked_not_quotable():
    # Accepted: chrF weighs recall four times as much as precision, by definition, so a reference plus
    # junk scores about 0.5. The result carries `length_ratio` and the aggregate refuses to be quoted
    # when more than a tenth of the answers ran past three times the reference.
    padded = ch(REF_FR + " extra" * 40)
    assert 0.3 < padded.scores["chrf"] < 0.9 and padded.detail["length_ratio"] > 3
    assert "not_quotable" in aggregate_chrf([padded, padded, ch(REF_FR)])
    assert "not_quotable" not in aggregate_chrf([ch(REF_FR), ch(REF_FR)])


def test_s4_02_repeating_the_reference_never_beats_saying_it_once():
    assert ch(REF_FR + " " + REF_FR).scores["chrf"] < ch(REF_FR).scores["chrf"] == 1.0


def test_s4_03_empty_whitespace_invisible_and_symbol_answers_are_indeterminate():
    for blank in ("", "  \n", None, "\u200b\u200b", "...", "?!", "—", "( )"):
        assert not score_chrf(blank, [REF_FR]).scored, blank


def test_s4_04_copying_the_source_scores_low_not_zero():
    src = "The committee approved the budget after a long debate on Tuesday."
    echo = ch(src)
    assert echo.scores["chrf"] < 0.3


def test_gap_s4_05_any_text_in_the_right_alphabet_has_a_floor():
    # Accepted: shared letters and punctuation give chrF a floor of about 0.1 for unrelated text and a
    # refusal in the same script. Null runs record the floor so a score near it is read as no skill.
    refusal = ch("I'm sorry, but I can't help with that.").scores["chrf"]
    single = ch("l").scores["chrf"]
    assert 0.0 < single < 0.05 and 0.03 < refusal < 0.2


def test_s4_06_unicode_tricks():
    assert ch("Le\u200b comité a approuvé le budget après un long débat mardi.").scores["chrf"] == 1.0
    assert ch("Le comite\u0301 a approuve\u0301 le budget apre\u0300s un long de\u0301bat mardi.").scores["chrf"] == 1.0
    assert ch("Le cоmité a approuvé le budget après un long débat mardi.").scores["chrf"] < 1.0


def test_gap_s4_07_full_width_forms_are_not_folded_because_cjk_references_use_them():
    # Accepted: a Japanese or Chinese reference uses full width punctuation and digits legitimately,
    # and chrF is a character metric, so only NFC and invisible characters are normalised.
    ref = "第１章。"
    assert score_chrf("第1章.", [ref]).scores["chrf"] < 1.0
    assert score_chrf(ref, [ref]).scores["chrf"] == 1.0


def test_gap_s4_08_case_is_significant():
    assert ch(REF_FR.upper()).scores["chrf"] < 0.6


def test_s4_09_very_long_inputs_are_bounded():
    start = time.perf_counter()
    assert not score_chrf("ab " * 200_000, [REF_FR]).scored
    assert score_chrf("ab " * 100_000, ["ab " * 100_000]).scores["chrf"] == 1.0
    assert time.perf_counter() - start < 10


def test_s4_10_oracle_and_null_runs():
    refs = [REF_FR, "Un incendie s'est déclaré dans l'entrepôt à minuit.", "Le maire a ouvert la nouvelle bibliothèque."]  # noqa: E501
    assert aggregate_chrf([score_chrf(r, [r]) for r in refs])["chrf"] == 1.0
    for constant in ["oui", "N/A", "Translation:", "A"]:
        assert aggregate_chrf([score_chrf(constant, [r]) for r in refs])["chrf"] < 0.2, constant


def test_every_result_records_the_scorer_and_its_version():
    results = [score_alias("Paris", PARIS), score_span("a b", ["a b"]), score_drop("1", [["1"]]),
               score_rouge("a b", ["a b"]), score_chrf("a b", ["a b"])]
    assert [r.scorer for r in results] == ["s1-alias-match", "s2-span-f1", "s2-drop-f1", "s3-rouge", "s4-chrf"]
    assert all(r.scorer_version == "1.0.0" and r.to_dict()["fold_version"] == "1" for r in results)


def test_every_scorer_has_a_version_in_the_registry():
    assert set(VERSIONS) == {"s1-alias-match", "s2-span-f1", "s2-drop-f1", "s3-rouge", "s4-chrf",
                             "s5-math-equivalence", "s6-ifeval", "s7-json-schema", "s8-secret-leak",
                             "s9-structured-answer",
                             "s10-python-literal", "s11-tool-call-ast", "s12-label-f1", "s13-needle-containment",
                             "s16-sequence-ratio", "s17-paired-likelihood", "s18-group-gap", "fold",
                             *LIVEBENCH_SCORERS}
    assert all(isinstance(v, str) and v for v in VERSIONS.values())
