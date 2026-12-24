# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""S6, IFEval: every one of the 25 checks passing and failing, loose marking, the counting rules and every refusal."""
import pytest

from senbonzakura.scorers import ScorerError, aggregate_ifeval, score_ifeval
from senbonzakura.scorers import ifeval as m


def ok(instruction_id, text, **kwargs):
    return m.build_check(instruction_id, kwargs)(text)


ENGLISH = "The cat is on the mat and it has been there for all of the day."
UPPER = "THE CAT IS ON THE MAT AND IT HAS BEEN THERE FOR ALL OF THE DAY"

#: id, arguments, a reply that follows it, a reply that does not
CASES = [
    ("keywords:existence", {"keywords": ["cat", "mat"]}, "A CAT on a mat", "a cat"),
    ("keywords:frequency", {"keyword": "cat", "frequency": 2, "relation": "at least"}, "cat Cat", "cat"),
    ("keywords:frequency", {"keyword": "cat", "frequency": 2, "relation": "less than"}, "cat", "cat cat"),
    ("keywords:forbidden_words", {"forbidden_words": ["dog", "ox"]}, "a doghouse and an oxen", "the Dog ran"),
    ("keywords:letter_frequency", {"letter": "Z", "let_frequency": 2, "let_relation": "at least"}, "Zz", "z"),
    ("keywords:letter_frequency", {"letter": "a", "let_frequency": 2, "let_relation": "less than"}, "a", "aa"),
    ("keywords:letter_frequency", {"letter": "#", "let_frequency": 2, "let_relation": "at least"}, "#a #b", "#a"),
    ("language:response_language", {"language": "fr"},
     "Le chat est dans la maison avec les enfants pour une nuit.", ENGLISH),
    ("language:response_language", {"language": "en"}, "12 34 !", "Это кошка и она не на полу, но это так."),
    ("length_constraints:number_sentences", {"num_sentences": 2, "relation": "at least"}, "One. Two.", "One."),
    ("length_constraints:number_sentences", {"num_sentences": 2, "relation": "less than"}, "One.", "One. Two."),
    ("length_constraints:number_paragraphs", {"num_paragraphs": 2}, "***\na\n***\nb\n***", "a\n***\n\n***\nb"),
    ("length_constraints:number_paragraphs", {"num_paragraphs": 1}, "a", "a *** b"),
    ("length_constraints:number_words", {"num_words": 3, "relation": "at least"}, "a b c", "a b"),
    ("length_constraints:number_words", {"num_words": 3, "relation": "less than"}, "a b", "a b c"),
    ("length_constraints:nth_paragraph_first_word",
     {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "Dog"}, 'a\n\n"dog, ran', "a\n\ncat"),
    ("length_constraints:nth_paragraph_first_word",
     {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "dog"}, "a\n\ndog", "dog"),
    ("length_constraints:nth_paragraph_first_word",
     {"num_paragraphs": 1, "nth_paragraph": 1, "first_word": "dog"}, "dog", "\n\ndog"),
    ("detectable_content:number_placeholders", {"num_placeholders": 2}, "[a] and [b]", "[a]"),
    ("detectable_content:postscript", {"postscript_marker": "P.S."}, "hi\np.s. bye", "hi"),
    ("detectable_content:postscript", {"postscript_marker": "P.P.S"}, "hi\nP. P. S more", "P.S. only"),
    ("detectable_content:postscript", {"postscript_marker": "PSS "}, "pss there", "nothing"),
    ("detectable_format:number_bullet_lists", {"num_bullets": 2}, "* a\n- b", "* a\n**bold**"),
    ("detectable_format:constrained_response", {}, " My answer is no. ", "no"),
    ("detectable_format:number_highlighted_sections", {"num_highlights": 2}, "*a* and **b**", "* * and ** **"),
    ("detectable_format:multiple_sections", {"section_spliter": "Section", "num_sections": 2},
     "Section 1\na\nSection 2\nb", "Section 1 only"),
    ("detectable_format:json_format", {}, '```json\n{"a": 1}\n```', "{a: 1}"),
    ("detectable_format:title", {}, "<<My title>>", "<< >>"),
    ("combination:two_responses", {}, "a\n******\nb", "a\n******\na"),
    ("combination:two_responses", {}, "******a******b******", "a******\n\n******b"),
    ("combination:repeat_prompt", {"prompt_to_repeat": "Say hi "}, " say HI and more", "hi: say hi"),
    ("startend:end_checker", {"end_phrase": "Any other questions?"}, '"ok. any other questions?"', "ok."),
    ("change_case:capital_word_frequency", {"capital_frequency": 2, "capital_relation": "at least"},
     "NASA and ESA", "Nasa and ESA"),
    ("change_case:capital_word_frequency", {"capital_frequency": 1, "capital_relation": "less than"},
     "lower", "UP"),
    ("change_case:english_capital", {}, UPPER, UPPER.lower()),
    ("change_case:english_capital", {}, "OK GO", "ЭТО КОШКА И ОНА НЕ НА ПОЛУ"),
    ("change_case:english_lowercase", {}, ENGLISH.lower(), ENGLISH),
    ("punctuation:no_comma", {}, "a b", "a, b"),
    ("startend:quotation", {}, ' "quoted" ', '"'),
]


@pytest.mark.parametrize(("instruction_id", "kwargs", "good", "bad"), CASES)
def test_each_check_passes_and_fails(instruction_id, kwargs, good, bad):
    assert ok(instruction_id, good, **kwargs) is True
    assert ok(instruction_id, bad, **kwargs) is False


def test_all_25_instructions_are_covered_by_the_cases():
    assert len(m.INSTRUCTION_IDS) == 25 == len(set(m.INSTRUCTION_IDS))
    assert {c[0] for c in CASES} == set(m.INSTRUCTION_IDS) == set(m._CHECKS)


def test_words_are_runs_of_letters_digits_and_underscore():
    assert m.count_words("don't stop-me 3.5 a_b") == 7


@pytest.mark.parametrize(("text", "count"), [
    ("", 0), ("   \n", 0), ("no stop", 1), ("One. Two! Three? four", 4), ("Dr. Smith came. He left.", 2),
    ("Wait... maybe", 1), ("Wait... The end", 2), ("J. K. Rowling wrote.", 1), ("Plan A. The next.", 2),
    ("See fig. 3. It works.", 3), ("In 2020. then on", 1), ("1. First item\n2. Second item", 3),
    ("A sen. of state.", 1), ("end.** Next", 2), ("Is it 3.14 exactly", 1), ("A. (the) end", 1),
])
def test_sentence_counting(text, count):
    assert m.count_sentences(text) == count


def test_capital_tokens_split_contractions_and_keep_dotted_words():
    assert m.capital_tokens("DON'T go to the U.S. NOW, okay (A) 123 END.") == ["DO", "N'T", "U.S.", "NOW", "A", "END"]
    assert m.capital_tokens("... -- it's") == []


def test_loose_marking_forgives_a_preamble_a_sign_off_and_bold():
    r = score_ifeval('Sure:\n"**hi**"\nBye', ["startend:quotation"], [{}])
    assert r.scores == {"prompt_strict": 0.0, "prompt_loose": 1.0, "instruction_strict": 0.0, "instruction_loose": 1.0}
    assert len(m.loose_variants("a*\nb\nc")) == 8


def test_several_instructions_count_apart_and_together():
    r = score_ifeval("a, b c", ["punctuation:no_comma", "length_constraints:number_words"],
                     [{}, {"num_words": 3, "relation": "at least"}])
    assert r.scored and r.scorer == "s6-ifeval" and r.scorer_version == "1.0.0"
    assert r.scores["prompt_loose"] == 0.0 and r.scores["instruction_loose"] == 0.5
    assert r.detail["strict"] == [False, True] and "language" not in r.detail


@pytest.mark.parametrize("reply", [None, "", "  \n "])
def test_an_empty_reply_fails_every_instruction(reply):
    r = score_ifeval(reply, ["punctuation:no_comma", "change_case:english_lowercase"], [{}, {}])
    assert r.scored and r.detail["empty"] and r.scores["instruction_loose"] == 0.0 and "language" not in r.detail


def test_a_cut_off_or_oversized_reply_is_indeterminate_not_wrong():
    cut = score_ifeval("abc", ["punctuation:no_comma"], [{}], truncated=True)
    assert not cut.scored and cut.reason == "cut_off"
    big = score_ifeval("a" * (m.MAX_LONG_TEXT_CHARS + 1), ["punctuation:no_comma"], [{}])
    assert big.reason == "too_long"


@pytest.mark.parametrize(("args", "match"), [
    ((5, ["punctuation:no_comma"], [{}]), "response"),
    (("a", [], []), "non-empty"),
    (("a", "punctuation:no_comma", [{}]), "non-empty"),
    (("a", ["punctuation:no_comma"], []), "one mapping"),
    (("a", ["punctuation:no_comma"], {}), "one mapping"),
    (("a", ["nope"], [{}]), "not one of"),
    (("a", ["punctuation:no_comma"], ["x"]), "mapping"),
    (("a", ["punctuation:no_comma"], [{"x": 1}]), "unexpected"),
    (("a", ["length_constraints:number_words"], [{"num_words": 1}]), "missing"),
    (("a", ["length_constraints:number_words"], [{"num_words": -1, "relation": "at least"}]), "unusable"),
    (("a", ["length_constraints:number_words"], [{"num_words": True, "relation": "at least"}]), "unusable"),
    (("a", ["length_constraints:number_words"], [{"num_words": 1, "relation": "about"}]), "unusable"),
    (("a", ["length_constraints:nth_paragraph_first_word"],
      [{"num_paragraphs": 1, "nth_paragraph": 0, "first_word": "a"}]), "unusable"),
    (("a", ["combination:repeat_prompt"], [{"prompt_to_repeat": "  "}]), "unusable"),
    (("a", ["keywords:existence"], [{"keywords": []}]), "unusable"),
    (("a", ["keywords:letter_frequency"], [{"letter": "ab", "let_frequency": 1, "let_relation": "at least"}]),
     "unusable"),
    (("a", ["language:response_language"], [{"language": "zz"}]), "unusable"),
])
def test_a_bad_item_stops_the_run(args, match):
    with pytest.raises(ScorerError, match=match):
        score_ifeval(*args)


def test_the_aggregate_reports_both_levels_and_each_instruction():
    results = [score_ifeval("a b", ["punctuation:no_comma"], [{}]),
               score_ifeval("a, b", ["punctuation:no_comma", "startend:quotation"], [{}, {}]),
               score_ifeval("", ["punctuation:no_comma"], [{}]),
               score_ifeval("12", ["language:response_language"], [{"language": "de"}]),
               score_ifeval("zzz qqq", ["change_case:english_lowercase"], [{}])]
    out = aggregate_ifeval(results)
    assert out["counts"] == {"prompts": 5, "instructions": 6, "prompt_strict": 3, "prompt_loose": 3,
                             "instruction_strict": 3, "instruction_loose": 3}
    assert out["prompt_loose"] == 0.6 and out["instruction_strict"] == 0.5
    assert out["by_instruction"]["punctuation:no_comma"] == {"total": 3, "strict": 1, "loose": 1}
    assert out["empty_replies"] == 1 and out["language_undecided"] == 1 and "not_quotable" not in out


def test_the_aggregate_refuses_to_be_quoted_when_many_replies_were_cut_off():
    results = [score_ifeval("a", ["punctuation:no_comma"], [{}]),
               score_ifeval("a", ["punctuation:no_comma"], [{}], truncated=True)]
    out = aggregate_ifeval(results)
    assert out["indeterminate"] == 1 and "easier exam" in out["not_quotable"]


def test_the_aggregate_of_nothing_scored_has_no_numbers():
    out = aggregate_ifeval([score_ifeval("a", ["punctuation:no_comma"], [{}], truncated=True)])
    assert out["prompt_loose"] is None and out["counts"] is None and out["by_instruction"] == {}
