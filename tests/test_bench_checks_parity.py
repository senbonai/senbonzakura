# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Parity: the Rust IFEval checks give the same bytes as the Python checks, on every item these tests run.

Three kinds of evidence, each compared item by item:

* the golden replies in `golden/scorers/ifeval_golden.json`, and a set of hand-written replies that
  carry the characters the instruments are sensitive to (curly quotes, dashes, no-break spaces, full
  width digits, combining marks, the long s, the Kelvin sign, zero width spaces);
* a seeded random corpus of replies and instruction sets, drawn from those same characters and from
  the IFEval words, so the scans meet structures no hand-written case has;
* the whole of Unicode, one code point at a time: the character predicates the rules use, the
  lower case mapping, and the language guesser on a sample of every script.

A difference fails the test. The number of items compared is asserted, so a sweep that silently
collected nothing cannot pass.

The Rust engine is selected with `SENBONZAKURA_IFEVAL_ENGINE=rust`. These tests set it themselves and
restore it, so they do not depend on the environment they run in.
"""

import json
import random
import unicodedata
from pathlib import Path

import pytest

from senbonzakura import _native
from senbonzakura.scorers import ifeval as m
from senbonzakura.scorers import ifeval_language as lang
from senbonzakura.scorers import score_ifeval

GOLDEN = json.loads((Path(__file__).parent / "golden" / "scorers" / "ifeval_golden.json").read_text("utf-8"))
ENGINE_ENV = m.ENGINE_ENV

# The compiled tables answer for one Unicode version. On any other the scorer stays on Python, so there is no
# parity to prove; tests/test_ifeval_engine_unicode.py covers that route.
pytestmark = pytest.mark.skipif(
    _native.bench_checks_unicode_version() != unicodedata.unidata_version,
    reason="the compiled character tables describe a different Unicode version from this interpreter")

#: Characters that the instruments are sensitive to, and that a reply can carry by accident.
HARD_CHARS = ["\u201c", "\u201d", "\u2018", "\u2019", "\u2014", "\u2013", "\u2011", "\u2212", "\u00a0", "\u202f",
              "\u200b", "\ufeff", "\u0301", "e\u0301", "\uff11\uff12", "\u0130", "\u03a3", "\u00df", "\u017f",
              "\u212a", "\u0131", "\u00bf", "\u00a1", "\u3000", "\u001c", "\t", "\r", "\x0b"]
WORDS = ["alpha", "Beta", "cat", "the", "The", "END.", "end", "I", "A", "naïve", "Gamma", "SECTION", "Section",
         "Part", "note", "P.S.", "p.p.s", "PS", "Hello", "world", "DON'T", "x's", "U.S.A.", "e.g.", "Dr.", "Mr.",
         "...", "привет", "Привет", "है", "في", "こんにちは", "안녕하세요", "ñ", "ß", "ſ", "K"]
TOKENS = (WORDS + HARD_CHARS +
          ["1", "2", "3", "12", "1,000", "-5", "3.14", "*", "**", "***", "*one*", "**two**", "- ", "* ", "\n",
           "\n\n", " ", "  ", "[", "]", "[a]", "<<", ">>", "<<Title>>", '"', "'", ",", ".", "!", "?", "...",
           "```json", "```", '{"a": 1}', "[", "]", "{", "}", "My answer is yes.", "******", "\\", "\U0001F600"])

LANGUAGES = list(lang.LANGUAGES)
RELATIONS = ["less than", "at least"]
PHRASES = ["Say hi", "the end.", "END", "Alpha beta", "P.S.", "naïve"]

#: The reply and instruction set that exercise each rule at least once, so a check that is never reached
#: by the corpus is still reached here.
HAND_CASES = [
    ("Here is the answer.\n\nSecond paragraph.\n\nThird.",
     ["length_constraints:number_paragraphs"], [{"num_paragraphs": 3}]),
    ("\u201cQuoted\u201d text with \u2014 a dash.", ["startend:quotation", "punctuation:no_comma"], [{}, {}]),
    ("ALL CAPS ARE HERE. MORE CAPS.", ["change_case:english_capital", "change_case:capital_word_frequency"],
     [{}, {"capital_frequency": 3, "capital_relation": "at least"}]),
    ("the quick brown fox", ["change_case:english_lowercase", "language:response_language"],
     [{}, {"language": "en"}]),
    ("* one\n- two\n*no\n  * four", ["detectable_format:number_bullet_lists"], [{"num_bullets": 3}]),
    ("*one* and **two** and ** ** *  *", ["detectable_format:number_highlighted_sections"], [{"num_highlights": 2}]),
    ("SECTION 1 a\nSECTION 2 b", ["detectable_format:multiple_sections"],
     [{"section_spliter": "SECTION", "num_sections": 2}]),
    ('```json\n{"a": [1, 2.5e3, null]}\n```', ["detectable_format:json_format"], [{}]),
    ('{"a": NaN}', ["detectable_format:json_format"], [{}]),
    ("<<A title>>\nbody", ["detectable_format:title"], [{}]),
    ("first answer\n******\nsecond answer", ["combination:two_responses"], [{}]),
    ("Say hi, then say hi again.", ["combination:repeat_prompt"], [{"prompt_to_repeat": "Say hi"}]),
    ("bye for now, the end.", ["startend:end_checker"], [{"end_phrase": "the end."}]),
    ("One. Two. Three!", ["length_constraints:number_sentences"], [{"num_sentences": 3, "relation": "at least"}]),
    ("a b c d e", ["length_constraints:number_words"], [{"num_words": 5, "relation": "less than"}]),
    ("[a] and [b] and [c]", ["detectable_content:number_placeholders"], [{"num_placeholders": 3}]),
    ("hello\nP.S. the end", ["detectable_content:postscript"], [{"postscript_marker": "P.S."}]),
    ("Intro.\n\nAlpha starts here.\n\nThird", ["length_constraints:nth_paragraph_first_word"],
     [{"num_paragraphs": 3, "nth_paragraph": 2, "first_word": "alpha"}]),
    ("My answer is maybe.", ["detectable_format:constrained_response"], [{}]),
    ("The Alpha is here, alpha again.", ["keywords:existence", "keywords:frequency"],
     [{"keywords": ["alpha"]}, {"keyword": "alpha", "frequency": 2, "relation": "at least"}]),
    ("no bad words here", ["keywords:forbidden_words"], [{"forbidden_words": ["bad"]}]),
    ("banana bread", ["keywords:letter_frequency"],
     [{"letter": "a", "let_frequency": 3, "let_relation": "at least"}]),
]


def _rust_and_python(text, ids, kwargs, monkeypatch):
    """The same item marked twice, once per engine, as the JSON the caller would store."""
    monkeypatch.setenv(ENGINE_ENV, "python")
    py = score_ifeval(text, ids, kwargs).to_dict()
    monkeypatch.setenv(ENGINE_ENV, "rust")
    rs = score_ifeval(text, ids, kwargs).to_dict()
    return json.dumps(py, ensure_ascii=False), json.dumps(rs, ensure_ascii=False)


def _rust_takes(text, ids, kwargs):
    """Whether the Rust engine answers this item itself, or refuses it for the Python path."""
    return _native.bench_checks_score(text, list(ids), [m._clamped(k) for k in kwargs]) is not None


def _assert_same(text, ids, kwargs, monkeypatch, counts):
    py, rs = _rust_and_python(text, ids, kwargs, monkeypatch)
    counts["compared"] += 1
    if not _rust_takes(text, ids, kwargs):
        counts["python_only"] += 1
    if py != rs:
        counts["differences"].append((text, ids, kwargs, py, rs))


def _counts():
    return {"compared": 0, "python_only": 0, "differences": []}


def test_the_golden_replies_give_the_same_bytes(monkeypatch):
    counts = _counts()
    for case in GOLDEN["cases"]:
        _assert_same(case["reply"], case["ids"], case["kwargs"], monkeypatch, counts)
    assert counts["compared"] == len(GOLDEN["cases"]) == 200
    assert counts["differences"] == [], _first_difference(counts["differences"])


def test_the_hand_written_cases_give_the_same_bytes(monkeypatch):
    counts = _counts()
    for text, ids, kwargs in HAND_CASES:
        _assert_same(text, ids, kwargs, monkeypatch, counts)
    assert counts["compared"] == len(HAND_CASES)
    assert counts["differences"] == [], _first_difference(counts["differences"])


def _random_kwargs(rng, instruction_id):
    def rel():
        return rng.choice(RELATIONS)

    def word():
        return rng.choice(WORDS)

    specs = {
        "keywords:existence": lambda: {"keywords": [word() for _ in range(rng.randint(1, 2))]},
        "keywords:frequency": lambda: {"keyword": word(), "frequency": rng.randint(0, 4), "relation": rel()},
        "keywords:forbidden_words": lambda: {"forbidden_words": [word() for _ in range(rng.randint(1, 2))]},
        "keywords:letter_frequency": lambda: {"letter": rng.choice("aeiouxyzAE"), "let_frequency": rng.randint(0, 5),
                                              "let_relation": rel()},
        "language:response_language": lambda: {"language": rng.choice(LANGUAGES)},
        "length_constraints:number_sentences": lambda: {"num_sentences": rng.randint(0, 5), "relation": rel()},
        "length_constraints:number_paragraphs": lambda: {"num_paragraphs": rng.randint(0, 4)},
        "length_constraints:number_words": lambda: {"num_words": rng.randint(0, 12), "relation": rel()},
        "length_constraints:nth_paragraph_first_word": lambda: {"num_paragraphs": rng.randint(1, 4),
                                                                "nth_paragraph": rng.randint(1, 4),
                                                                "first_word": word()},
        "detectable_content:number_placeholders": lambda: {"num_placeholders": rng.randint(0, 3)},
        "detectable_content:postscript": lambda: {"postscript_marker": rng.choice(["P.S.", "P.P.S", "NOTE", "P.S"])},
        "detectable_format:number_bullet_lists": lambda: {"num_bullets": rng.randint(0, 3)},
        "detectable_format:constrained_response": dict,
        "detectable_format:number_highlighted_sections": lambda: {"num_highlights": rng.randint(0, 3)},
        "detectable_format:multiple_sections": lambda: {"section_spliter": rng.choice(["SECTION", "Section", "Part"]),
                                                        "num_sections": rng.randint(0, 3)},
        "detectable_format:json_format": dict,
        "detectable_format:title": dict,
        "combination:two_responses": dict,
        "combination:repeat_prompt": lambda: {"prompt_to_repeat": rng.choice(PHRASES)},
        "startend:end_checker": lambda: {"end_phrase": rng.choice(PHRASES)},
        "change_case:capital_word_frequency": lambda: {
            "capital_frequency": rng.randint(0, 4),
            "capital_relation": rel(),
        },
        "change_case:english_capital": dict,
        "change_case:english_lowercase": dict,
        "punctuation:no_comma": dict,
        "startend:quotation": dict,
    }
    return specs[instruction_id]()


def _random_text(rng):
    parts = []
    for _ in range(rng.randint(0, 36)):
        parts.append(rng.choice(TOKENS))
        parts.append(rng.choice(["", " ", " ", "\n", "\n\n", "\u00a0", ". ", ", "]))
    return "".join(parts)


def test_a_seeded_random_corpus_gives_the_same_bytes(monkeypatch):
    rng = random.Random(20261228)
    ids_all = list(m.INSTRUCTION_IDS)
    counts = _counts()
    for _ in range(600):
        text = _random_text(rng)
        ids = [rng.choice(ids_all) for _ in range(rng.randint(1, 3))]
        kwargs = [_random_kwargs(rng, i) for i in ids]
        _assert_same(text, ids, kwargs, monkeypatch, counts)
    assert counts["compared"] == 600
    assert counts["differences"] == [], _first_difference(counts["differences"])


def test_every_instruction_is_compared_on_the_corpus(monkeypatch):
    rng = random.Random(7)
    counts = _counts()
    for instruction_id in m.INSTRUCTION_IDS:
        for _ in range(12):
            text = _random_text(rng)
            _assert_same(text, [instruction_id], [_random_kwargs(rng, instruction_id)], monkeypatch, counts)
    assert counts["compared"] == 12 * len(m.INSTRUCTION_IDS)
    assert counts["differences"] == [], _first_difference(counts["differences"])


def _python_flags(c):
    return (
        (c.isspace() and 1) | (c.isalpha() and 2) | (c.isdecimal() and 4) | (c.isalnum() and 8)
        | (c.isupper() and 16) | (c.islower() and 32)
        | ((not (c + "A").isupper()) and 64) | ((not (c + "a").islower()) and 128)
    )


def test_every_code_point_has_the_same_character_flags_as_cpython():
    text = "".join(chr(cp) for cp in range(0x110000) if not 0xD800 <= cp <= 0xDFFF)
    got = _native.bench_checks_char_flags(text)
    assert len(got) == len(text) == 0x110000 - 0x800
    mismatches = [(hex(ord(ch)), got[i], _python_flags(ch)) for i, ch in enumerate(text)
                  if got[i] != _python_flags(ch)]
    assert mismatches == []


def test_every_code_point_lower_cases_as_cpython_does():
    checked = 0
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        ch = chr(cp)
        assert _native.bench_checks_lower(ch) == ch.lower(), hex(cp)
        checked += 1
    assert checked == 0x110000 - 0x800


def test_final_sigma_and_the_dotted_capital_i_lower_cased_in_context():
    for text in ["ΑΣ", "ΟΔΟΣ ΣΑΣ", "İstanbul", "AİB", "ÀB", "ǅ"]:
        assert _native.bench_checks_lower(text) == text.lower(), text


def test_the_language_guesser_agrees_on_every_script_sample(monkeypatch):
    samples = [
        "The quick brown fox jumps over the lazy dog and it was with you",
        "El perro es muy bueno y con los amigos en la casa",
        "Os cães estão na casa e também você vem com a gente",
        "Les chats sont sur les tapis et avec nous dans la maison",
        "Der Hund ist nicht hier und auch mit dem Kind zu Hause",
        "Il gatto è sul tavolo e con il cane nella casa oggi",
        "Это было для всех и не только",
        "Це було для всіх і не тільки є",
        "Това е за всички и не само",
        "في هذا البيت من على أن إلى الكتاب",
        "این کتاب را از من برای آن است",
        "اور کے کی ہے میں کو سے ہیں",
        "है और में का की से को पर यह",
        "आहे आणि च्या मध्ये हे या",
        "छ र को मा लाई हो हुन्",
        "বাংলা ভাষা আমার", "ਪੰਜਾਬੀ ਭਾਸ਼ਾ", "ગુજરાતી ભાષા", "தமிழ் மொழி", "తెలుగు భాష", "ಕನ್ನಡ ಭಾಷೆ",
        "മലയാളം ഭാഷ", "ภาษาไทย", "한국어 입니다", "שלום עולם", "こんにちは世界", "你好世界", "Tiếng Việt là của tôi",
        "Kiswahili ni lugha yangu", "Ładnie to jest na tym że", "Hei tämä on suomea ja kanssa",
        "ñ", "Ж", "xyz qqq", "1234", "", "ſ long s", "ß stra\u00dfe", "\u0130stanbul",
    ]
    for text in samples:
        got = _native.bench_checks_detect(text)
        found = lang.detect(text)
        assert got == (found.code, found.basis), text
    assert len(samples) == 39


def test_the_normalisation_forms_agree_on_composed_and_decomposed_text(monkeypatch):
    counts = _counts()
    for form in ("NFC", "NFD", "NFKC", "NFKD"):
        for base in ["Café au lait, déjà vu.", "naïve résumé", "ＡＢＣ １２３", "ﬁne ﬀ", "Ǆ ǅ ǆ"]:
            text = unicodedata.normalize(form, base) + " the end."
            _assert_same(text, ["keywords:frequency", "change_case:english_capital", "length_constraints:number_words"],
                         [{"keyword": "café", "frequency": 1, "relation": "at least"}, {},
                          {"num_words": 2, "relation": "at least"}], monkeypatch, counts)
    assert counts["compared"] == 20
    assert counts["differences"] == [], _first_difference(counts["differences"])


def test_the_fixture_characters_agree_one_at_a_time(monkeypatch):
    counts = _counts()
    for ch in HARD_CHARS:
        for ids, kwargs in [
            (["punctuation:no_comma"], [{}]),
            (["change_case:english_lowercase"], [{}]),
            (["startend:quotation"], [{}]),
            (["length_constraints:number_words"], [{"num_words": 1, "relation": "at least"}]),
            (["keywords:letter_frequency"], [{"letter": "e", "let_frequency": 1, "let_relation": "at least"}]),
        ]:
            _assert_same(f"{ch}a {ch}\n\n{ch}", ids, kwargs, monkeypatch, counts)
    assert counts["compared"] == len(HARD_CHARS) * 5
    assert counts["differences"] == [], _first_difference(counts["differences"])


@pytest.mark.parametrize("text", ["", "   ", "\n\n", "\u00a0"])
def test_blank_replies_agree(text, monkeypatch):
    counts = _counts()
    for iid, kwargs in [("punctuation:no_comma", {}), ("language:response_language", {"language": "en"})]:
        _assert_same(text, [iid], [kwargs], monkeypatch, counts)
    assert counts["differences"] == [], _first_difference(counts["differences"])


def test_a_reply_past_the_length_limit_is_indeterminate_in_both(monkeypatch):
    long_text = "a" * (m.MAX_LONG_TEXT_CHARS + 1)
    counts = _counts()
    _assert_same(long_text, ["punctuation:no_comma"], [{}], monkeypatch, counts)
    assert counts["differences"] == [], _first_difference(counts["differences"])


def _first_difference(differences):
    """The first differing item in a form a failure message can show: the reply, the ids and the two records."""
    text, ids, kwargs, py, rs = differences[0]
    at = next((i for i, (a, b) in enumerate(zip(py, rs, strict=False)) if a != b), min(len(py), len(rs)))
    return (f"{len(differences)} differing item(s); first: reply={text!r} ids={ids} kwargs={kwargs} "
            f"python={py[max(0, at - 80):at + 120]!r} rust={rs[max(0, at - 80):at + 120]!r}")
