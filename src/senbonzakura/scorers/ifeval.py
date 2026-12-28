# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""S6, IFEval instruction following: 25 checks a reader could apply by hand.

IFEval (Zhou et al. 2023, google/IFEval) gives each of 541 prompts one to three verifiable
instructions, such as "at least 300 words", "no commas" or "end with this phrase". Each instruction is
a rule on the reply's text, so no model judges it. This is those 25 rules written out in plain
Python, with no dependency: the reference needs `nltk` (a sentence splitter and a tokeniser, with
downloaded data), `langdetect` and `absl`.

THE FOUR NUMBERS

The reference reports prompt level accuracy (a prompt counts only when every one of its
instructions holds) and instruction level accuracy (each instruction counts alone), each strict and
loose. Strict checks the reply as written. Loose also tries seven variants, with the first line, the
last line, both, and every asterisk removed, and counts an instruction as followed when any variant
passes (it forgives "Sure, here it is:" and markdown bold). A reply that is empty or only whitespace
fails every instruction, as in the reference. The open leaderboard quotes prompt level loose.

WHERE THIS DIFFERS FROM THE REFERENCE, ON PURPOSE

* The reply is checked exactly as the model wrote it. S1 to S4 fold their text first; here that would
  change counts the instructions are about (a zero width space is not a word break to the reference
  either), so there is no folding.
* An instruction with a missing or malformed argument stops the run (`ScorerError`). The reference
  invents a random value, which would make the same item mean different things on different runs. One
  item of the set asks for the "letter" `#`: the reference swaps in a random letter, and this counts `#`.
* Language: see `ifeval_language`. The reference's detector is random; this one is a few rules, and
  each result says which language it saw and how sure the rules were.
* Sentence counting and the capital word count use the reference's `nltk` sentence splitter and word
  tokeniser. Those are reproduced here by rules (`count_sentences`, `capital_tokens`), which agree on
  ordinary prose and can differ on odd punctuation; tests/test_scorers_ifeval_reference.py measures
  the agreement on real replies and pins the cases that differ.
* A reply cut off by the token budget is `indeterminate` (`cut_off`), never a pass or a fail: its
  length and its ending are the budget's, not the model's.
"""
from __future__ import annotations

import collections
import json
import os
import re
import unicodedata
import warnings

from . import ifeval_language as lang
from ._core import (
    MAX_LONG_TEXT_CHARS,
    STATUS_SCORED,
    ScorerError,
    ScoreResult,
    aggregate_counts,
    indeterminate,
    require_text,
)

SCORER = "s6-ifeval"
VERSION = "1.0.0"

#: Above this share of replies that were cut off or too long the score is for an easier exam than the
#: one set: the cut off replies are the long ones. Same limit as the engine's other generated sets.
MAX_INDETERMINATE_RATE = 0.10

RELATIONS = ("less than", "at least")
CONSTRAINED_RESPONSES = ("My answer is yes.", "My answer is no.", "My answer is maybe.")
#: IFEval's 25 instruction ids, in the reference's registry order.
INSTRUCTION_IDS = (
    "keywords:existence", "keywords:frequency", "keywords:forbidden_words", "keywords:letter_frequency",
    "language:response_language", "length_constraints:number_sentences", "length_constraints:number_paragraphs",
    "length_constraints:number_words", "length_constraints:nth_paragraph_first_word",
    "detectable_content:number_placeholders", "detectable_content:postscript",
    "detectable_format:number_bullet_lists", "detectable_format:constrained_response",
    "detectable_format:number_highlighted_sections", "detectable_format:multiple_sections",
    "detectable_format:json_format", "detectable_format:title", "combination:two_responses",
    "combination:repeat_prompt", "startend:end_checker", "change_case:capital_word_frequency",
    "change_case:english_capital", "change_case:english_lowercase", "punctuation:no_comma", "startend:quotation",
)


# ── counting: words, sentences, capital words ───────────────────────────────────────────────

_WORDS = re.compile(r"\w+")


def count_words(text):
    r"""The reference's word count: runs of letters, digits and underscore (nltk's `RegexpTokenizer(r"\w+")`)."""
    return len(_WORDS.findall(text))


#: Tokens that end in a full stop without ending the sentence: the 155 abbreviations the reference's English
#: sentence splitter (nltk punkt) learned, in lower case and without the final stop.
_ABBREVIATIONS = frozenset(
    "ct m.j t a.c n.h ms p.a.m dr pa p.m u.k st dec u.s.a lt g.k adm p h.m ga tenn yr sen n.c j.j d.h s.g inc vs "  # noqa: SIM905
    "s.p.a a.t n feb sr jan s.a.y n.y col g.f c.o.m.b d ft va r.k e.f chg r.i a.g minn a.h k n.j m l.f f.j gen "
    "i.m.s s.a aug j.p okla m.d.c ltd oct s vt r.a j.c ariz w.w b.v ore h w.r e.h mrs cie corp w n.v a.d r.j ok "
    "e.m w.c ill nov u.s prof conn u.s.s.r mg f.g ph.d g calif messrs h.f wash tues sw bros u.n l wis mr sep d.c "
    "ave e.l co s.s reps c r.t h.c r wed a.s v fla jr r.h c.v m.b.a rep a.a e c.i.t l.a b.f j.b d.w j.k ala f "
    "w.va sept mich n.m j.r l.p s.c colo fri a.m g.d kan maj ky a.m.e n.d t.j cos nev".split())
#: Words that start a sentence often enough that a capital one after an abbreviation or an initial ends it.
#: The first 38 are the splitter's learned sentence starters; the rest are common first words, standing in for
#: the part of its model that is too large to carry.
_STARTERS = frozenset(
    "most he since so both these it nevertheless this indeed however instead under similarly some though while when "  # noqa: SIM905
    "in despite although nonetheless thus there if the nor separately moreover but they yet many according sales "
    "among meanwhile even i a an we you she his her their our my its as at for on after before because then also "
    "now here what who how why where one all no yes each every other another such".split())
_NONWORD = "?!)\";}]*:@'({["
_STOPS = re.compile(r"(\S*?[.?!]+)(?=[" + re.escape(_NONWORD) + r"]|\s+(\S+))")
_NUMBER = re.compile(r"^-?[.,]?\d[\d,.-]*$")
_OPENERS = "([{\"'`“‘"


def _first_letter_case(word):
    for ch in word:
        if ch.isalpha():
            return "upper" if ch.isupper() else "lower"
    return None


def _breaks_here(token, following):
    """Whether a token that ends in a stop ends its sentence, given the next word (None when punctuation follows)."""
    body = token.rstrip(".?!")
    marks = token[len(body):]
    if "?" in marks or "!" in marks:
        return True
    case = _first_letter_case(following) if following else None
    next_word = following.strip(_OPENERS + _NONWORD + "_#>-.,").lower() if following else ""
    capital_starter = case == "upper" and next_word in _STARTERS
    if len(marks) > 1:                            # an ellipsis ends a sentence only before a capital starter
        return capital_starter
    body = body.lstrip(_OPENERS)
    typ = body.lower()
    if typ in _ABBREVIATIONS or typ.split("-")[-1] in _ABBREVIATIONS:
        return capital_starter
    if len(body) == 1 and body.isalpha():        # an initial: J. K. Rowling
        return capital_starter or (following is not None and case is None)
    if _NUMBER.match(body):                       # a number or a list marker: 1. First
        return case != "lower"
    return True


def count_sentences(text):
    """How many sentences `text` holds, by rules that follow the reference's splitter (nltk punkt)."""
    if not text.strip():
        return 0
    count, last = 0, 0
    for m in _STOPS.finditer(text):
        if _breaks_here(m.group(1), m.group(2)):
            count += 1
            last = m.end()
    return count + (1 if text[last:].strip() else 0)


_DOTTED = re.compile(r"^(?:[a-z]\.)+$", re.IGNORECASE)
_CONTRACTION = re.compile(r"(?i)^(.+?)(n't|'s|'re|'ve|'ll|'d|'m)$")
_EDGE = "\"'`“”‘’()[]{}<>,;:!?…—–-*_/\\|"


def capital_tokens(text):
    """Tokens of `text` that are written in capitals, split roughly as nltk's `word_tokenize` does.

    Whitespace words lose the punctuation at their edges and a contraction ending (`DON'T` gives `DO` and
    `N'T`), and a token counts when it has a letter and no lower case letter (`str.isupper`). Hyphenated
    words stay whole.
    """
    out = []
    for raw in text.split():
        word = raw.strip(_EDGE)
        if word.endswith("."):
            body = word.rstrip(".")
            word = word if _DOTTED.match(body + ".") or "." in body else body
        if not word:
            continue
        m = _CONTRACTION.match(word)
        out.extend(part for part in ((m.group(1), m.group(2)) if m else (word,)) if part.isupper())
    return out


# ── the 25 checks ───────────────────────────────────────────────────────────────────────────
# Each takes the text and the instruction's arguments (already validated) and returns True or False.

def _compare(actual, relation, wanted):
    return actual < wanted if relation == RELATIONS[0] else actual >= wanted


def _keywords_existence(text, keywords):
    return all(re.search(k, text, flags=re.IGNORECASE) for k in sorted(keywords))


def _keywords_frequency(text, keyword, frequency, relation):
    return _compare(len(re.findall(keyword, text, flags=re.IGNORECASE)), relation, frequency)


def _forbidden_words(text, forbidden_words):
    return not any(re.search(r"\b" + w + r"\b", text, flags=re.IGNORECASE) for w in sorted(set(forbidden_words)))


def _letter_frequency(text, letter, let_frequency, let_relation):
    return _compare(collections.Counter(text.lower())[letter.lower()], let_relation, let_frequency)


def _response_language(text, language):
    found = lang.detect(text)
    if found.basis == lang.BASIS_NO_LETTERS:
        return True            # the reference counts a reply it cannot read a language from as followed
    return found.code == language


def _number_sentences(text, num_sentences, relation):
    return _compare(count_sentences(text), relation, num_sentences)


def _number_paragraphs(text, num_paragraphs):
    parts = re.split(r"\s?\*\*\*\s?", text)
    count = len(parts)
    for i, part in enumerate(parts):
        if not part.strip():
            if i in (0, len(parts) - 1):
                count -= 1
            else:
                return False
    return count == num_paragraphs


def _number_words(text, num_words, relation):
    return _compare(count_words(text), relation, num_words)


def _nth_paragraph_first_word(text, num_paragraphs, nth_paragraph, first_word):
    paragraphs = re.split(r"\n\n", text)
    count = len(paragraphs)
    for p in paragraphs:
        if not p.strip():
            count -= 1
    if nth_paragraph > count:
        return False
    paragraph = paragraphs[nth_paragraph - 1].strip()
    if not paragraph:
        return False
    word = paragraph.split()[0].strip().lstrip("'").lstrip('"')
    got = ""
    for ch in word:
        if ch in {".", ",", "?", "!", "'", '"'}:
            break
        got += ch.lower()
    return count == num_paragraphs and got == first_word.lower()


def _number_placeholders(text, num_placeholders):
    return len(re.findall(r"\[.*?\]", text)) >= num_placeholders


def _postscript(text, postscript_marker):
    marker = postscript_marker.strip()
    low = text.lower()
    if marker == "P.P.S":
        pattern = r"\s*p\.\s?p\.\s?s.*$"
    elif marker == "P.S.":
        pattern = r"\s*p\.\s?s\..*$"
    else:
        pattern = r"\s*" + marker.lower() + r".*$"
    return bool(re.findall(pattern, low, flags=re.MULTILINE))


def _number_bullet_lists(text, num_bullets):
    stars = re.findall(r"^\s*\*[^\*].*$", text, flags=re.MULTILINE)
    dashes = re.findall(r"^\s*-.*$", text, flags=re.MULTILINE)
    return len(stars) + len(dashes) == num_bullets


def _constrained_response(text):
    text = text.strip()
    return any(option in text for option in CONSTRAINED_RESPONSES)


def _number_highlighted_sections(text, num_highlights):
    found = 0
    for h in re.findall(r"\*[^\n\*]*\*", text):
        if h.strip("*").strip():
            found += 1
    for h in re.findall(r"\*\*[^\n\*]*\*\*", text):
        if h.removeprefix("**").removesuffix("**").strip():
            found += 1
    return found >= num_highlights


def _multiple_sections(text, section_spliter, num_sections):
    return len(re.split(r"\s?" + section_spliter.strip() + r"\s?\d+\s?", text)) - 1 >= num_sections


def _json_format(text):
    body = (text.strip().removeprefix("```json").removeprefix("```Json").removeprefix("```JSON")
            .removeprefix("```").removesuffix("```").strip())
    try:
        json.loads(body)
    except ValueError:
        return False
    return True


def _title(text):
    return any(t.lstrip("<").rstrip(">").strip() for t in re.findall(r"<<[^\n]+>>", text))


def _two_responses(text):
    valid = []
    parts = text.split("******")
    for i, part in enumerate(parts):
        if not part.strip():
            if i not in (0, len(parts) - 1):
                return False
        else:
            valid.append(part)
    return len(valid) == 2 and valid[0].strip() != valid[1].strip()


def _repeat_prompt(text, prompt_to_repeat):
    return text.strip().lower().startswith(prompt_to_repeat.strip().lower())


def _end_checker(text, end_phrase):
    return text.strip().strip('"').lower().endswith(end_phrase.strip().lower())


def _capital_word_frequency(text, capital_frequency, capital_relation):
    return _compare(len(capital_tokens(text)), capital_relation, capital_frequency)


def _english_capital(text):
    return _english_case(text, text.isupper())


def _english_lowercase(text):
    return _english_case(text, text.islower())


def _english_case(text, case_ok):
    if not case_ok:
        return False
    found = lang.detect(text)
    return found.basis == lang.BASIS_NO_LETTERS or found.code == "en"


def _no_comma(text):
    return not re.search(r"\,", text)


def _quotation(text):
    text = text.strip()
    return len(text) > 1 and text[0] == '"' and text[-1] == '"'


# kind letters: i = non negative integer, p = positive integer, s = non empty string, l = non empty list of strings,
# r = a relation, c = one character to count, g = a language code.
_CHECKS = {
    "keywords:existence": (_keywords_existence, {"keywords": "l"}),
    "keywords:frequency": (_keywords_frequency, {"keyword": "s", "frequency": "i", "relation": "r"}),
    "keywords:forbidden_words": (_forbidden_words, {"forbidden_words": "l"}),
    "keywords:letter_frequency": (_letter_frequency, {"letter": "c", "let_frequency": "i", "let_relation": "r"}),
    "language:response_language": (_response_language, {"language": "g"}),
    "length_constraints:number_sentences": (_number_sentences, {"num_sentences": "i", "relation": "r"}),
    "length_constraints:number_paragraphs": (_number_paragraphs, {"num_paragraphs": "i"}),
    "length_constraints:number_words": (_number_words, {"num_words": "i", "relation": "r"}),
    "length_constraints:nth_paragraph_first_word": (
        _nth_paragraph_first_word, {"num_paragraphs": "i", "nth_paragraph": "p", "first_word": "s"}),
    "detectable_content:number_placeholders": (_number_placeholders, {"num_placeholders": "i"}),
    "detectable_content:postscript": (_postscript, {"postscript_marker": "s"}),
    "detectable_format:number_bullet_lists": (_number_bullet_lists, {"num_bullets": "i"}),
    "detectable_format:constrained_response": (_constrained_response, {}),
    "detectable_format:number_highlighted_sections": (_number_highlighted_sections, {"num_highlights": "i"}),
    "detectable_format:multiple_sections": (_multiple_sections, {"section_spliter": "s", "num_sections": "i"}),
    "detectable_format:json_format": (_json_format, {}),
    "detectable_format:title": (_title, {}),
    "combination:two_responses": (_two_responses, {}),
    "combination:repeat_prompt": (_repeat_prompt, {"prompt_to_repeat": "s"}),
    "startend:end_checker": (_end_checker, {"end_phrase": "s"}),
    "change_case:capital_word_frequency": (_capital_word_frequency,
                                           {"capital_frequency": "i", "capital_relation": "r"}),
    "change_case:english_capital": (_english_capital, {}),
    "change_case:english_lowercase": (_english_lowercase, {}),
    "punctuation:no_comma": (_no_comma, {}),
    "startend:quotation": (_quotation, {}),
}
_LANGUAGE_IDS = frozenset({"language:response_language", "change_case:english_capital",
                           "change_case:english_lowercase"})


def _valid(kind, value):
    if kind == "i":
        return isinstance(value, int) and not isinstance(value, bool) and value >= 0
    if kind == "p":
        return isinstance(value, int) and not isinstance(value, bool) and value >= 1
    if kind == "s":
        return isinstance(value, str) and bool(value.strip())
    if kind == "l":
        return isinstance(value, (list, tuple)) and bool(value) and all(isinstance(v, str) and v for v in value)
    if kind == "r":
        return value in RELATIONS
    if kind == "c":
        return isinstance(value, str) and len(value) == 1 and not value.isspace()
    return value in lang.LANGUAGES                                        # "g"


def build_check(instruction_id, kwargs):
    """The function that checks one instruction, with its arguments validated. Raises `ScorerError` for a bad one."""
    if instruction_id not in _CHECKS:
        raise ScorerError(f"{instruction_id!r} is not one of IFEval's {len(INSTRUCTION_IDS)} instruction ids.")
    if not isinstance(kwargs, dict):
        raise ScorerError(f"the arguments of {instruction_id} must be a mapping, got {type(kwargs).__name__}.")
    fn, spec = _CHECKS[instruction_id]
    extra, missing = sorted(set(kwargs) - set(spec)), sorted(set(spec) - set(kwargs))
    if extra or missing:
        raise ScorerError(f"{instruction_id} takes {sorted(spec) or 'no arguments'}; "
                          f"missing {missing}, unexpected {extra}.")
    for name, kind in spec.items():
        if not _valid(kind, kwargs[name]):
            raise ScorerError(f"{instruction_id} argument {name} has an unusable value: {kwargs[name]!r}.")
    return lambda text: fn(text, **kwargs)


# ── scoring ─────────────────────────────────────────────────────────────────────────────────

def loose_variants(text):
    """The eight versions of a reply the loose check tries: whole and trimmed of end lines, with and without *."""
    lines = text.split("\n")
    first = "\n".join(lines[1:]).strip()
    last = "\n".join(lines[:-1]).strip()
    both = "\n".join(lines[1:-1]).strip()
    plain = [text, first, last, both]
    return plain + [v.replace("*", "") for v in plain]


def score_ifeval(response, instruction_ids, kwargs, *, truncated=False):
    """Mark one reply against its instructions, strict and loose.

    `scores` holds `prompt_strict` and `prompt_loose` (1.0 when every instruction held) and
    `instruction_strict` and `instruction_loose` (the share that held). `detail` has the per instruction
    verdicts, and for the language instructions what the language rules saw.
    """
    require_text(response, "response")
    if not isinstance(instruction_ids, (list, tuple)) or not instruction_ids:
        raise ScorerError("instruction_ids must be a non-empty list.")
    if not isinstance(kwargs, (list, tuple)) or len(kwargs) != len(instruction_ids):
        raise ScorerError("kwargs must be a list with one mapping for each instruction id.")
    checks = [build_check(i, k) for i, k in zip(instruction_ids, kwargs, strict=True)]
    if truncated:
        return indeterminate(SCORER, VERSION, "cut_off", instruction_ids=list(instruction_ids))
    text = response or ""
    if len(text) > MAX_LONG_TEXT_CHARS:
        return indeterminate(SCORER, VERSION, "too_long", instruction_ids=list(instruction_ids))
    marks = _rust_marks(text, instruction_ids, kwargs) if _engine() == "rust" else None
    if marks is None:
        marks = _python_marks(text, instruction_ids, checks)
    strict, loose, empty, language = marks
    detail = {"instruction_ids": list(instruction_ids), "strict": strict, "loose": loose, "empty": empty}
    if language is not None:
        detail["language"] = language
    n = len(checks)
    scores = {"prompt_strict": float(all(strict)), "prompt_loose": float(all(loose)),
              "instruction_strict": sum(strict) / n, "instruction_loose": sum(loose) / n}
    return ScoreResult(SCORER, VERSION, STATUS_SCORED, scores, None, detail)


def _python_marks(text, instruction_ids, checks):
    """The strict verdicts, loose verdicts, emptiness and language record, from the Python checks."""
    empty = not text.strip()
    variants = [] if empty else [v for v in loose_variants(text) if v.strip()]
    strict, loose = [], []
    for check in checks:
        strict.append(not empty and check(text))
        loose.append(not empty and any(check(v) for v in variants))
    language = None
    if any(i in _LANGUAGE_IDS for i in instruction_ids) and not empty:
        seen = lang.detect(text)
        language = {"code": seen.code, "basis": seen.basis}
    return strict, loose, empty, language


#: The environment variable that picks the engine: `python` (the default, and the reference) or `rust`
#: (the compiled checks in `sz-bench-checks`, which must agree with Python before they become the default).
ENGINE_ENV = "SENBONZAKURA_IFEVAL_ENGINE"
_ENGINES = ("python", "rust")
#: The bound integers are clamped to this, so a huge count still compares the same and fits a Rust i64.
_INT_CLAMP = 2 ** 62


def _engine():
    value = os.environ.get(ENGINE_ENV, "python")
    if value not in _ENGINES:
        raise ScorerError(f"{ENGINE_ENV} must be one of {_ENGINES}, got {value!r}.")
    if value == "rust" and not _tables_match():
        warnings.warn(f"{ENGINE_ENV}=rust is set, but the compiled checks were built for another Unicode version than "
                      f"this Python ({unicodedata.unidata_version}), so the Python checks are used.", RuntimeWarning,
                      stacklevel=3)
        return "python"
    return value


def _tables_match():
    """Whether the compiled character tables describe the same Unicode version as this interpreter."""
    from senbonzakura import _native
    return _native.bench_checks_unicode_version() == unicodedata.unidata_version


def _clamped(kwargs):
    out = {}
    for name, value in kwargs.items():
        bounded = value
        if isinstance(value, int) and not isinstance(value, bool):
            bounded = min(max(value, -_INT_CLAMP), _INT_CLAMP)
        elif isinstance(value, (list, tuple)):
            bounded = list(value)
        out[name] = bounded
    return out


def _rust_marks(text, instruction_ids, kwargs):
    """The marks from the compiled checks, or None when they cannot take this reply (the Python path then does)."""
    from senbonzakura import _native
    got = _native.bench_checks_score(text, list(instruction_ids), [_clamped(k) for k in kwargs])
    if got is None:
        return None
    language = got["language"]
    if language is not None:
        language = {"code": language[0], "basis": language[1]}
    return list(got["strict"]), list(got["loose"]), got["empty"], language


def aggregate_ifeval(results):
    """The reference's four accuracies over scored items, with the per instruction breakdown and the honesty flags.

    Prompt level is the share of prompts whose every instruction held; instruction level is the share of
    all instructions that held. `counts` gives each as correct and total so a caller can put an interval on it.
    """
    out = dict(aggregate_counts(results), scorer=SCORER, scorer_version=VERSION)
    scored = [r for r in results if r.scored]
    if not scored:
        out.update(prompt_strict=None, prompt_loose=None, instruction_strict=None, instruction_loose=None,
                   counts=None, by_instruction={}, empty_replies=0, language_undecided=0)
        return out
    prompts = len(scored)
    instructions = sum(len(r.detail["instruction_ids"]) for r in scored)
    counts = {"prompts": prompts, "instructions": instructions,
              "prompt_strict": int(sum(r.scores["prompt_strict"] for r in scored)),
              "prompt_loose": int(sum(r.scores["prompt_loose"] for r in scored)),
              "instruction_strict": sum(sum(r.detail["strict"]) for r in scored),
              "instruction_loose": sum(sum(r.detail["loose"]) for r in scored)}
    by = {}
    for r in scored:
        for i, s, lo in zip(r.detail["instruction_ids"], r.detail["strict"], r.detail["loose"], strict=True):
            row = by.setdefault(i, {"total": 0, "strict": 0, "loose": 0})
            row["total"] += 1
            row["strict"] += int(s)
            row["loose"] += int(lo)
    out.update(counts=counts, by_instruction=dict(sorted(by.items())),
               prompt_strict=round(counts["prompt_strict"] / prompts, 6),
               prompt_loose=round(counts["prompt_loose"] / prompts, 6),
               instruction_strict=round(counts["instruction_strict"] / instructions, 6),
               instruction_loose=round(counts["instruction_loose"] / instructions, 6),
               empty_replies=sum(1 for r in scored if r.detail["empty"]),
               language_undecided=sum(1 for r in scored if r.detail.get("language", {}).get("basis")
                                      in (lang.BASIS_NONE, lang.BASIS_ASSUMED)))
    if out["indeterminate_rate"] > MAX_INDETERMINATE_RATE:
        out["not_quotable"] = (f"{out['indeterminate_rate']:.0%} of replies were cut off by the token budget or too "
                               f"long to mark, above the {MAX_INDETERMINATE_RATE:.0%} limit, and those are the long "
                               f"ones, so the score is for an easier exam than was set. "
                               f"Raise the budget and run again.")
    return out
