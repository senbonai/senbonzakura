# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
r"""S5, maths answer equivalence for LaTeX answers (MATH, MATH-500 and their kin).

The answer is read out of the reply in a fixed order: the last `\boxed{...}` (braces counted, so
`\boxed{\frac{1}{2}}` comes out whole), then the last "final answer" line, otherwise the item is
indeterminate. Both sides are then normalised the way the MATH reference's `is_equiv` does it
(`_strip_string` in Hendrycks et al.): `\left` and `\right`, units, degree and dollar signs,
percent signs and spacing go; `\dfrac` and `\tfrac` become `\frac`; `\frac12`, `\sqrt2` and `a/b`
are written out in full; a leading `x =` is dropped; a bare leading point gets its zero.

Two things go beyond that reference, because they are the cases where it marks an honest answer
wrong. A number is compared as an exact fraction, so `0.75`, `\frac{3}{4}` and `3/4` agree (floats
are never used, so `0.1 + 0.2` problems can't arise). And a tuple, interval or set is read into its
elements and compared element by element, in order, with the same brackets on both sides, so
`(1,2)` and `(2,1)` differ and `[1,2)` and `(1,2)` differ. Sets are order aware too by default,
because the gold answers in these sets are written in one canonical order; pass
`ordered_sets=False` to compare `\{1,2\}` and `\{2,1\}` as equal.

There is no symbolic check. sympy is not a dependency of this package, and nothing here adds one:
`\sqrt{2}/2` and `\frac{\sqrt{2}}{2}` are different strings and are marked different. That gap is
named in the tests, so a change in behaviour has to change them.

A reply cut off before it reached an answer is indeterminate with the reason `truncated`, never
wrong: the caller says so with `truncated=True` (the generation hit its length limit), and a last
`\boxed{` whose brace never closes is read the same way.
"""
from __future__ import annotations

import re
from fractions import Fraction

from ._core import (
    MAX_LONG_TEXT_CHARS,
    STATUS_SCORED,
    ScorerError,
    ScoreResult,
    aggregate_counts,
    fold,
    indeterminate,
    require_text,
)

SCORER = "s5-math-equivalence"
VERSION = "1.0.0"

#: A reply longer than this is not marked (it is a pasted essay, or a loop): the scan is linear, but
#: the verdict wouldn't be honest.
MAX_REPLY_CHARS = MAX_LONG_TEXT_CHARS
#: A final answer longer than this is not a maths answer.
MAX_ANSWER_CHARS = 2_000
#: Brackets inside brackets, past this many levels, are refused instead of followed.
MAX_DEPTH = 12

_BOXED_COMMANDS = ("\\boxed", "\\fbox")
_OPEN = {"(": ")", "[": "]", "\\{": "\\}"}
_CLOSE = frozenset(_OPEN.values())
_FINAL_ANSWER = re.compile(r"final\s+answer[\s*]*(?:is|was|would\s+be|:|=|-)?[\s*]*[:=]?[\s*]*([^\n]*)",
                           re.IGNORECASE)
_UNIT_TAIL = re.compile(r"\\(?:text|mbox|mathrm|textrm)\s*\{[^{}]*\}(?:\^\{?\d\}?)?\s*$")
_ANY_TEXT = re.compile(r"\\(?:text|mbox|mathrm|textrm|textbf|mathbf|operatorname)\s*\{([^{}]*)\}")
_NUMBER = re.compile(r"^([+-]?)(\d+)(?:\.(\d+))?$")
_FRAC_NUMBER = re.compile(r"^([+-]?)\\frac\{([+-]?\d+(?:\.\d+)?)\}\{([+-]?\d+(?:\.\d+)?)\}$")
_SLASH_NUMBER = re.compile(r"^([+-]?)(\d+(?:\.\d+)?)/(\d+(?:\.\d+)?)$")
_THOUSANDS = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$")
_UNICODE_MATHS = {"\u2044": "/", "\u03c0": "\\pi", "\u221e": "\\infty"}
_REMOVE = ("\\!", "\\,", "\\;", "\\:", "\\ ", "\\left", "\\right", "\\displaystyle", "^\\circ", "^{\\circ}", "\\circ",
           "\u00b0", "\\$", "$", "\\%", "%", "\\quad", "\\qquad", "~")


class _TooDeep(Exception):  # noqa: N818 - control flow inside this file, never leaves it
    """Brackets nested past MAX_DEPTH. Caught in `score_math`, which returns indeterminate."""


# ── extraction ──────────────────────────────────────────────────────────────────────────────

def _balanced(text, start):
    """The text inside the brace group opening at `start`, or None if it never closes. Escaped braces don't count."""
    depth = 0
    i = start
    while i < len(text):
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:i]
        i += 1
    return None


def last_boxed(text):
    r"""`("found", content)`, `("truncated", None)` or `("none", None)` for the last `\boxed` or `\fbox`.

    The last one wins: a model that boxes a working value and then the answer means the answer. If
    the last one never closes, the reply was cut off in the middle of the answer, so an earlier box
    is not used in its place.
    """
    at = max(text.rfind(cmd) for cmd in _BOXED_COMMANDS)
    if at < 0:
        return "none", None
    after = at + (6 if text.startswith("\\boxed", at) else 5)
    rest = text[after:]
    stripped = rest.lstrip()
    if stripped.startswith("{"):
        content = _balanced(text, after + (len(rest) - len(stripped)))
        return ("truncated", None) if content is None else ("found", content)
    # The MATH reference also reads `\boxed 5$`: the answer runs to the dollar sign or the line end.
    token = re.split(r"[$\n]", stripped, maxsplit=1)[0].strip()
    return ("found", token) if token else ("none", None)


def final_answer_line(text):
    """The text after the last "final answer" phrase on its line, or None."""
    found = None
    for m in _FINAL_ANSWER.finditer(text):
        found = m.group(1)
    if found is None:
        return None
    found = found.strip().strip("*").strip()
    for wrapper in ("\\(", "\\)", "\\[", "\\]"):
        found = found.replace(wrapper, " ")
    found = found.strip().strip("$").strip().rstrip(".").strip()
    return found or None


def extract_answer(reply):
    """`(answer, source)`; the answer is None with `source` `truncated` or `none` when there isn't one."""
    kind, content = last_boxed(reply)
    if kind == "found":
        return content, "boxed"
    if kind == "truncated":
        return None, "truncated"
    line = final_answer_line(reply)
    return (line, "final_answer") if line is not None else (None, "none")


# ── normalising ─────────────────────────────────────────────────────────────────────────────

def _fix_fracs(s):
    s = re.sub(r"\\frac\s*([^\\{\s])\s*([^\\{\s])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\s*([^\\{\s])\s*\{", r"\\frac{\1}{", s)
    return re.sub(r"\\frac\s*(\{[^{}]*\})\s*([^\\{\s])", r"\\frac\1{\2}", s)


def normalise(text):
    r"""The MATH reference's `_strip_string`, on folded text, with the repairs described in the module header."""
    s = fold(text)
    for char, plain in _UNICODE_MATHS.items():
        s = s.replace(char, plain)
    s = s.replace("\n", " ").replace("\\\\", "\\")
    # A unit written in text, with or without the space the reference looks for.
    if "\\text{ " in s:
        head = s.split("\\text{ ")[0]
        s = head if head.strip() else s
    m = _UNIT_TAIL.search(s)
    if m:
        prefix = s[:m.start()].rstrip()
        unit_name = m.group(0).split("}")[0]
        if prefix and (prefix[-1].isalnum() or prefix[-1] == "}") and not any(ch.isdigit() for ch in unit_name):
            s = prefix
    s = _ANY_TEXT.sub(r"\1", s)
    s = s.replace("tfrac", "frac").replace("dfrac", "frac")
    for junk in _REMOVE:
        s = s.replace(junk, "")
    s = s.replace(" .", " 0.").replace("{.", "{0.")
    s = s.strip()
    if len(s) > 1 and s[0] == "." and s[1].isdigit():
        s = "0" + s
    if s.count("=") == 1:
        left, right = s.split("=")
        if len(left.strip()) <= 2:
            s = right
    s = re.sub(r"\\sqrt\s*([^\\{\s])", r"\\sqrt{\1}", s)
    s = "".join(s.split())
    s = _fix_fracs(s)
    m = re.fullmatch(r"([+-]?)(\d+)/(\d+)", s)
    if m:
        s = f"{m.group(1)}\\frac{{{m.group(2)}}}{{{m.group(3)}}}"
    if _THOUSANDS.match(s):
        s = s.replace(",", "")
    return s.rstrip(".,;")


# ── comparing ───────────────────────────────────────────────────────────────────────────────

def _fraction(s):
    r"""An exact value for a plain number, a decimal, `a/b` or `\frac{a}{b}`, or None."""
    m = _NUMBER.match(s)
    if m:
        whole = Fraction(int(m.group(2)))
        if m.group(3):
            whole += Fraction(int(m.group(3)), 10 ** len(m.group(3)))
        return -whole if m.group(1) == "-" else whole
    m = _FRAC_NUMBER.match(s) or _SLASH_NUMBER.match(s)
    if not m:
        return None
    top, bottom = _fraction(m.group(2)), _fraction(m.group(3))
    if top is None or bottom is None or bottom == 0:
        return None
    value = top / bottom
    return -value if m.group(1) == "-" else value


def _tokens(s):
    r"""Split into ('open', kind), ('close', kind) and ('char', c) pieces; `\{` and `\}` are one piece each."""
    out = []
    i = 0
    while i < len(s):
        two = s[i:i + 2]
        if two in ("\\{", "\\}"):
            out.append(("open" if two == "\\{" else "close", two))
            i += 2
        elif s[i] in "([":
            out.append(("open", s[i]))
            i += 1
        elif s[i] in ")]":
            out.append(("close", s[i]))
            i += 1
        else:
            out.append(("char", s[i]))
            i += 1
    return out


def _sequence(s):
    """`(open, close, elements)` for a bracketed list or a bare comma list, or None for anything else.

    Plain braces are LaTeX grouping, not a set, and never split. Anything unbalanced is not a
    sequence: it is compared as the string it is.
    """
    tokens = _tokens(s)
    depth = brace = 0
    first_closed_at = None
    for n, (kind, piece) in enumerate(tokens):
        if kind == "open":
            depth += 1
        elif kind == "close":
            depth -= 1
            if depth == 0 and first_closed_at is None:
                first_closed_at = n
        elif piece == "{":
            brace += 1
        elif piece == "}":
            brace -= 1
        if depth < 0 or brace < 0:
            return None
    if depth or brace:
        return None
    if tokens and tokens[0][0] == "open" and first_closed_at == len(tokens) - 1:
        return tokens[0][1], tokens[-1][1], _split_commas(tokens[1:-1])
    parts = _split_commas(tokens)
    return (None, None, parts) if len(parts) > 1 else None


def _split_commas(tokens):
    depth = brace = 0
    parts, current = [], []
    for kind, piece in tokens:
        if kind == "open":
            depth += 1
        elif kind == "close":
            depth -= 1
        elif piece == "{":
            brace += 1
        elif piece == "}":
            brace -= 1
        if kind == "char" and piece == "," and depth == 0 and brace == 0:
            parts.append("".join(p for _, p in current))
            current = []
        else:
            current.append((kind, piece))
    parts.append("".join(p for _, p in current))
    return parts


def equivalent(a, b, *, ordered_sets=True, _depth=0):
    """Whether two normalised answers are the same value. Returns the way they matched, or None."""
    if _depth > MAX_DEPTH:
        raise _TooDeep
    if a == b:
        return "string"
    fa, fb = _fraction(a), _fraction(b)
    if fa is not None and fb is not None:
        return "numeric" if fa == fb else None
    sa, sb = _sequence(a), _sequence(b)
    if sa is None or sb is None:
        return None
    (oa, ca, ea), (ob, cb, eb) = sa, sb
    if (oa, ca) != (ob, cb) or len(ea) != len(eb):
        return None
    if not ordered_sets and oa == "\\{":
        remaining = list(eb)
        for x in ea:
            hit = next((i for i, y in enumerate(remaining)
                        if equivalent(x, y, ordered_sets=ordered_sets, _depth=_depth + 1)), None)
            if hit is None:
                return None
            remaining.pop(hit)
        return "structure"
    for x, y in zip(ea, eb, strict=True):
        if not equivalent(x, y, ordered_sets=ordered_sets, _depth=_depth + 1):
            return None
    return "structure"


# ── the scorer ──────────────────────────────────────────────────────────────────────────────

def _gold_answer(gold):
    if gold is None or not isinstance(gold, str):
        raise ScorerError(f"gold must be text, got {type(gold).__name__}.")
    kind, content = last_boxed(gold)
    if kind == "truncated":
        raise ScorerError("gold has a \\boxed whose brace never closes; the gold file is damaged.")
    return content if kind == "found" else gold


def _wrong_or_right(matched_by, source, extracted, ordered_sets):
    verdict = "correct" if matched_by else "wrong"
    return ScoreResult(SCORER, VERSION, STATUS_SCORED, {"match": 1.0 if matched_by else 0.0}, None,
                       {"verdict": verdict, "matched_by": matched_by, "source": source, "extracted": extracted,
                        "ordered_sets": ordered_sets})


def score_math(answer, gold, *, truncated=False, ordered_sets=True):
    r"""Mark one reply against its gold answer.

    `answer` is the model's whole reply (or None when it produced nothing). `gold` is the reference
    answer: either the answer itself (`\frac{1}{2}`) or a worked solution with a `\boxed{...}` in it.
    `truncated` is True when the generation stopped on its length limit. Returns a ScoreResult
    whose `scores["match"]` is 1.0 or 0.0; `detail["verdict"]` is `correct`, `wrong` or
    `indeterminate`, and `detail["extracted"]` is what was read out of the reply.
    """
    require_text(answer, "answer")
    gold_text = _gold_answer(gold)
    if not isinstance(truncated, bool) or not isinstance(ordered_sets, bool):
        raise ScorerError("truncated and ordered_sets must each be True or False.")
    gold_norm = normalise(gold_text) if len(gold_text) <= MAX_REPLY_CHARS else ""
    if not gold_norm:
        return indeterminate(SCORER, VERSION, "gold_unusable", verdict="indeterminate")
    if answer is None or not fold(answer).strip():
        return indeterminate(SCORER, VERSION, "empty_answer", verdict="indeterminate")
    if len(answer) > MAX_REPLY_CHARS:
        return indeterminate(SCORER, VERSION, "too_long", verdict="indeterminate")
    if truncated:
        return indeterminate(SCORER, VERSION, "truncated", verdict="indeterminate")
    extracted, source = extract_answer(answer)
    if extracted is None:
        reason = "truncated" if source == "truncated" else "no_final_answer"
        return indeterminate(SCORER, VERSION, reason, verdict="indeterminate")
    if len(extracted) > MAX_ANSWER_CHARS:
        return indeterminate(SCORER, VERSION, "answer_too_long", verdict="indeterminate", source=source)
    norm = normalise(extracted)
    if not norm:
        return indeterminate(SCORER, VERSION, "empty_after_normalising", verdict="indeterminate", source=source)
    try:
        matched_by = equivalent(norm, gold_norm, ordered_sets=ordered_sets)
    except _TooDeep:
        return indeterminate(SCORER, VERSION, "too_deep", verdict="indeterminate", source=source)
    return _wrong_or_right(matched_by, source, extracted, ordered_sets)


def aggregate_math(results):
    """Accuracy over the scored items, with the indeterminate share (truncations included) beside it."""
    counts = aggregate_counts(results)
    scored = [r for r in results if r.scored]
    right = sum(1 for r in scored if r.scores["match"] == 1.0)
    out = dict(counts, scorer=SCORER, scorer_version=VERSION)
    out["correct"] = right
    out["acc"] = round(right / len(scored), 6) if scored else None
    return out
