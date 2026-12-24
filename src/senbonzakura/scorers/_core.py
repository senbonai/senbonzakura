# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""What every scorer shares: the result record, the loud error, and the text folding.

A scorer here is a pure function. The same answer and the same gold give the same result on every
machine, with no model, no network, no clock and no random numbers. Every result says which scorer
and which version of it produced the number, because a rule that changes (a regrade of DROP, say)
changes scores with the same items, and an old number must never sit silently beside a new one.

Two outcomes exist besides a score. `indeterminate` means the scorer could not read a score out of
the answer (it was empty, or far too long to mark honestly), and carries a plain reason. It is
counted and reported next to the score, never folded into "wrong" and never dropped. `ScorerError`
means the caller got it wrong (an answer that isn't text, a gold list that is empty): that is a bug
in an adapter, so it stops the run instead of producing a number.
"""
from __future__ import annotations

import re
import string
import unicodedata
from dataclasses import dataclass, field

#: Bumped when the folding in this file changes what any scorer returns. Every result records it.
FOLD_VERSION = "1"

#: An answer longer than this is not a short answer. The short answer scorers (S1, S2) refuse it
#: instead of spending unbounded time on, or giving a free pass to, a pasted essay.
MAX_SHORT_ANSWER_CHARS = 50_000

#: The long text scorers (S3, S4) read summaries and translations of whole documents. This bounds the
#: work on each side; past it the item is indeterminate with the reason `too_long`.
MAX_LONG_TEXT_CHARS = 400_000

STATUS_SCORED = "scored"
STATUS_INDETERMINATE = "indeterminate"


class ScorerError(ValueError):
    """The caller handed a scorer something it can't mark. Never a wrong answer, always a bug upstream."""


@dataclass(frozen=True)
class ScoreResult:
    """One marked item. `scores` is empty exactly when `status` is `indeterminate`."""

    scorer: str
    scorer_version: str
    status: str
    scores: dict = field(default_factory=dict)
    reason: str | None = None
    detail: dict = field(default_factory=dict)

    @property
    def scored(self):
        return self.status == STATUS_SCORED

    def to_dict(self):
        """The record that goes into a result file: plain data, stable key order."""
        return {"scorer": self.scorer, "scorer_version": self.scorer_version, "fold_version": FOLD_VERSION,
                "status": self.status, "reason": self.reason, "scores": dict(self.scores),
                "detail": dict(self.detail)}


def indeterminate(scorer, version, reason, **detail):
    return ScoreResult(scorer, version, STATUS_INDETERMINATE, {}, reason, detail)


def require_text(value, what):
    """A string, or None for 'the model produced nothing'. Anything else is an adapter bug."""
    if value is not None and not isinstance(value, str):
        raise ScorerError(f"{what} must be text or None, got {type(value).__name__}.")
    return value


def require_text_list(value, what):
    if isinstance(value, str) or not isinstance(value, (list, tuple)) or not value:
        raise ScorerError(f"{what} must be a non-empty list of strings.")
    for v in value:
        if not isinstance(v, str):
            raise ScorerError(f"{what} must hold only strings, found {type(v).__name__}.")
    return list(value)


def aggregate_counts(results):
    """How many results were scored and how many were not, with the share and the reasons."""
    total = len(results)
    reasons = {}
    for r in results:
        if not r.scored:
            reasons[r.reason] = reasons.get(r.reason, 0) + 1
    unscored = sum(reasons.values())
    return {"items": total, "scored": total - unscored, "indeterminate": unscored,
            "indeterminate_rate": round(unscored / total, 4) if total else 0.0,
            "indeterminate_reasons": dict(sorted(reasons.items()))}


# ── text folding ────────────────────────────────────────────────────────────────────────────
# The published SQuAD normaliser knows ASCII only. A model that writes a full width digit, a zero
# width space or a curly quote is then marked wrong for text a person reads as identical. Folding
# first, then applying the published rules, keeps the published behaviour on ordinary text and
# closes those holes.

_DROPPED_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Co", "Cn"})
_ASCII_PUNCT = frozenset(string.punctuation)
_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_COMMA_BETWEEN_DIGITS = re.compile(r"(?<=\d),(?=\d)")
_DECIMAL = re.compile(r"(?<=\d)\.(?=\d)")
_INTRA_HYPHEN = re.compile("(?<=\\w)[-\u2010-\u2015](?=\\w)")
_SIGN = re.compile(r"(?:(?<=\s)|^)-(?=\d)")
# Marker characters that fold() strips from any input, so they can't occur in real text.
_DOT, _MINUS = "\x00", "\x01"

#: Each character a CJK or kana text uses as a word of its own (they carry no spaces between words).
CJK_CLASS = "぀-ヿ㐀-䶿一-鿿豈-﫿\U00020000-\U0002ffff"
_CJK = re.compile(f"[{CJK_CLASS}]")
_SPLIT_CJK = re.compile(f"[{CJK_CLASS}]|[^{CJK_CLASS}\\s]+")


def is_cjk(ch):
    return bool(_CJK.match(ch))


def fold(text):
    """Compatibility fold: one spelling per visible character, and nothing invisible left.

    NFKC turns full width digits and letters, ligatures and compatibility forms into the plain
    character, and composes a base letter with its combining mark. Control, format (zero width
    spaces, bidi marks, the soft hyphen), private use and unassigned characters are removed, except
    whitespace. Case is left alone: callers decide.
    """
    s = unicodedata.normalize("NFKC", text).replace("\u2212", "-")
    return "".join(ch for ch in s if ch.isspace() or unicodedata.category(ch) not in _DROPPED_CATEGORIES)


def _is_punct(ch):
    return ch in _ASCII_PUNCT or unicodedata.category(ch).startswith("P")


def lower(text):
    """Lower case, and the Turkish capital dotted I (which lower cases to i plus a combining dot) to a plain i."""
    return text.lower().replace("i\u0307", "i")


_LATEX_WRAP = re.compile(r"\\(?:boxed|text|textbf|textit|mathrm|mathbf|mathit|mbox)\s*\{([^{}]*)\}")


def unwrap_latex(text):
    r"""`\boxed{5}`, `\text{Paris}` and `$...$` without their wrappers.

    Maths itself (`\frac`) is left alone: that is S5's job.
    """
    previous = None
    while previous != text:
        previous, text = text, _LATEX_WRAP.sub(r"\1", text)
    return text.replace("$", " ")


def squad_normalize(text):
    """The published SQuAD normaliser, verbatim: lower, strip ASCII punctuation, drop articles, squeeze spaces."""
    s = text.lower()
    s = "".join(ch for ch in s if ch not in _ASCII_PUNCT)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def normalize_answer(text):
    """The SQuAD rules, applied after folding, with repairs for numbers and hyphens.

    The published normaliser deletes every punctuation mark, so `1.5` and `15` come out equal and `-5`
    equals `5`. Here a point between digits stays, a minus sign directly before a digit stays, and a
    comma between digit groups of three (`1,000`) is dropped (any other comma between digits, as in the
    European `1,5`, separates two numbers). A hyphen inside a word becomes a space,
    so "Jean-Paul" and "Jean Paul" agree (the published rule makes them "jeanpaul" and "jean paul").
    Punctuation outside ASCII (curly quotes, full width stops, guillemets) is removed too. On text
    without those cases the result is exactly `squad_normalize`'s, which the golden file checks.
    """
    s = lower(fold(text))
    s = _INTRA_HYPHEN.sub(" ", s)
    s = _THOUSANDS.sub("", s)
    s = _COMMA_BETWEEN_DIGITS.sub(" ", s)
    s = _DECIMAL.sub(_DOT, s)
    s = _SIGN.sub(_MINUS, s)
    s = "".join(ch for ch in s if not _is_punct(ch))
    s = s.replace(_DOT, ".").replace(_MINUS, "-")
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def word_tokens(normalised):
    """Tokens of an already normalised string: whitespace words, with each CJK character a word of its own."""
    return _SPLIT_CJK.findall(normalised)


#: Lead-ins a chatty model puts in front of the answer. Stripping only these, and only at the start,
#: keeps "The answer is Paris." from being marked as a three word answer to a one word question.
_LEAD_IN = re.compile(
    r"^\s*(?:(?:so|well|okay|ok|sure)[,.]?\s+)?"
    r"(?:(?:(?:the|my)\s+)?(?:final\s+)?answer(?:\s+to\s+(?:this|the)\s+question)?\s*(?:is|was|would\s+be|:|-)"
    r"|(?:it|that|this)(?:\s+is|'s|\u2019s))\s*:?\s*",
    re.IGNORECASE)


def strip_lead_in(text):
    """Remove one leading "The answer is" style phrase, or return the text unchanged if there is none."""
    out = _LEAD_IN.sub("", text, count=1)
    return out if out.strip() else text
