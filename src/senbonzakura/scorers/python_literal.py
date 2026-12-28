# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""S10, Python literal: both sides parsed with `ast.literal_eval` and compared by value and type.

Used by CRUXEval's output prediction, where the model gives the value a short function returns. The reply's
answer is its last non-empty line, with code fences, `[ANSWER]` tags and a leading `assert ... ==` removed, so
`assert f("ab") == ['a', 'b']` and a bare `['a', 'b']` score the same. The gold value is a Python literal in the
set's own file; a gold that is not a literal is an adapter bug and stops the run.

Nothing is ever evaluated: `ast.literal_eval` accepts only literals, so a reply that calls a function, names a
variable or imports a module is simply not a literal. Equality is strict: `1`, `1.0` and `True` are different
answers, and so are `(1, 2)` and `[1, 2]`, because the function's output has a type.
"""
from __future__ import annotations

import ast
import re

from ._core import (
    STATUS_SCORED,
    ScorerError,
    ScoreResult,
    aggregate_counts,
    fold,
    indeterminate,
    require_text,
)

SCORER = "s10-python-literal"
VERSION = "1.0.0"

MAX_CHARS = 20_000
_FENCE = re.compile(r"^\s*```[a-zA-Z]*\s*$")
_TAG = re.compile(r"\[/?ANSWER\]", re.IGNORECASE)


def _answer_line(reply):
    lines = [line for line in fold(reply).splitlines() if line.strip() and not _FENCE.match(line)]
    if not lines:
        return ""
    line = _TAG.sub("", lines[-1]).strip().strip("`").strip()
    if "==" in line:
        line = line.rsplit("==", 1)[1].strip()
    if line.lower().startswith("answer:"):
        line = line[len("answer:"):].strip()
    return line


def _literal(text):
    """The literal's value, or None when the text is not one. Parsing never runs code."""
    try:
        return ("ok", ast.literal_eval(text))
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return None


def strict_equal(a, b):
    """Equal by value and by type, all the way down into lists, tuples, sets and mappings."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(strict_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(strict_equal(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def score_literal(reply, gold_text):
    """Mark one item. `scores` is {"match": 1.0 or 0.0}."""
    require_text(reply, "reply")
    if not isinstance(gold_text, str):
        raise ScorerError("gold_text must be the gold value written as Python text.")
    gold = _literal(gold_text.strip())
    if gold is None:
        raise ScorerError("gold_text is not a Python literal; the set's file is wrong for this item.")
    if reply is None or not fold(reply).strip():
        return indeterminate(SCORER, VERSION, "empty_answer")
    if len(reply) > MAX_CHARS:
        return indeterminate(SCORER, VERSION, "too_long")
    got = _literal(_answer_line(reply))
    if got is None:
        return indeterminate(SCORER, VERSION, "not_a_literal")
    return ScoreResult(SCORER, VERSION, STATUS_SCORED, {"match": 1.0 if strict_equal(got[1], gold[1]) else 0.0},
                       None, {})


def aggregate_literal(results):
    """The share of scored items whose literal matched, with the not scored ones counted by reason."""
    out = dict(aggregate_counts(results), scorer=SCORER, scorer_version=VERSION)
    scored = [r for r in results if r.scored]
    out["match"] = round(sum(r.scores["match"] for r in scored) / len(scored), 6) if scored else None
    return out
