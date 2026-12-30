# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""S11, tool call AST: a reply's function calls checked against what the set allows, as a parser reads them.

Used by BFCL's AST categories. The reply's calls are parsed with `ast` (never run): a bare call such as
`get_weather(city="Paris", unit="C")`, a list of them for parallel calls `[f(a=1), g(b=2)]`, or the same inside a
fenced block, where the last block counts. Each expected call says which function it is, and for each parameter
the list of values the set accepts. An empty string in that list means the parameter may be left out.

A reply is correct when every expected call is matched by a different predicted call (a matching is found, so
two expected calls can't share one predicted call) and the counts agree, so an extra call is wrong for parallel
calls. Positional arguments are wrong, because the schema names its parameters. An expected list of no calls is
the irrelevance check: the reply is correct only when it makes no call. A reply with no call when calls are
expected is wrong, with the reason kept, and a reply that does not parse is treated as no call.

Values are read with `ast.literal_eval` and compared by type and value, through the same strict comparison as
the Python literal scorer.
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
from .python_literal import strict_equal

SCORER = "s11-tool-call-ast"
VERSION = "1.0.0"

MAX_CHARS = 50_000
OPTIONAL = ""
_FENCE = re.compile(r"```[a-zA-Z]*\n(.*?)```", re.DOTALL)
_NOT_A_VALUE = object()


def _validate(expected):
    if isinstance(expected, (str, bytes)) or not isinstance(expected, (list, tuple)):
        raise ScorerError("expected must be a list of calls; an empty list means no call should be made.")
    for call in expected:
        if not isinstance(call, dict) or not isinstance(call.get("name"), str) or not call["name"].strip():
            raise ScorerError("each expected call needs a non empty function name.")
        params = call.get("params", {})
        if not isinstance(params, dict):
            raise ScorerError(f"the params of {call['name']!r} must be a mapping of parameter to allowed values.")
        for p, allowed in params.items():
            if not isinstance(allowed, (list, tuple)) or not allowed:
                raise ScorerError(f"{call['name']}.{p} needs a non empty list of allowed values.")
    return expected


def _calls_in(text):
    """The Call nodes in a reply, or None when the text does not parse as calls."""
    try:
        tree = ast.parse(text.strip(), mode="eval").body
    except (SyntaxError, ValueError, RecursionError):
        return None
    nodes = list(tree.elts) if isinstance(tree, (ast.List, ast.Tuple)) else [tree]
    if not all(isinstance(n, ast.Call) for n in nodes):
        return None
    return nodes


def _as_call(node):
    """(name, params) for a call node; params is None when the call can't match a schema (positional arguments,
    `**` unpacking, or a value that is not a literal).
    """
    name = ast.unparse(node.func)
    if node.args:
        return name, None
    params = {}
    for kw in node.keywords:
        if kw.arg is None:
            return name, None
        try:
            params[kw.arg] = ast.literal_eval(kw.value)
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
            params[kw.arg] = _NOT_A_VALUE
    return name, params


def _listed(value, options):
    return any(strict_equal(value, o) for o in options if o != OPTIONAL)


def _matches(predicted, expected, listed=_listed):
    name, params = predicted
    if params is None or name != expected["name"]:
        return False
    allowed = expected.get("params", {})
    if any(p not in allowed for p in params):
        return False
    for p, options in allowed.items():
        required = OPTIONAL not in options
        if p not in params:
            if required:
                return False
            continue
        value = params[p]
        if value is _NOT_A_VALUE or not listed(value, options):
            return False
    return True


def _perfect_matching(predicted, expected, listed=_listed):
    """True when every expected call can take its own predicted call (augmenting paths, so a greedy choice
    can't block a valid one).
    """
    owner = {}

    def place(i, seen):
        for j, p in enumerate(predicted):
            if j in seen or not _matches(p, expected[i], listed):
                continue
            seen.add(j)
            if j not in owner or place(owner[j], seen):
                owner[j] = i
                return True
        return False

    return all(place(i, set()) for i in range(len(expected)))


def score_calls(reply, expected):
    """Mark one item against the expected calls. `scores` is {"correct": 1.0 or 0.0}."""
    require_text(reply, "reply")
    expected = _validate(expected)
    if reply is None or not fold(reply).strip():
        return indeterminate(SCORER, VERSION, "empty_answer")
    if len(reply) > MAX_CHARS:
        return indeterminate(SCORER, VERSION, "too_long")
    blocks = _FENCE.findall(reply)
    text = blocks[-1] if blocks else reply
    nodes = _calls_in(text) or []
    predicted = [_as_call(n) for n in nodes]
    detail = {"predicted_calls": len(predicted), "expected_calls": len(expected)}
    if not expected:
        correct = not nodes
        detail["reason"] = "no_call_made" if correct else "call_made_when_none_expected"
    elif not nodes:
        correct, detail["reason"] = False, "no_call"
    elif len(predicted) != len(expected):
        correct, detail["reason"] = False, "call_count"
    else:
        correct = _perfect_matching(predicted, expected)
        detail["reason"] = "matched" if correct else "no_matching_call"
    return ScoreResult(SCORER, VERSION, STATUS_SCORED, {"correct": 1.0 if correct else 0.0}, None, detail)


def aggregate_calls(results):
    """The share of scored items that were correct, with the reasons for the wrong ones counted."""
    out = dict(aggregate_counts(results), scorer=SCORER, scorer_version=VERSION)
    scored = [r for r in results if r.scored]
    out["correct"] = round(sum(r.scores["correct"] for r in scored) / len(scored), 6) if scored else None
    reasons = {}
    for r in scored:
        reasons[r.detail["reason"]] = reasons.get(r.detail["reason"], 0) + 1
    out["reasons"] = dict(sorted(reasons.items()))
    return out
