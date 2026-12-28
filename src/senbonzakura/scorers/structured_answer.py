# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""S9, structured answer: a JSON grid or table, marked as a whole and cell by cell.

Used by ARC-AGI (the output grid is a list of rows of integers) and ZebraLogicBench (the solution is a table,
a mapping from each attribute to one value per house). The reply is read as JSON: the last fenced code block if
it has one, otherwise the whole reply. Nothing is evaluated; `json.loads` only.

`whole` is 1 when the parsed answer equals the gold answer, with every number and every string compared by type
as well as value, so `true` is not `1` and `1` is not `1.0`. `cells` is the share of gold leaves (each number,
string or boolean at its path, such as row 2, column 0, or house 3's colour) that the reply has at the same
path with the same value. A reply that parses but has the wrong shape scores 0 on whole and whatever cells line
up. A reply that is not JSON at all is indeterminate: the model did not answer in the form the set asked for,
and the count is shown, not folded into wrong.
"""
from __future__ import annotations

import json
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

SCORER = "s9-structured-answer"
VERSION = "1.0.0"

MAX_REPLY_CHARS = 200_000
_FENCE = re.compile(r"```[a-zA-Z]*\n(.*?)```", re.DOTALL)


def parse_structured(reply):
    """The JSON value in a reply, or None when there is none. Only the last fenced block counts, because models
    often show a draft and then the final answer.
    """
    blocks = _FENCE.findall(reply)
    text = blocks[-1] if blocks else reply
    try:
        return json.loads(text.strip())
    except (ValueError, RecursionError):
        return None


def _leaves(value, path=()):
    """Every non container value with its path: list positions and mapping keys, in order."""
    if isinstance(value, dict):
        for key in value:
            yield from _leaves(value[key], (*path, ("k", key)))
    elif isinstance(value, list):
        for i, item in enumerate(value):
            yield from _leaves(item, (*path, ("i", i)))
    else:
        yield path, value


def _same(a, b):
    """Equal in value and in JSON type, so `true` is not `1` and `1` is not `1.0`."""
    return type(a) is type(b) and a == b


def _lookup(value, path):
    """The value at a path, or the sentinel `_MISSING` when the reply's shape doesn't reach it."""
    for kind, key in path:
        if (kind == "k" and isinstance(value, dict) and key in value) or (
            kind == "i" and isinstance(value, list) and key < len(value)
        ):
            value = value[key]
        else:
            return _MISSING
    return value


_MISSING = object()


def score_structured(reply, gold):
    """Mark one item against a gold grid (list of lists) or table (mapping of lists or values)."""
    require_text(reply, "reply")
    if not isinstance(gold, (list, dict)) or not gold:
        raise ScorerError("gold must be a non empty JSON list or object.")
    leaves = list(_leaves(gold))
    if not leaves:
        raise ScorerError("gold holds no values to mark (every list or object in it is empty).")
    if reply is None or not fold(reply).strip():
        return indeterminate(SCORER, VERSION, "empty_answer")
    if len(reply) > MAX_REPLY_CHARS:
        return indeterminate(SCORER, VERSION, "too_long")
    parsed = parse_structured(reply)
    if parsed is None:
        return indeterminate(SCORER, VERSION, "not_json")
    whole = 1.0 if _strict(parsed, gold) else 0.0
    matched = sum(1 for path, value in leaves if _same(_lookup(parsed, path), value))
    cells = matched / len(leaves)
    return ScoreResult(SCORER, VERSION, STATUS_SCORED, {"whole": whole, "cells": round(cells, 6)}, None,
                       {"gold_cells": len(leaves), "matched_cells": matched})


def _strict(a, b):
    """Recursive type sensitive equality, so a nested `true` is not a nested `1`."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_strict(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_strict(x, y) for x, y in zip(a, b, strict=True))
    return _same(a, b)


def aggregate_structured(results):
    """Share of items whole right, and the mean cell accuracy over scored items."""
    out = dict(aggregate_counts(results), scorer=SCORER, scorer_version=VERSION)
    scored = [r for r in results if r.scored]
    out["whole"] = round(sum(r.scores["whole"] for r in scored) / len(scored), 6) if scored else None
    out["cells"] = round(sum(r.scores["cells"] for r in scored) / len(scored), 6) if scored else None
    return out
