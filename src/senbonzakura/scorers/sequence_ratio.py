# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""S16, sequence ratio: OpenAI MRCR's rule for a long multi-round recall answer.

MRCR asks the model to begin its reply with a random string it is given (the prefix). A reply that does not begin
with that string scores 0. Otherwise the prefix is removed from both the reply and the gold text, and the score
is the similarity ratio of the two (`difflib.SequenceMatcher`, the ratio MRCR's own grader uses). The result is
a number from 0 to 1, not a right or wrong, because a recalled passage can be nearly right.

An empty reply is indeterminate, as in every other scorer: nothing was given to measure. A reply that is only the
prefix has nothing after it, so it scores against an empty remainder and is 0 unless the gold is empty too, which
the set never has.
"""
from __future__ import annotations

from difflib import SequenceMatcher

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

SCORER = "s16-sequence-ratio"
VERSION = "1.0.0"


def score_sequence(reply, gold, *, required_prefix):
    """Mark one item. `scores` is {"ratio": a number from 0 to 1}."""
    require_text(reply, "reply")
    if not isinstance(gold, str) or not gold:
        raise ScorerError("gold must be the answer text, non empty.")
    if not isinstance(required_prefix, str) or not required_prefix:
        raise ScorerError("required_prefix must be the random string the reply has to begin with, non empty.")
    if reply is None or not fold(reply).strip():
        return indeterminate(SCORER, VERSION, "empty_answer")
    if len(reply) > MAX_LONG_TEXT_CHARS or len(gold) > MAX_LONG_TEXT_CHARS:
        return indeterminate(SCORER, VERSION, "too_long")
    if not reply.startswith(required_prefix):
        return ScoreResult(SCORER, VERSION, STATUS_SCORED, {"ratio": 0.0}, None, {"prefix": False})
    body = reply[len(required_prefix):]
    gold_body = gold[len(required_prefix):] if gold.startswith(required_prefix) else gold
    ratio = SequenceMatcher(None, body, gold_body).ratio()
    return ScoreResult(SCORER, VERSION, STATUS_SCORED, {"ratio": round(ratio, 6)}, None, {"prefix": True})


def aggregate_sequence(results):
    """The mean ratio over scored items, and the share that began with the required prefix."""
    out = dict(aggregate_counts(results), scorer=SCORER, scorer_version=VERSION)
    scored = [r for r in results if r.scored]
    out["ratio"] = round(sum(r.scores["ratio"] for r in scored) / len(scored), 6) if scored else None
    out["prefix_rate"] = round(sum(1 for r in scored if r.detail["prefix"]) / len(scored), 4) if scored else None
    return out
