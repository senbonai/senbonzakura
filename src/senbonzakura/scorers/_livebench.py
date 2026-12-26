# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""What the S15 LiveBench scorers share: the pinned upstream, the boxed answer reader and the aggregate.

The S15 scorers port the answer rules of LiveBench (github.com/LiveBench/LiveBench) at commit
`964ac160`. The files they follow are pinned, with SHA-256, in the private rules pin, and each
module docstring names the file it ports.

The boxed answer reader (`\\boxed{...}`) is LiveBench's helper `livebench/process_results/util.py`,
which is NOT in the pin. Its behaviour here is the public convention the helper follows (the
balanced brace span from the last `\\boxed` or `\\fbox`, with the wrapper taken off). Where the
helper's behaviour was needed and not pinned, the module says so.
"""
from __future__ import annotations

from ._core import (
    MAX_LONG_TEXT_CHARS,
    STATUS_SCORED,
    ScorerError,
    ScoreResult,
    aggregate_counts,
    require_text,
)

UPSTREAM = "LiveBench 964ac160"

#: An answer longer than this is not a short answer. The S15 scorers refuse it as `too_long`, as the
#: long text scorers do, so a pasted essay can't cost unbounded regex time.
MAX_ANSWER_CHARS = MAX_LONG_TEXT_CHARS


def require_gold(value, what):
    """The gold answer: non-blank text. A blank gold is a bug upstream, so it stops the run."""
    if not isinstance(value, str) or not value.strip():
        raise ScorerError(f"{what} must be non-blank text.")
    return value


def answer_text(answer):
    """The reply as text. None (the model produced nothing) is an empty reply."""
    return require_text(answer, "answer") or ""


def last_boxed_only_string(text):
    """The balanced `\\boxed{...}` (or `\\fbox{...}`) span that comes last in `text`, or None.

    A span whose braces never balance is None: the model opened a box it did not close.
    """
    start = text.rfind("\\boxed")
    if start < 0:
        start = text.rfind("\\fbox")
        if start < 0:
            return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def boxed_content(text):
    """What is inside the last complete box in `text`, or None if there is no complete box.

    A `\\fbox{...}` span is read by its braces, the same as `\\boxed{...}`. The helper LiveBench uses for
    it is not in the pinned files, so its own handling of a `\\fbox` is not known. Differential checks
    against the pinned upstream rules differed only on this form, which is why it is named here.
    """
    span = last_boxed_only_string(text)
    if span is None:
        return None
    return span[span.index("{") + 1:-1]


def scored_value(scorer, version, value, **detail):
    """A scored item whose one number is `scores["score"]`."""
    return ScoreResult(scorer, version, STATUS_SCORED, {"score": float(value)}, None, detail)


def aggregate_livebench(results, scorer, version):
    """Items, scored and unscored with reasons, and the mean score over the scored items."""
    out = dict(aggregate_counts(results), scorer=scorer, scorer_version=version)
    values = [r.scores["score"] for r in results if r.scored]
    out["mean_score"] = round(sum(values) / len(values), 6) if values else None
    return out
