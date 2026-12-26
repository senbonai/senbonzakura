# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
r"""What the S15 LiveBench scorers share: the pinned upstream, the boxed answer reader and the aggregate.

The S15 scorers port the answer rules of LiveBench (github.com/LiveBench/LiveBench) at commit
`964ac160`. The files they follow are pinned, with SHA-256, in the private rules pin, and each
module docstring names the file it ports.

The boxed answer reader (`\boxed{...}`) ports LiveBench's helper `livebench/process_results/util.py`,
which is pinned with the rules. The instruction following runner files are pinned too, and the
instruction following scorer wraps the engine's own IFEval port (see `livebench_instruction_following`).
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
    r"""The last boxed span in `text`, read as LiveBench's `util.last_boxed_only_string` reads it, or None.

    A `\boxed ` (with a space) is read to the first `$` after the last one, with no braces. Otherwise
    the span runs from the last `\boxed` (or `\fbox`) to its balanced closing brace. A span whose braces
    never balance is None: the model opened a box it did not close. The span has `$` removed and any
    `fbox` rewritten to `boxed`, as upstream does.
    """
    if "\\boxed " in text:
        return "\\boxed " + text.split("\\boxed ")[-1].split("$")[0]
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
                return text[start:i + 1].replace("$", "").replace("fbox", "boxed")
    return None


def boxed_content(text):
    r"""What is inside the last boxed span in `text`, or None if there is no usable box.

    This is upstream's `last_boxed_only_string` followed by its `remove_boxed`. Upstream asserts when
    the span is not `\boxed{...}` (or `\boxed ...`), for example a `\boxed x{a}`. Here that is None,
    which the scorers report as a missing answer, so one odd reply does not stop a run.
    """
    span = last_boxed_only_string(text)
    if span is None:
        return None
    if span.startswith("\\boxed "):
        return span[len("\\boxed "):]
    if span.startswith("\\boxed{") and span.endswith("}"):
        return span[len("\\boxed{"):-1]
    return None


def scored_value(scorer, version, value, **detail):
    """A scored item whose one number is `scores["score"]`."""
    return ScoreResult(scorer, version, STATUS_SCORED, {"score": float(value)}, None, detail)


def aggregate_livebench(results, scorer, version):
    """Items, scored and unscored with reasons, and the mean score over the scored items."""
    out = dict(aggregate_counts(results), scorer=scorer, scorer_version=version)
    values = [r.scores["score"] for r in results if r.scored]
    out["mean_score"] = round(sum(values) / len(values), 6) if values else None
    return out
