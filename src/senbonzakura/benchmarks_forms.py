# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Running a `schema` set (JSONSchemaBench) and a `phrases` set (FaithEval's passage questions).

A `schema` item's answer is the JSON Schema the reply must satisfy, marked by scorer S7. A `phrases`
item is right when the reply holds any phrase in `meta.accept` as whole words, or every phrase in
`meta.all_of`: the reply has to say there's no answer, or that the passage disagrees with itself.
Both send the prompt as written, in the model's chat template, and mark a reply that ran out of the
budget as indeterminate.
"""
from __future__ import annotations

import re

from ._lazyre import LazyPattern
from .benchmarks import BenchmarkError, measure, per_item
from .scorers import json_schema as s7
from .scorers._core import fold

MAX_INDETERMINATE = 0.10
_THINK = LazyPattern(r"\A.*</think>", re.DOTALL)


def _generate(items, model, tok, device, *, batch, max_new, log, runtime="continuous", model_path=None):
    from . import capability

    return capability.generate_with_truncation(model, tok, [it["prompt"] for it in items], device, batch=batch,
                                               max_new=max_new, log=log, runtime=runtime, model_path=model_path)


def _phrases(item):
    meta = item.get("meta") or {}
    accept, all_of = meta.get("accept"), meta.get("all_of") or []
    for value in (accept, all_of):
        if not isinstance(value, list) or not all(isinstance(p, str) and p.strip() for p in value):
            raise BenchmarkError(f"item {item.get('id')} has no usable phrase list in `meta.accept` or `meta.all_of`.")
    if not accept:
        raise BenchmarkError(f"item {item.get('id')} accepts no phrase at all, so no reply could be right.")
    return accept, all_of


def _words(text):
    return " ".join(fold(text).casefold().split())


def holds(reply, phrase):
    """True when `phrase` is in `reply` as whole words."""
    return re.search(rf"(?<!\w){re.escape(_words(phrase))}(?!\w)", reply) is not None


def mark_phrases(reply, accept, all_of=()):
    """True when the reply holds one of `accept`, or every one of `all_of`. A think block is not the answer."""
    said = _words(_THINK.sub("", reply))
    if any(holds(said, p) for p in accept):
        return True
    return bool(all_of) and all(holds(said, p) for p in all_of)


def score_phrase_set(record, items, model, tok, device, *, batch, max_new, log=print,
                     runtime="continuous", model_path=None):
    """Accuracy over a `phrases` set."""
    lists = [_phrases(it) for it in items]
    replies, cut_off = _generate(items, model, tok, device, batch=batch, max_new=max_new, log=log,
                                 runtime=runtime, model_path=model_path)
    marks = [mark_phrases(reply, accept, all_of)
             for reply, cut, (accept, all_of) in zip(replies, cut_off, lists, strict=True) if not cut]
    if not marks:
        raise BenchmarkError("every reply was cut off, so there is no score; raise --max-new.")
    out = {"method": "generate", "task": "phrases", "headline": "acc", "max_new": max_new,
           "indeterminate": len(items) - len(marks), "acc": measure(sum(marks), len(marks))}
    graded = iter(marks)
    out["per_item"] = per_item(items, [None if cut else next(graded) for cut in cut_off])
    return _honest(out, len(items), max_new)


def score_schema_set(record, items, model, tok, device, *, batch, max_new, log=print,
                     runtime="continuous", model_path=None):
    """The share of replies that satisfy their item's schema."""
    replies, cut_off = _generate(items, model, tok, device, batch=batch, max_new=max_new, log=log,
                                 runtime=runtime, model_path=model_path)
    results = []
    for it, reply, cut in zip(items, replies, cut_off, strict=True):
        try:
            results.append(s7.score_schema(reply, it.get("answer"), truncated=bool(cut)))
        except s7.ScorerError as e:
            raise BenchmarkError(f"item {it.get('id')} cannot be marked: {e}") from e
    agg = s7.aggregate_schema(results)
    if not agg["scored"]:
        raise BenchmarkError(
            "no reply could be marked (cut off, or schemas that can't be checked), so there is no score."
        )
    out = {"method": "generate", "task": "schema", "headline": "acc", "max_new": max_new,
           "scorer": agg["scorer"], "scorer_version": agg["scorer_version"],
           "indeterminate": agg["indeterminate"], "indeterminate_reasons": agg["indeterminate_reasons"],
           "not_json": agg["not_json"], "acc": measure(agg["correct"], agg["scored"])}
    out["per_item"] = per_item(items, [r.scores["valid"] == 1.0 if r.scored else None for r in results])
    return _honest(out, len(items), max_new)


def _honest(out, total, max_new):
    """Add the indeterminate share, and the reason the figure can't be quoted when it is too high."""
    out["indeterminate_rate"] = round(out["indeterminate"] / total, 4)
    if out["indeterminate_rate"] > MAX_INDETERMINATE:
        out["not_quotable"] = (f"{out['indeterminate_rate']:.0%} of replies couldn't be marked (the budget was "
                               f"{max_new} tokens), above the {MAX_INDETERMINATE:.0%} limit, so the score is for an "
                               f"easier subset than was asked.")
    return out
