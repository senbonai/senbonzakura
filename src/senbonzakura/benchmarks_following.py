# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Running a `constraints` set (IFEval): ask each prompt as written, then mark the reply with scorer S6.

The model is given the prompt exactly as the set has it, in its chat template, with nothing added,
because adding "answer briefly" would change what the instructions mean. Each item carries its
instructions in `meta.instruction_id_list` and their arguments in `meta.kwargs`. A reply that ran
out of the token budget is not marked (its length and ending belong to the budget), and when too many
do the score is not quotable, as for every other generated set.

The headline is prompt level loose accuracy, which is what the leaderboard quotes; the strict figure
and both instruction level figures are in the record beside it.
"""
from __future__ import annotations

from .benchmarks import BenchmarkError, measure, per_item
from .scorers import ifeval as s6


def item_instructions(item):
    """(instruction ids, kwargs) of one item, or a loud error naming the item."""
    meta = item.get("meta") or {}
    ids, kwargs = meta.get("instruction_id_list"), meta.get("kwargs")
    if not isinstance(ids, list) or not ids or not isinstance(kwargs, list) or len(kwargs) != len(ids):
        raise BenchmarkError(f"item {item.get('id')} has no usable instruction list; a constraints set's items "
                             f"carry `meta.instruction_id_list` and a matching `meta.kwargs`.")
    return ids, kwargs


def generate_replies(items, model, tok, device, *, batch, max_new, log=print, runtime="continuous", model_path=None):
    """(replies, cut_off flags) for the items' prompts, as written. Greedy, through the model's chat template."""
    from . import capability

    for it in items:
        item_instructions(it)
    return capability.generate_with_truncation(model, tok, [it["prompt"] for it in items], device, batch=batch,
                                               max_new=max_new, log=log, runtime=runtime, model_path=model_path)


def mark_replies(items, replies, cut_off, *, max_new):
    """The result fields for a set of replies: the four accuracies, each with its interval, and the honesty flags."""
    results = []
    for it, reply, cut in zip(items, replies, cut_off, strict=True):
        ids, kwargs = item_instructions(it)
        try:
            results.append(s6.score_ifeval(reply, ids, kwargs, truncated=bool(cut)))
        except s6.ScorerError as e:
            raise BenchmarkError(f"item {it.get('id')} cannot be marked: {e}") from e
    agg = s6.aggregate_ifeval(results)
    counts = agg["counts"]
    if not counts:
        raise BenchmarkError("every reply was cut off or too long to mark, so there is no score; raise --max-new.")
    out = {"method": "generate", "task": "constraints", "headline": "acc", "max_new": max_new,
           # `acc` is the prompt level LOOSE figure, which the name alone did not say. The strict
           # figure is `prompt_strict`, and both are reported with their intervals.
           "headline_means": "prompt level, loose",
           "scorer": agg["scorer"], "scorer_version": agg["scorer_version"],
           "acc": measure(counts["prompt_loose"], counts["prompts"]),
           "prompt_strict": measure(counts["prompt_strict"], counts["prompts"]),
           "instruction_strict": measure(counts["instruction_strict"], counts["instructions"]),
           "instruction_loose": measure(counts["instruction_loose"], counts["instructions"]),
           "indeterminate": agg["indeterminate"], "indeterminate_reasons": agg["indeterminate_reasons"],
           "indeterminate_rate": agg["indeterminate_rate"], "empty_replies": agg["empty_replies"],
           "language_undecided": agg["language_undecided"], "by_instruction": agg["by_instruction"]}
    # Item by item against `prompt_strict`, the figure a card quotes for this set.
    out["per_item"] = per_item(items, [r.scores["prompt_strict"] == 1.0 if r.scored else None for r in results])
    if "not_quotable" in agg:
        out["not_quotable"] = agg["not_quotable"].replace("Raise the budget", f"Raise --max-new (it was {max_new})")
    return out


def score_constraint_set(record, items, model, tok, device, *, batch, max_new, log=print,
                         runtime="continuous", model_path=None, generate=None):
    """Generate and mark a whole constraints set.

    `generate`, when given, is a `prompts -> (replies, cut-off flags)` function that replaces the
    transformers generation (see `score_maths_set`).
    """
    if generate is None:
        replies, cut_off = generate_replies(items, model, tok, device, batch=batch, max_new=max_new, log=log,
                                            runtime=runtime, model_path=model_path)
    else:
        for it in items:
            item_instructions(it)
        replies, cut_off = generate([it["prompt"] for it in items])
    return mark_replies(items, replies, cut_off, max_new=max_new)
