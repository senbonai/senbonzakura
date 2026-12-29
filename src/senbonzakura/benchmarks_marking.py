# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Marking for a set whose items are not all marked the same way.

Humanity's Last Exam mixes multiple choice questions, answered by a letter, with short answer
questions, answered by a phrase. The catalogue calls such a set `mixed`, and each item says how it is
marked in `meta.grader`: `letter` or `exact`. Both are marked by code with no model in the loop, with
the `multiple-choice` and `exact` tasks `capability` already defines, so the rules are the ones every
other generated set uses. The score is over every item that could be marked, and the two groups are
also reported apart, because a model can be good at one and poor at the other.
"""
from __future__ import annotations

from .benchmarks import _MARKS, BenchmarkError, measure, per_item

#: Which `capability` task marks each kind of item.
GRADER_TASKS = {"letter": "multiple-choice", "exact": "exact"}


def split_by_grader(items):
    """{grader: [items]} in file order. An item with no known grader is a loud error, never a guess."""
    groups = {}
    for it in items:
        grader = (it.get("meta") or {}).get("grader")
        if grader not in GRADER_TASKS:
            raise BenchmarkError(
                f"item {it.get('id')} says it is marked by {grader!r}; a mixed set's items say `letter` or `exact`.")
        groups.setdefault(grader, []).append(it)
    return groups


def score_mixed_set(record, items, model, tok, device, *, batch, max_new, log=print,
                    runtime="continuous", model_path=None):
    """Accuracy over a set whose items carry their own marking rule, with the two rules also apart."""
    from . import capability

    verdicts = {}
    groups = split_by_grader(items)
    for grader, group in groups.items():
        task = capability.get_task(GRADER_TASKS[grader])
        prompts = [task.prompt.format(it["prompt"]) for it in group]
        gens, truncated = capability.generate_with_truncation(model, tok, prompts, device, batch=batch,
                                                              max_new=max_new, log=log,
                                                              runtime=runtime, model_path=model_path)
        verdicts[grader] = capability.grade(gens, [it.get("answer") for it in group], truncated,
                                            task=GRADER_TASKS[grader])
    every = [v for vs in verdicts.values() for v in vs]
    right, wrong = every.count("correct"), every.count("wrong")
    if not right + wrong:
        raise BenchmarkError("every answer was indeterminate (truncated or unreadable), so there is no score; "
                             "raise --max-new.")
    out = {"method": "generate", "task": "mixed", "headline": "acc", "max_new": max_new,
           "indeterminate": every.count("indeterminate"), "acc": measure(right, right + wrong),
           "by_grader": {}}
    for grader, vs in verdicts.items():
        r, w = vs.count("correct"), vs.count("wrong")
        out["by_grader"][grader] = {"items": len(vs), "indeterminate": vs.count("indeterminate"),
                                    "acc": measure(r, r + w) if r + w else None}
    marked = [(it, v) for grader, group in groups.items() for it, v in zip(group, verdicts[grader], strict=True)]
    out["per_item"] = per_item([it for it, _ in marked], [_MARKS[v] for _, v in marked])
    out["indeterminate_rate"] = round(out["indeterminate"] / len(items), 4)
    if out["indeterminate_rate"] > capability.MAX_INDETERMINATE:
        out["not_quotable"] = (f"{out['indeterminate_rate']:.0%} of answers ran out of the {max_new} token budget "
                               f"or could not be read, above the {capability.MAX_INDETERMINATE:.0%} limit, so the "
                               f"score is for an easier subset than was asked. Raise --max-new and run again.")
    return out
