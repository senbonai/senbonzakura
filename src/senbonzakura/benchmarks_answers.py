# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
r"""Running an `alias` set (short factual answers, scorer S1) and a `maths` set (LaTeX answers, scorer S5).

An `alias` item lists its accepted answers in `meta.aliases`; the reply is right when its last line is one of
them after the published normalisation (S1's `exact` rule, the one to quote). A `maths` item's answer is the
gold final answer; the reply is marked by S5 from its last `\boxed{...}` (or its final answer line), and a
maths prompt asks for the boxed form so that the answer can be read. Both send the prompt as written, in the
model's chat template, and mark a reply that ran out of the budget as indeterminate, never as wrong.
"""
from __future__ import annotations

from .benchmarks import BenchmarkError, measure, per_item
from .benchmarks_forms import _honest
from .scorers import alias as s1
from .scorers import math_equiv as s5
from .scorers._core import ScorerError, indeterminate

#: Asks for the answer alone on the last line, as the `exact` task does.
ALIAS_PROMPT = "{}\n\nAnswer as briefly as possible, on the last line and nothing else."
#: Asks for the boxed final answer that S5 reads.
MATHS_PROMPT = "{}\n\nGive the final answer in \\boxed{{}}."


def _generate(items, prompt, model, tok, device, *, batch, max_new, log, runtime="continuous", model_path=None):
    from . import capability

    prompts = [prompt.format(it["prompt"]) for it in items]
    return capability.generate_with_truncation(model, tok, prompts, device, batch=batch, max_new=max_new, log=log,
                                               runtime=runtime, model_path=model_path)


def _aliases(item):
    aliases = (item.get("meta") or {}).get("aliases")
    if not isinstance(aliases, list) or not aliases:
        raise BenchmarkError(f"item {item.get('id')} has no accepted answers; an alias set's items carry "
                             f"`meta.aliases`, a non-empty list.")
    return aliases


def _finish(out, results, scorer, version, items, max_new):
    scored = sum(1 for r in results if r.scored)
    if not scored:
        raise BenchmarkError(
            "no reply could be marked (cut off, or unreadable), so there is no score; raise --max-new."
        )
    right = sum(1 for r in results if r.scored and r.scores["match"] == 1.0)
    out.update({"scorer": scorer, "scorer_version": version, "indeterminate": len(results) - scored,
                "indeterminate_reasons": _reasons(results), "acc": measure(right, scored),
                "per_item": per_item(items, [r.scores["match"] == 1.0 if r.scored else None for r in results])})
    return _honest(out, len(items), max_new)


def _reasons(results):
    reasons = {}
    for r in results:
        if not r.scored:
            reasons[r.reason] = reasons.get(r.reason, 0) + 1
    return dict(sorted(reasons.items()))


def score_alias_set(record, items, model, tok, device, *, batch, max_new, log=print,
                    runtime="continuous", model_path=None):
    """Accuracy over an `alias` set, marked by S1's exact rule."""
    replies, cut_off = _generate(items, ALIAS_PROMPT, model, tok, device, batch=batch, max_new=max_new, log=log,
                                 runtime=runtime, model_path=model_path)
    results = []
    for it, reply, cut in zip(items, replies, cut_off, strict=True):
        aliases = _aliases(it)
        if cut:
            results.append(indeterminate(s1.SCORER, s1.VERSION, "truncated", verdict="indeterminate"))
            continue
        try:
            results.append(s1.score_alias(reply, aliases, mode="exact", answer_line="last"))
        except ScorerError as e:
            raise BenchmarkError(f"item {it.get('id')} cannot be marked: {e}") from e
    out = {"method": "generate", "task": "alias", "headline": "acc", "max_new": max_new}
    return _finish(out, results, s1.SCORER, s1.VERSION, items, max_new)


def score_maths_set(record, items, model, tok, device, *, batch, max_new, log=print,
                    runtime="continuous", model_path=None, generate=None):
    """Accuracy over a `maths` set, marked by S5 against each item's gold final answer.

    `generate`, when given, is a `prompts -> (replies, cut-off flags)` function that replaces the
    transformers generation. The llama.cpp route passes one, so both routes mark identically.
    """
    if generate is None:
        replies, cut_off = _generate(items, MATHS_PROMPT, model, tok, device, batch=batch, max_new=max_new,
                                     log=log, runtime=runtime, model_path=model_path)
    else:
        replies, cut_off = generate([MATHS_PROMPT.format(it["prompt"]) for it in items])
    results = []
    for it, reply, cut in zip(items, replies, cut_off, strict=True):
        gold = it.get("answer")
        try:
            results.append(s5.score_math(reply, gold, truncated=bool(cut)))
        except ScorerError as e:
            raise BenchmarkError(f"item {it.get('id')} cannot be marked: {e}") from e
    out = {"method": "generate", "task": "maths", "headline": "acc", "max_new": max_new}
    return _finish(out, results, s5.SCORER, s5.VERSION, items, max_new)
