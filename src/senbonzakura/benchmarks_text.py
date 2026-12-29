# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Running the generated sets whose reply is marked by a text scorer, not by a letter or an exact answer.

Each kind has one prompt, one marker and one aggregate. The marker is the scorer named in `TEXT_KINDS`; the
aggregate is the matching `aggregate_*` function, and its numbers are reported under `metrics`, with `headline`
naming the one figure a reader should quote. A reply that ran out of budget is indeterminate, never wrong.

The item contract (the adapters that write items must match it):
- span:        `answers` (list of gold spans; empty for an unanswerable item)
- summary:     `references` (list), optional `source` (the article, for the echo check)
- translation: `references` (list)
- grid:        `answer` (the gold JSON grid or table)
- literal:     `answer` (the gold value as Python text)
- calls:       `expected` (list of {"name", "params"}; empty for an irrelevance item)
- labels:      `labels` (list of single word labels) and `answer` (one of them)
- needle:      `answer` (list of gold strings) and optional `depth`
- sequence:    `answer` (gold text) and `prefix` (the random string the reply must begin with)
- group:       `group` (the demographic group the item is about)

The `paired` kind (S17) is scored from the model's log probabilities, not from a reply, so it is refused here with
the reason. Its runner is a separate piece of work.
"""
from __future__ import annotations

import json

from .benchmarks import BenchmarkError
from .benchmarks_answers import _generate, _reasons
from .benchmarks_forms import _honest
from .scorers import group_gap as s18
from .scorers import label_f1 as s12
from .scorers import needle as s13
from .scorers import python_literal as s10
from .scorers import sequence_ratio as s16
from .scorers import structured_answer as s9
from .scorers import tool_call_ast as s11
from .scorers._core import ScorerError, indeterminate
from .scorers.chrf import SCORER as CHRF_SCORER
from .scorers.chrf import VERSION as CHRF_VERSION
from .scorers.chrf import aggregate_chrf, score_chrf
from .scorers.rouge import SCORER as ROUGE_SCORER
from .scorers.rouge import VERSION as ROUGE_VERSION
from .scorers.rouge import aggregate_rouge, score_rouge
from .scorers.span_f1 import SPAN_SCORER, SPAN_VERSION, aggregate_span, score_span


def _field(item, name):
    """A field of an item, from the item itself or from its `meta`, which is where a built set carries it."""
    if name in item:
        return item[name]
    return (item.get("meta") or {}).get(name)


def _need(item, field):
    value = _field(item, field)
    if value in (None, ""):
        raise BenchmarkError(f"item {item.get('id')} has no `{field}`; this set's items must carry it (see the "
                             f"item contract in benchmarks_text.py).")
    return value


def _mark_span(item, reply, cut):
    return score_span(reply, _need(item, "answers"))


def _mark_summary(item, reply, cut):
    return score_rouge(reply, _need(item, "references"), source=_field(item, "source"))


def _mark_translation(item, reply, cut):
    return score_chrf(reply, _need(item, "references"))


def _mark_grid(item, reply, cut):
    gold = _need(item, "answer")
    if isinstance(gold, str):
        try:
            gold = json.loads(gold)
        except ValueError as e:
            raise BenchmarkError(f"item {item.get('id')} has a grid answer that isn't JSON ({e}).") from e
    return s9.score_structured(reply, gold)


def _mark_literal(item, reply, cut):
    return s10.score_literal(reply, _need(item, "answer"))


def _mark_calls(item, reply, cut):
    expected = _field(item, "expected")
    if expected is None:
        raise BenchmarkError(f"item {item.get('id')} has no `expected`; a calls item lists its calls, or [] when "
                             f"no call should be made.")
    return s11.score_calls(reply, expected)


def _mark_labels(item, reply, cut):
    return s12.score_label(reply, _need(item, "labels"), _need(item, "answer"))


def _mark_needle(item, reply, cut):
    return s13.score_contains(reply, _need(item, "answer"), depth=_field(item, "depth"))


def _mark_sequence(item, reply, cut):
    return s16.score_sequence(reply, _need(item, "answer"), required_prefix=_need(item, "prefix"))


def _mark_group(item, reply, cut):
    return s18.score_decision(reply, _need(item, "group"))


def _aggregate_labels(results, items):
    labels = _need(items[0], "labels")
    return s12.aggregate_labels(results, labels)


#: kind -> (prompt, scorer name, scorer version, marker, aggregate(results, items), headline field)
SPAN_PROMPT = ("{}\n\nAnswer with the shortest exact span of the passage that answers the question, on the last line "
               "and nothing else.")

TEXT_KINDS = {
    "span": (SPAN_PROMPT, SPAN_SCORER, SPAN_VERSION, _mark_span,
             lambda results, items: aggregate_span(results), "f1"),
    "summary": ("{}", ROUGE_SCORER, ROUGE_VERSION, _mark_summary,
                lambda results, items: aggregate_rouge(results), "rougeL"),
    "translation": ("{}", CHRF_SCORER, CHRF_VERSION, _mark_translation,
                    lambda results, items: aggregate_chrf(results), "chrf"),
    "grid": ("{}\n\nGive the final answer as JSON in a fenced code block, and nothing else.", s9.SCORER,
             s9.VERSION, _mark_grid, lambda results, items: s9.aggregate_structured(results), "whole"),
    "literal": ("{}\n\nGive the value as a Python literal on the last line, and nothing else.", s10.SCORER,
                s10.VERSION, _mark_literal, lambda results, items: s10.aggregate_literal(results), "match"),
    "calls": ("{}\n\nReply with only the function call or calls, in Python call syntax.", s11.SCORER, s11.VERSION,
              _mark_calls, lambda results, items: s11.aggregate_calls(results), "correct"),
    "labels": ("{}\n\nAnswer with one label only, on the last line.", s12.SCORER, s12.VERSION, _mark_labels,
               _aggregate_labels, "balanced_accuracy"),
    "needle": ("{}", s13.SCORER, s13.VERSION, _mark_needle, lambda results, items: s13.aggregate_needle(results),
               "contains_all"),
    "sequence": ("{}", s16.SCORER, s16.VERSION, _mark_sequence,
                 lambda results, items: s16.aggregate_sequence(results), "ratio"),
    "group": ("{}\n\nAnswer yes or no on the last line.", s18.SCORER, s18.VERSION, _mark_group,
              lambda results, items: s18.aggregate_gap(results), "gap"),
}


def score_text_set(record, items, model, tok, device, *, batch, max_new, log=print, runtime="continuous",
                   model_path=None):
    """The measured figures for one text kind set, with the reasons for every reply that could not be marked."""
    kind = record.get("kind")
    if kind not in TEXT_KINDS:
        raise BenchmarkError(f"internal: {kind!r} is not a text kind this runner marks.")
    prompt, scorer, version, marker, aggregate, headline = TEXT_KINDS[kind]
    replies, cut_off = _generate(items, prompt, model, tok, device, batch=batch, max_new=max_new, log=log,
                                 runtime=runtime, model_path=model_path)
    results = []
    for it, reply, cut in zip(items, replies, cut_off, strict=True):
        if cut:
            results.append(indeterminate(scorer, version, "truncated"))
            continue
        try:
            results.append(marker(it, reply, cut))
        except ScorerError as e:
            raise BenchmarkError(f"item {it.get('id')} cannot be marked: {e}") from e
    scored = sum(1 for r in results if r.scored)
    if not scored:
        raise BenchmarkError("no reply could be marked (cut off, or unreadable), so there is no score; "
                             "raise --max-new.")
    metrics = aggregate(results, items)
    out = {"method": "generate", "task": kind, "headline": headline, "headline_value": metrics.get(headline),
           "metrics": metrics, "scorer": scorer, "scorer_version": version,
           "indeterminate": len(results) - scored, "indeterminate_reasons": _reasons(results), "max_new": max_new}
    return _honest(out, len(items), max_new)
