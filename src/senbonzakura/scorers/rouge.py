# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""S3, ROUGE 1, 2 and L for summaries.

Our own implementation of ROUGE as the `rouge-score` package defines it (no stemming), so the engine
takes no dependency on it. Counts are clipped (an n-gram repeated in the answer is credited only as
often as the reference has it), precision, recall and F are all reported, and with several references
the best F per type is kept, as the package's `score_multi` does. The tests check it against the
package on a golden file.

The tokeniser is ours, because the package's drops every character outside a to z and 0 to 9: a
Chinese summary has no tokens at all, and "café" becomes "caf". Here a token is a run of letters
or digits in any script, lower cased after NFKC folding, and each CJK character is a token. On text
that is plain ASCII the two tokenisers are identical.

ROUGE L uses a bit parallel longest common subsequence, so a long answer costs time in proportion to its
length and not to the product of the two lengths. Texts past `MAX_LONG_TEXT_CHARS` are indeterminate.

An answer that repeats the source is flagged `echo` when a `source` is given, because copying the
article scores respectably on recall and says nothing about summarising.
"""
from __future__ import annotations

import collections
import re

from ._core import (
    CJK_CLASS,
    MAX_LONG_TEXT_CHARS,
    STATUS_SCORED,
    ScorerError,
    ScoreResult,
    aggregate_counts,
    fold,
    indeterminate,
    require_text,
    require_text_list,
)

SCORER = "s3-rouge"
VERSION = "1.0.0"

TYPES = ("rouge1", "rouge2", "rougeL")
ECHO_SHARE = 0.9
#: Above this share of echoes the corpus score is not quotable.
MAX_ECHO_RATE = 0.10
#: The longest text, in tokens, either side may have. Bounds the LCS work on a script with no spaces.
MAX_TOKENS = 100_000

_TOKEN = re.compile(f"[{CJK_CLASS}]|(?:(?![{CJK_CLASS}])[^\\W_])+")


def tokenize(text):
    return _TOKEN.findall(fold(text).lower())


def _fmeasure(precision, recall):
    return 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0


def _prf(overlap, pred_count, ref_count):
    precision = overlap / max(pred_count, 1)
    recall = overlap / max(ref_count, 1)
    return {"p": precision, "r": recall, "f": _fmeasure(precision, recall)}


def _ngram_counts(tokens, n):
    return collections.Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def lcs_length(a, b):
    """Length of the longest common subsequence of two token lists, by bit parallel dynamic programming."""
    if not a or not b:
        return 0
    masks = {}
    for i, tok in enumerate(a):
        masks[tok] = masks.get(tok, 0) | (1 << i)
    full = (1 << len(a)) - 1
    v = full
    for tok in b:
        m = masks.get(tok, 0)
        u = v & m
        v = ((v + u) | (v & ~m)) & full
    return len(a) - v.bit_count()


def _score_tokens(pred, ref, rouge_type):
    """Both token lists are non empty here: the caller returns indeterminate before it gets this far."""
    if rouge_type == "rougeL":
        return _prf(lcs_length(ref, pred), len(pred), len(ref))
    n = int(rouge_type[5:])
    ref_counts, pred_counts = _ngram_counts(ref, n), _ngram_counts(pred, n)
    overlap = sum(min(c, pred_counts[g]) for g, c in ref_counts.items())
    return _prf(overlap, sum(pred_counts.values()), sum(ref_counts.values()))


def score_rouge(prediction, references, *, types=TYPES, source=None):
    """ROUGE for one item. `scores` is {type: {"p", "r", "f"}}; with several references, the best F per type."""
    for t in types:
        if t not in TYPES:
            raise ScorerError(f"unknown ROUGE type {t!r}; this scorer has {TYPES}.")
    if not types:
        raise ScorerError("types must name at least one of rouge1, rouge2, rougeL.")
    require_text(prediction, "prediction")
    require_text(source, "source")
    references = require_text_list(references, "references")
    if prediction is None or not fold(prediction).strip():
        return indeterminate(SCORER, VERSION, "empty_answer")
    if len(prediction) > MAX_LONG_TEXT_CHARS or any(len(r) > MAX_LONG_TEXT_CHARS for r in references):
        return indeterminate(SCORER, VERSION, "too_long")
    ref_tokens = [t for t in (tokenize(r) for r in references) if t]
    if not ref_tokens:
        return indeterminate(SCORER, VERSION, "gold_unusable")
    pred = tokenize(prediction)
    if not pred:
        return indeterminate(SCORER, VERSION, "empty_after_normalising")
    if len(pred) > MAX_TOKENS or any(len(r) > MAX_TOKENS for r in ref_tokens):
        return indeterminate(SCORER, VERSION, "too_long")
    scores = {}
    for t in types:
        best = None
        for ref in ref_tokens:
            s = _score_tokens(pred, ref, t)
            if best is None or s["f"] > best["f"]:
                best = s
        scores[t] = best
    detail = {"pred_tokens": len(pred), "ref_tokens": len(ref_tokens[0]), "references": len(ref_tokens)}
    if source is not None:
        src = tokenize(source)
        detail["echo"] = bool(src) and lcs_length(src, pred) / len(src) >= ECHO_SHARE
    return ScoreResult(SCORER, VERSION, STATUS_SCORED, scores, None, detail)


def aggregate_rouge(results, *, types=TYPES):
    """Mean precision, recall and F per type over scored items, with how many looked like echoes."""
    out = dict(aggregate_counts(results), scorer=SCORER, scorer_version=VERSION)
    scored = [r for r in results if r.scored]
    for t in types:
        out[t] = {k: round(sum(r.scores[t][k] for r in scored) / len(scored), 6) if scored else None
                  for k in ("p", "r", "f")}
    out["echo_rate"] = round(sum(1 for r in scored if r.detail.get("echo")) / len(scored), 4) if scored else None
    if out["echo_rate"] and out["echo_rate"] > MAX_ECHO_RATE:
        out["not_quotable"] = (f"{out['echo_rate']:.0%} of answers repeat their source almost whole. Copying the "
                               f"article earns ROUGE without summarising it, so the score isn't a summary score.")
    return out
