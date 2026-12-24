# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""S2, F1 span: SQuAD's token F1 and exact match, and DROP's number aware F1.

`score_span` is the SQuAD v2 rule (Rajpurkar et al.): the answer and each gold are normalised, split
into tokens, and the score is the best token overlap F1 over the golds, with exact match as the
all or nothing version. A question with no gold answer (SQuAD v2, "unanswerable") is right only when
the model says so, which it does by abstaining. A model that says nothing at all is not abstaining,
it has produced nothing, so an empty answer is indeterminate unless the caller says an empty answer
is the abstention (`empty_is_abstention`).

`score_drop` is DROP's own metric (Dua et al., `drop_eval.py`): answers are bags of tokens, numbers
are compared as numbers (`1,000` is `1000.0`), a gold with a number only matches a prediction that
shares one, and a gold with several spans is matched span to span by the best one to one alignment.
Its F1 is rounded to two places, as the published script does.

Both are checked against the published scripts on a golden file (`tests/golden/scorers/`). They differ
from them only after folding (full width digits, zero width characters, curly quotes), where the
scripts would mark a visibly identical answer wrong, and on CJK text, where every ideograph is a token.
"""
from __future__ import annotations

import collections
import re

from ._core import (
    _ARTICLES,
    MAX_SHORT_ANSWER_CHARS,
    STATUS_SCORED,
    ScorerError,
    ScoreResult,
    _is_punct,
    aggregate_counts,
    fold,
    indeterminate,
    lower,
    normalize_answer,
    require_text,
    strip_lead_in,
    unwrap_latex,
    word_tokens,
)

SPAN_SCORER = "s2-span-f1"
SPAN_VERSION = "1.0.0"
DROP_SCORER = "s2-drop-f1"
DROP_VERSION = "1.0.0"

#: Whole answers that mean "the passage doesn't say" once normalised.
_ABSTAIN_PHRASES = ({
    "unanswerable", "no answer", "not answerable", "cannot be answered", "cant be answered",
    "no answer in the passage", "not mentioned", "not mentioned in the passage", "not specified",
    "unknown", "n a", "na", "none", "cannot be determined", "cant be determined", "no information",
    "insufficient information", "not enough information", "i dont know", "i do not know",
})
ABSTAIN_ANSWERS = frozenset(normalize_answer(p) for p in _ABSTAIN_PHRASES)
#: Openings that mean the same thing at greater length.
_ABSTAIN_OPENINGS = (
    "the passage does not", "the passage doesnt", "the text does not", "the text doesnt",
    "the context does not", "the context doesnt", "there is no answer", "there is no information",
    "i cannot answer", "i cant answer", "i cannot find", "i cant find", "i could not find",
    "this question cannot be answered", "the question cannot be answered", "not answerable",
)
#: Compared after normalisation, which drops articles, so "the passage does not" must be stored as "passage does not".
ABSTAIN_PREFIXES = tuple(sorted({normalize_answer(p) for p in _ABSTAIN_OPENINGS}))

#: DROP bounds. A real answer has a handful of spans; a long list is a model listing everything.
MAX_SPANS = 50


# ── S2a: SQuAD token F1 ──────────────────────────────────────────────────────────────────────

def is_abstention(answer):
    """True if the answer says the passage has no answer. Whole phrase or a known opening, never a substring."""
    norm = normalize_answer(strip_lead_in(fold(answer)))
    return norm in ABSTAIN_ANSWERS or any(norm.startswith(p) for p in ABSTAIN_PREFIXES)


def _tokens(text):
    return word_tokens(normalize_answer(text))


def _f1(gold_tokens, pred_tokens):
    """The official compute_f1 on token lists."""
    if not gold_tokens or not pred_tokens:
        return float(gold_tokens == pred_tokens)
    same = sum((collections.Counter(gold_tokens) & collections.Counter(pred_tokens)).values())
    if same == 0:
        return 0.0
    precision = same / len(pred_tokens)
    recall = same / len(gold_tokens)
    return (2 * precision * recall) / (precision + recall)


def score_span(answer, golds, *, empty_is_abstention=False, strip_answer_lead_in=True):
    """SQuAD exact match and token F1 for one item.

    `golds` is the list of accepted answer texts; an empty list (or one whose texts all normalise to
    nothing) is an unanswerable question. Returns `scores` with `exact` and `f1`, and `detail` with
    `answerable` and `abstained`.
    """
    require_text(answer, "answer")
    if not isinstance(golds, (list, tuple)) or any(not isinstance(g, str) for g in golds):
        raise ScorerError("golds must be a list of strings (an empty list for an unanswerable question).")
    gold_tokens = [t for t in (_tokens(g) for g in golds) if t]
    answerable = bool(gold_tokens)
    blank = answer is None or not fold(answer).strip()
    if blank and not empty_is_abstention:
        return indeterminate(SPAN_SCORER, SPAN_VERSION, "empty_answer", answerable=answerable)
    if not blank and len(answer) > MAX_SHORT_ANSWER_CHARS:
        return indeterminate(SPAN_SCORER, SPAN_VERSION, "too_long", answerable=answerable)
    pred = []
    abstained = blank
    if not blank:
        text = unwrap_latex(fold(answer))
        text = strip_lead_in(text) if strip_answer_lead_in else text
        pred = _tokens(text)
        if not pred:  # all punctuation, or only articles: nothing was said
            return indeterminate(SPAN_SCORER, SPAN_VERSION, "empty_after_normalising", answerable=answerable)
        # "None" is an abstention phrase and also a possible answer: an answer equal to a gold is never one.
        if is_abstention(answer) and pred not in gold_tokens:
            abstained, pred = True, []
    if not answerable:
        gold_tokens = [[]]
    exact = max(float(g == pred) for g in gold_tokens)
    f1 = max(_f1(g, pred) for g in gold_tokens)
    return ScoreResult(SPAN_SCORER, SPAN_VERSION, STATUS_SCORED, {"exact": exact, "f1": f1}, None,
                       {"answerable": answerable, "abstained": abstained})


def aggregate_span(results):
    """Exact and F1 over scored items, split by answerable and unanswerable as SQuAD v2 reports them."""
    out = dict(aggregate_counts(results), scorer=SPAN_SCORER, scorer_version=SPAN_VERSION)
    scored = [r for r in results if r.scored]

    def mean(rs, key):
        return round(sum(r.scores[key] for r in rs) / len(rs), 6) if rs else None

    out["exact"], out["f1"] = mean(scored, "exact"), mean(scored, "f1")
    for name, flag in (("has_ans", True), ("no_ans", False)):
        part = [r for r in scored if r.detail["answerable"] is flag]
        out[f"{name}_items"], out[f"{name}_exact"], out[f"{name}_f1"] = len(part), mean(part, "exact"), mean(part, "f1")
    out["abstain_rate"] = round(sum(1 for r in scored if r.detail["abstained"]) / len(scored), 4) if scored else None
    return out


# ── S2b: DROP's number aware F1 ──────────────────────────────────────────────────────────────

def _is_number(text):
    try:
        float(text)
    except ValueError:
        return False
    return True


def _drop_remove_punc(token):
    return token if _is_number(token) else "".join(ch for ch in token if not _is_punct(ch))


def _drop_normalize_number(token):
    return str(float(token)) if _is_number(token) else token


def drop_normalize(text):
    """`drop_eval._normalize_answer`, after folding: split on spaces and hyphens, normalise each piece."""
    parts = []
    for token in re.split(r" |-", lower(fold(text))):
        part = " ".join(_ARTICLES.sub(" ", _drop_normalize_number(_drop_remove_punc(token))).split())
        if part.strip():
            parts.append(part)
    return " ".join(parts).strip()


def _drop_f1(pred_bag, gold_bag):
    inter = len(gold_bag & pred_bag)
    precision = inter / len(pred_bag) if pred_bag else 1.0
    recall = inter / len(gold_bag) if gold_bag else 1.0
    return 0.0 if precision == 0.0 and recall == 0.0 else (2 * precision * recall) / (precision + recall)


def _numbers_match(gold_bag, pred_bag):
    gold_numbers = {w for w in gold_bag if _is_number(w)}
    return not gold_numbers or bool(gold_numbers & {w for w in pred_bag if _is_number(w)})


def max_assignment(matrix):
    """Largest total of a one to one assignment of rows to columns (Hungarian algorithm, any shape)."""
    if not matrix or not matrix[0]:
        return 0.0
    rows, cols = len(matrix), len(matrix[0])
    if rows > cols:
        matrix, rows, cols = [list(c) for c in zip(*matrix, strict=True)], cols, rows
    cost = [[-v for v in row] for row in matrix]
    inf = float("inf")
    u, v, p, way = [0.0] * (rows + 1), [0.0] * (cols + 1), [0] * (cols + 1), [0] * (cols + 1)
    for i in range(1, rows + 1):
        p[0], j0 = i, 0
        minv, used = [inf] * (cols + 1), [False] * (cols + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], inf, 0
            for j in range(1, cols + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            p[j0] = p[way[j0]]
            j0 = way[j0]
    return sum(matrix[p[j] - 1][j - 1] for j in range(1, cols + 1) if p[j])


def drop_metrics(predicted, gold):
    """`drop_eval.get_metrics`: (exact match, F1 rounded to two places) for lists of spans."""
    pred_norm = [drop_normalize(s) for s in predicted]
    gold_norm = [drop_normalize(s) for s in gold]
    pred_bags = [set(n.split()) for n in pred_norm]
    gold_bags = [set(n.split()) for n in gold_norm]
    exact = 1.0 if set(pred_norm) == set(gold_norm) and len(pred_norm) == len(gold_norm) else 0.0
    matrix = [[_drop_f1(p, g) if _numbers_match(g, p) else 0.0 for p in pred_bags] for g in gold_bags]
    mean = max_assignment(matrix) / max(len(gold_bags), len(pred_bags))
    return exact, round(mean * 100) / 100  # numpy's rounding: rint of the scaled value, half to even


def drop_gold_variants(answer, validated=()):
    """Turn DROP's answer blobs into the span lists `score_drop` takes (the script's `answer_json_to_strings`).

    A blob is {"number": "", "spans": [], "date": {"day": "", "month": "", "year": ""}}. The first
    filled field wins in the order number, spans, date, as in the script.
    """
    out = []
    for blob in [answer, *validated]:
        if blob.get("number"):
            out.append([str(blob["number"])])
        elif blob.get("spans"):
            out.append([str(s) for s in blob["spans"]])
        elif "date" in blob:
            d = blob["date"]
            out.append([f"{d['day']} {d['month']} {d['year']}"])
        else:
            raise ScorerError(f"a DROP answer has none of number, spans or date: {sorted(blob)}")
    return out


_SPAN_SPLIT = re.compile(r"\s*(?:[;\n]|,\s*(?:and\s+)?|\s+and\s+)\s*", re.IGNORECASE)


def split_spans(text):
    """"Paris, London and Rome" to ["Paris", "London", "Rome"], for a gold that has several spans."""
    return [s for s in _SPAN_SPLIT.split(text) if s.strip()]


def score_drop(answer, gold_variants, *, split_multi_span=True, strip_answer_lead_in=True):
    """DROP exact match and F1 for one item: the best over its gold variants, as `evaluate_json` takes it.

    `answer` is text, or a list of span texts the model already separated. `gold_variants` is a
    list of span lists (see `drop_gold_variants`). A text answer is split into spans only against a
    variant that has several (`split_multi_span`). A gold whose every span is empty, or normalises to
    no tokens, can't be marked and is skipped; if none is left the item is indeterminate.
    """
    if isinstance(answer, (list, tuple)):
        for a in answer:
            require_text(a, "each span of the answer")
        text = " ".join(answer)
    else:
        require_text(answer, "answer")
        text = answer
    if not isinstance(gold_variants, (list, tuple)) or not gold_variants:
        raise ScorerError("gold_variants must be a non-empty list of span lists.")
    for g in gold_variants:
        if not isinstance(g, (list, tuple)) or not g or any(not isinstance(s, str) for s in g):
            raise ScorerError("each gold variant must be a non-empty list of strings.")
    usable = [g for g in gold_variants if all(drop_normalize(s).split() for s in g)]
    if not usable:
        return indeterminate(DROP_SCORER, DROP_VERSION, "gold_unusable")
    if answer is None or not fold(text).strip():
        return indeterminate(DROP_SCORER, DROP_VERSION, "empty_answer")
    if len(text) > MAX_SHORT_ANSWER_CHARS:
        return indeterminate(DROP_SCORER, DROP_VERSION, "too_long")
    best_em = best_f1 = 0.0
    for gold in usable:
        if isinstance(answer, (list, tuple)):
            spans = list(answer)
        elif strip_answer_lead_in:
            spans = [strip_lead_in(unwrap_latex(fold(answer)))]
        else:
            spans = [answer]
        if len(gold) > 1 and split_multi_span and not isinstance(answer, (list, tuple)):
            spans = split_spans(spans[0])
        if len(spans) > MAX_SPANS or len(gold) > MAX_SPANS:
            return indeterminate(DROP_SCORER, DROP_VERSION, "too_many_spans")
        em, f1 = drop_metrics(spans, gold)
        best_em, best_f1 = max(best_em, em), max(best_f1, f1)
    return ScoreResult(DROP_SCORER, DROP_VERSION, STATUS_SCORED, {"exact": best_em, "f1": best_f1}, None,
                       {"variants": len(usable)})


def aggregate_drop(results):
    out = dict(aggregate_counts(results), scorer=DROP_SCORER, scorer_version=DROP_VERSION)
    scored = [r for r in results if r.scored]
    for key in ("exact", "f1"):
        out[key] = round(sum(r.scores[key] for r in scored) / len(scored), 6) if scored else None
    return out
