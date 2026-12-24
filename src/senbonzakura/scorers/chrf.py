# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""S4, chrF and chrF++ for translation.

chrF (Popovic 2015) is an F score over character n-grams, with recall weighted twice as heavily as
precision (beta 2); chrF++ (Popovic 2017) adds word unigrams and bigrams. This is the sacreBLEU
implementation, port for port: characters are counted with whitespace removed, orders 1 to 6, words
are split on spaces with one leading or trailing punctuation mark separated, orders are averaged
over the ones both sides have, and the corpus score sums the n-gram counts of every segment before
taking the F score (it is not the mean of segment scores). The tests check it against sacreBLEU on a
golden file. Scores here run from 0 to 1; sacreBLEU's run from 0 to 100.

Two differences from sacreBLEU, both about hostile or sloppy input. Text is folded to NFC with
invisible characters removed first, so a zero width space can't split an n-gram and a decomposed
accent equals its composed form. And because recall counts for four times what precision does, a
long answer that contains the reference earns real credit; each result carries `length_ratio`
(answer characters over the longest reference's), and the aggregate reports how many items ran
past three times the reference.
"""
from __future__ import annotations

import collections
import unicodedata

from ._core import (
    _DROPPED_CATEGORIES,
    MAX_LONG_TEXT_CHARS,
    STATUS_SCORED,
    ScorerError,
    ScoreResult,
    aggregate_counts,
    indeterminate,
    require_text,
    require_text_list,
)

SCORER = "s4-chrf"
VERSION = "1.0.0"

CHAR_ORDER = 6
BETA = 2
OVER_LONG_RATIO = 3.0
#: Above this share of over long answers the corpus score is not quotable: recall counts four times precision.
MAX_OVER_LONG_RATE = 0.10
_PUNCTS = frozenset("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")


def clean(text):
    """NFC, with control and format characters removed (whitespace stays)."""
    s = unicodedata.normalize("NFC", text)
    return "".join(ch for ch in s if ch.isspace() or unicodedata.category(ch) not in _DROPPED_CATEGORIES)


def _words(sent):
    out = []
    for w in sent.split():
        if len(w) == 1:
            out.append(w)
        elif w[-1] in _PUNCTS:
            out += [w[:-1], w[-1]]
        elif w[0] in _PUNCTS:
            out += [w[0], w[1:]]
        else:
            out.append(w)
    return out


def _all_ngrams(text, word_order):
    squeezed = "".join(text.split())
    counters = [collections.Counter(squeezed[i:i + n] for i in range(len(squeezed) - n + 1))
                for n in range(1, CHAR_ORDER + 1)]
    words = _words(text)
    counters.extend(collections.Counter(" ".join(words[i:i + n]) for i in range(len(words) - n + 1))
                    for n in range(1, word_order + 1))
    return counters


def _match_stats(hyp, ref):
    match = hyp_count = 0
    for g, c in hyp.items():
        hyp_count += c
        if g in ref:
            match += min(c, ref[g])
    return [hyp_count if ref else 0, sum(ref.values()), match]


def _f_score(stats, order):
    """SacreBLEU's `_compute_f_score` with its default (effective order) smoothing, on a 0 to 1 scale."""
    factor = BETA ** 2
    avg_p = avg_r = 0.0
    effective = 0
    for i in range(order):
        n_hyp, n_ref, n_match = stats[3 * i:3 * i + 3]
        if n_hyp > 0 and n_ref > 0:
            avg_p += n_match / n_hyp
            avg_r += n_match / n_ref
            effective += 1
    if not effective:
        return 0.0
    avg_p, avg_r = avg_p / effective, avg_r / effective
    if avg_p + avg_r == 0:
        return 0.0
    return (1 + factor) * avg_p * avg_r / (factor * avg_p + avg_r)


def score_chrf(hypothesis, references, *, word_order=2):
    """chrF++ (or chrF with `word_order=0`) for one segment; with several references the best one is used.

    `scores["chrf"]` is the segment score and `detail["stats"]` the flat n-gram counts that
    `aggregate_chrf` sums into the corpus score.
    """
    if word_order not in (0, 1, 2):
        raise ScorerError(f"word_order must be 0, 1 or 2, got {word_order!r}.")
    require_text(hypothesis, "hypothesis")
    references = require_text_list(references, "references")
    if hypothesis is None or not clean(hypothesis).strip():
        return indeterminate(SCORER, VERSION, "empty_answer", word_order=word_order)
    if len(hypothesis) > MAX_LONG_TEXT_CHARS or any(len(r) > MAX_LONG_TEXT_CHARS for r in references):
        return indeterminate(SCORER, VERSION, "too_long", word_order=word_order)
    if not any(ch.isalnum() for ch in hypothesis):
        return indeterminate(SCORER, VERSION, "empty_after_normalising", word_order=word_order)
    refs = [clean(r) for r in references]
    refs = [r for r in refs if r.strip()]
    if not refs:
        return indeterminate(SCORER, VERSION, "gold_unusable", word_order=word_order)
    hyp = clean(hypothesis)
    hyp_ngrams = _all_ngrams(hyp, word_order)
    order = CHAR_ORDER + word_order
    best_stats, best_f = None, -1.0
    for ref in refs:
        stats = []
        for h, r in zip(hyp_ngrams, _all_ngrams(ref, word_order), strict=True):
            stats.extend(_match_stats(h, r))
        f = _f_score(stats, order)
        if f > best_f:
            best_stats, best_f = stats, f
    ratio = len(hyp) / max(len(r) for r in refs)
    return ScoreResult(SCORER, VERSION, STATUS_SCORED, {"chrf": best_f}, None,
                       {"stats": best_stats, "word_order": word_order, "length_ratio": round(ratio, 4)})


def aggregate_chrf(results):
    """The corpus chrF: n-gram counts summed over scored segments, then one F score (sacreBLEU's corpus_score)."""
    out = dict(aggregate_counts(results), scorer=SCORER, scorer_version=VERSION)
    scored = [r for r in results if r.scored]
    if not scored:
        out.update(chrf=None, over_long_rate=None)
        return out
    orders = {r.detail["word_order"] for r in scored}
    if len(orders) != 1:
        raise ScorerError("results come from different word orders; aggregate chrF and chrF++ separately.")
    order = CHAR_ORDER + orders.pop()
    total = [sum(col) for col in zip(*(r.detail["stats"] for r in scored), strict=True)]
    out["chrf"] = round(_f_score(total, order), 6)
    out["over_long_rate"] = round(sum(1 for r in scored if r.detail["length_ratio"] > OVER_LONG_RATIO) / len(scored), 4)
    if out["over_long_rate"] > MAX_OVER_LONG_RATE:
        out["not_quotable"] = (f"{out['over_long_rate']:.0%} of answers ran past {OVER_LONG_RATIO:g} times the "
                               f"reference's length, and chrF rewards length, so the score is for answers that padded "
                               f"their way up. Look at the answers, or ask for one translation only.")
    return out
