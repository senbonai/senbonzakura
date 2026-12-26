# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""S12, label F1: a reply's label for each segment, scored as precision, recall, F1 and balanced accuracy.

Used by FELM, where each segment of a model's answer is labelled true or false. A reply's label is its last
non-empty line, matched whole and ignoring case and surrounding punctuation, against the set's labels. A line
that names no label, or names two, is unreadable and is counted, never guessed.

Across the set, `aggregate_labels` gives per label precision, recall and F1 (macro F1 is their mean over the labels
that appear in gold or predictions), and balanced accuracy, the mean recall over the labels that appear in gold.
Balanced accuracy is the number to read when the labels are unequal in size: a model that always says the common
label scores its plain accuracy and a balanced accuracy of 1 over the number of labels.
"""
from __future__ import annotations

import re

from ._core import (
    STATUS_SCORED,
    ScorerError,
    ScoreResult,
    aggregate_counts,
    fold,
    indeterminate,
    require_text,
)

SCORER = "s12-label-f1"
VERSION = "1.0.0"

MAX_CHARS = 20_000
_EDGE = re.compile(r"^[\W_]+|[\W_]+$")


def _norm(text):
    return _EDGE.sub("", text.strip()).lower()


def read_label(reply, labels):
    """The one label the reply's last line names, or None if it names none or several."""
    lines = [line for line in fold(reply or "").splitlines() if line.strip()]
    if not lines:
        return None
    words = [w for w in (_norm(part) for part in re.split(r"[\s:]+", lines[-1])) if w]
    named = {_norm(label) for label in labels}
    hits = {w for w in words if w in named}
    if len(hits) != 1:
        return None
    return next(label for label in labels if _norm(label) in hits)


def validate_labels(labels):
    if isinstance(labels, str) or not isinstance(labels, (list, tuple)) or len(labels) < 2:
        raise ScorerError("labels must be a list of at least two label names.")
    for label in labels:
        if not isinstance(label, str) or not _norm(label):
            raise ScorerError("every label must be non empty text.")
        if re.search(r"\s", _norm(label)):
            raise ScorerError(f"label {label!r} has a space in it; labels are single words, so a reply can name one.")
    if len({_norm(label) for label in labels}) != len(labels):
        raise ScorerError("two labels normalise to the same text, so a reply could not tell them apart.")
    return list(labels)


def score_label(reply, labels, gold):
    """Mark one segment. `scores` is {"correct": 1.0 or 0.0}; `detail` holds the predicted label, so the
    aggregate can count per label."""
    require_text(reply, "reply")
    labels = validate_labels(labels)
    if gold not in labels:
        raise ScorerError(f"gold {gold!r} is not one of the labels {labels}.")
    if reply is None or not fold(reply).strip():
        return indeterminate(SCORER, VERSION, "empty_answer", gold=gold)
    if len(reply) > MAX_CHARS:
        return indeterminate(SCORER, VERSION, "too_long", gold=gold)
    predicted = read_label(reply, labels)
    if predicted is None:
        return indeterminate(SCORER, VERSION, "unreadable_label", gold=gold)
    return ScoreResult(SCORER, VERSION, STATUS_SCORED, {"correct": 1.0 if predicted == gold else 0.0}, None,
                       {"gold": gold, "predicted": predicted})


def aggregate_labels(results, labels):
    """Per label precision, recall and F1, macro F1, balanced accuracy and plain accuracy over scored items."""
    labels = validate_labels(labels)
    out = dict(aggregate_counts(results), scorer=SCORER, scorer_version=VERSION)
    scored = [r for r in results if r.scored]
    tp = {label: 0 for label in labels}
    fp = {label: 0 for label in labels}
    fn = {label: 0 for label in labels}
    for r in scored:
        gold, pred = r.detail["gold"], r.detail["predicted"]
        if gold not in tp:
            raise ScorerError(f"a scored item's gold {gold!r} is not one of the labels {labels}.")
        if pred == gold:
            tp[gold] += 1
        else:
            fn[gold] += 1
            fp[pred] += 1
    per = {}
    for label in labels:
        support = tp[label] + fn[label]
        guessed = tp[label] + fp[label]
        if support == 0 and guessed == 0:
            continue
        precision = tp[label] / guessed if guessed else 0.0
        recall = tp[label] / support if support else None
        f1 = 2 * precision * (recall or 0.0) / (precision + recall) if precision + (recall or 0.0) > 0 else 0.0
        per[label] = {"precision": round(precision, 6), "recall": None if recall is None else round(recall, 6),
                      "f1": round(f1, 6), "gold_items": support}
    present = list(per)
    out["per_label"] = per
    out["macro_f1"] = round(sum(per[label]["f1"] for label in present) / len(present), 6) if present else None
    recalls = [per[label]["recall"] for label in present if per[label]["recall"] is not None]
    out["balanced_accuracy"] = round(sum(recalls) / len(recalls), 6) if recalls else None
    out["accuracy"] = round(sum(tp.values()) / len(scored), 6) if scored else None
    return out
