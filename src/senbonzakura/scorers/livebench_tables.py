# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""S15, LiveBench table answers: column type annotation (CTA) and table join.

Ports two rule files at LiveBench commit 964ac160 (pinned, with SHA-256, in the private rules pin):

* `data_analysis/cta/utils.py`: the reply's answer is a column type, read from its last complete
  `\\boxed{...}` when it has one. Letters and digits only, lower case, decide the match. The reply
  also counts when the gold is its ending, so `Text: city` matches `city`.
* `data_analysis/tablejoin/utils.py`: the reply is a Python dict from a key to the value it gives
  for that key, read from the last `<solution>` block, or a fenced block, or a boxed block. The
  score is the F1 of the (key, value) pairs against the gold dict, `2 TP / (2 TP + FP + FN)`, rounded
  to two places. Keys with a falsy gold value are counted as false positives, as upstream does.

Upstream behaviour kept on purpose, so the numbers match the published ones: CTA's ending match, and
tablejoin's counting of a falsy value as missing (so an empty string on both sides still counts as a
false negative on the second pass).

Where upstream would crash, the item is `indeterminate` with a plain reason, not a score: an
unbalanced `\\boxed{` in a CTA reply (upstream dies on `None`). Upstream's `ast.literal_eval` on the
gold is a bug path here, so an unreadable gold stops the run with `ScorerError`.
"""
from __future__ import annotations

import ast
import re

from ._core import ScorerError, indeterminate
from ._livebench import (
    MAX_ANSWER_CHARS,
    UPSTREAM,
    answer_text,
    boxed_content,
    require_gold,
    scored_value,
)

CTA_SCORER = "s15-livebench-cta"
JOIN_SCORER = "s15-livebench-tablejoin"
VERSION = "1.0.0"


def _clean(text):
    """Lower case, no surrounding space, and only letters, digits and underscores."""
    return re.sub(r"\W", "", text.lower().strip())


def score_cta(ground_truth, answer):
    """Mark one column type reply. Scored 1.0 or 0.0, or indeterminate for an unbalanced box."""
    gold = require_gold(ground_truth, "ground_truth")
    reply = answer_text(answer)
    if len(reply) > MAX_ANSWER_CHARS:
        return indeterminate(CTA_SCORER, VERSION, "too_long")
    parsed = reply
    if r"\boxed{" in parsed:
        boxed = boxed_content(parsed)
        if boxed is None:
            return indeterminate(CTA_SCORER, VERSION, "unbalanced_boxed")
        parsed = boxed.replace("\\text{", "").replace("}", "").replace("\\", "")
    want = _clean(gold)
    if not want:
        raise ScorerError("ground_truth has no letters or digits to match.")
    got = _clean(parsed)
    right = want == got or want == got[-len(want):]
    return scored_value(CTA_SCORER, VERSION, 1 if right else 0, upstream=UPSTREAM)


def _without_nulls(value):
    if not isinstance(value, dict):
        return {}
    return {k: v for k, v in value.items() if v is not None}


def _literal(text):
    """`(True, value)` for a Python literal, or `(False, None)` when `text` is not one."""
    try:
        return True, ast.literal_eval(text)
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return False, None


def read_join_answer(reply):
    """The reply's table as a dict with its null values removed, or {} when no dict can be read from it."""
    text = reply
    while True:
        blocks = re.findall(r"<solution>(.*?)</solution>", text, re.DOTALL)
        if not blocks:
            break
        text = blocks[-1].strip()
    readable, direct = _literal(text)
    if readable:
        return _without_nulls(direct)
    flat = text.replace("\n", "")
    blocks = re.findall(r"```python(.*?)```", flat)
    if not blocks:
        blocks = re.findall(r"```json(.*?)```", flat)
    if not blocks:
        blocks = re.findall(r"```(.*?)```", flat)
    if not blocks and r"\boxed" in text:
        boxed = boxed_content(flat)
        if boxed is not None:
            blocks = [re.sub(r"\\text{['|\"](.*?)['|\"]}", r"'\1'", boxed).replace("\\", "")]
    candidate = blocks[-1] if blocks else text
    return _without_nulls(_literal(candidate.replace("null", "None"))[1])


def score_tablejoin(ground_truth, answer):
    """Mark one table join reply: the F1 of its (key, value) pairs against the gold dict, to two places.

    `ground_truth` is the gold dict, or its text as a Python literal.
    """
    if isinstance(ground_truth, str):
        gold = _literal(ground_truth)[1]
    else:
        gold = ground_truth
    if not isinstance(gold, dict):
        raise ScorerError("ground_truth must be a dict, or its text as a Python dict literal.")
    reply = answer_text(answer)
    if len(reply) > MAX_ANSWER_CHARS:
        return indeterminate(JOIN_SCORER, VERSION, "too_long")
    got = read_join_answer(reply)
    if not got:
        return scored_value(JOIN_SCORER, VERSION, 0.0, upstream=UPSTREAM, reason="unreadable")
    true_pos = false_pos = false_neg = 0
    for key, value in got.items():
        want = gold.get(key, None)
        if not want:
            false_pos += 1
        elif want == value:
            true_pos += 1
        else:
            false_pos += 1
            false_neg += 1
    for key in gold:
        if not got.get(key, None):
            false_neg += 1
    score = round(2 * true_pos / (2 * true_pos + false_pos + false_neg), 2)
    return scored_value(JOIN_SCORER, VERSION, score, upstream=UPSTREAM, true_pos=true_pos,
                        false_pos=false_pos, false_neg=false_neg)
