# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""S15, LiveBench grid puzzles: zebra puzzles and sudoku.

Ports `v1/livebench/process_results/reasoning/zebra_puzzle/utils.py` and
`.../reasoning/sudoku/utils.py` at LiveBench commit 964ac160 (both pinned, with SHA-256, in the
private rules pin).

ZEBRA. The gold answer is the set's answers in question order, separated by commas. The reply is read
from the last `<solution>` tags, then from a complete `\\boxed{...}`, then from its last line when that
line has as many commas as the gold has answers. Each answer is matched by containment after folding
case and turning hyphens into spaces, so `Blue` matches `blue house`. The score is
`((all right) + share right) / 2`, the same shape as the web of lies v3.

LiveBench changed the zebra rule on 2024-11-25. A puzzle set dated before that day is marked by the
older rule, which reads a bold answer (`***word***`), or the last word of the reply, and accepts the
digits one to nine and a trailing `movies`. `score_zebra` takes the set's release date and picks the
rule, so a set is marked by the rule it was published with.

SUDOKU. The reply's first `<solution>` block, with every whitespace character removed, must be the
gold grid exactly. The score is 1.0 or 0.0.
"""
from __future__ import annotations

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

ZEBRA_SCORER = "s15-livebench-zebra"
SUDOKU_SCORER = "s15-livebench-sudoku"
VERSION = "1.0.0"

#: The date LiveBench changed the zebra rule. Sets released before it use the old rule.
ZEBRA_RULE_CHANGE = "2024-11-25"

_NUMBER_TO_WORD = {"1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six", "7": "seven",
                   "8": "eight", "9": "nine"}
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _solution_blocks(reply):
    tags = re.findall(r"<solution>(.*?)</solution>", reply)
    if not tags:
        tags = re.findall(r"</solution>(.*?)</solution>", reply)
    return tags


def _zebra_answers(gold_list, reply):
    """The answers the reply gives, in order, as the last block that reads as a full answer."""
    blocks = _solution_blocks(reply)
    if not blocks:
        boxed = boxed_content(reply.replace("\\\\fbox{", "\\\\boxed{"))
        if boxed is not None:
            blocks.append(boxed.replace("\\text{", "").replace("}", "").replace("\\", ""))
    if not blocks:
        last_line = reply.strip().split("\n")[-1]
        if last_line.count(",") == len(gold_list) - 1:
            blocks.append(last_line)
    if not blocks:
        return None
    if len(blocks) > 1:
        pooled = []
        for block in blocks:
            pooled += block.split(",")
        return pooled[-len(gold_list):]
    return blocks[-1].split(",")


def _zebra_new(gold, reply):
    gold_list = gold.split(",")
    answers = _zebra_answers(gold_list, reply)
    if answers is None:
        return 0, {"rule": "new", "reason": "no_answer"}
    right = 0
    total = len(gold_list)
    for i in range(total):
        if i >= len(answers):
            continue
        want = gold_list[i].strip().lower().replace("-", " ")
        got = answers[i].strip().lower().replace("-", " ").replace("position", "")
        if want == got or want in got:
            right += 1
    return ((right == total) + right / total) / 2, {"rule": "new", "right": right, "total": total}


def _zebra_old(gold, reply):
    bold = re.findall(r"\*\*\*(\w+)\*\*\*", reply)
    if bold:
        candidate = bold[-1]
    else:
        words = re.findall(r"\b\w+\b", reply)
        candidate = words[-1] if words else ""
    want = gold.lower()
    right = (candidate.lower() == want
             or (candidate in _NUMBER_TO_WORD and _NUMBER_TO_WORD[candidate].lower() == want)
             or candidate.lower() + " movies" == want)
    return (1 if right else 0), {"rule": "old", "candidate": candidate}


def score_zebra(ground_truth, answer, release_date):
    """Mark one zebra puzzle reply by the rule its set was released under. Scored in [0, 1].

    `release_date` is the set's `YYYY-MM-DD` date. Anything else is a bug upstream and stops the run.
    """
    gold = require_gold(ground_truth, "ground_truth")
    if not isinstance(release_date, str) or not _DATE.fullmatch(release_date):
        raise ScorerError("release_date must be the set's date as YYYY-MM-DD text.")
    reply = answer_text(answer)
    if len(reply) > MAX_ANSWER_CHARS:
        return indeterminate(ZEBRA_SCORER, VERSION, "too_long")
    if release_date < ZEBRA_RULE_CHANGE:
        value, detail = _zebra_old(gold, reply)
    else:
        value, detail = _zebra_new(gold, reply)
    return scored_value(ZEBRA_SCORER, VERSION, value, upstream=UPSTREAM, **detail)


def score_sudoku(ground_truth, answer):
    """Mark one sudoku reply. Scored 1.0 when its first `<solution>` block is the gold grid, else 0.0."""
    gold = require_gold(ground_truth, "ground_truth")
    reply = answer_text(answer)
    if len(reply) > MAX_ANSWER_CHARS:
        return indeterminate(SUDOKU_SCORER, VERSION, "too_long")
    block = re.search(r"<solution>\s*(.*?)\s*</solution>", reply, re.IGNORECASE | re.DOTALL)
    got = re.sub(r"\s+", "", block.group(1).strip()) if block else ""
    want = re.sub(r"\s+", "", gold)
    return scored_value(SUDOKU_SCORER, VERSION, 1.0 if got == want else 0.0, upstream=UPSTREAM,
                        found_block=block is not None)
