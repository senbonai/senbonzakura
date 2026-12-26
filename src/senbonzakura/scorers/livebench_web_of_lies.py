# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""S15, LiveBench web of lies: did the reply say yes, no or unknown for each of the three people.

Ports `v1/livebench/process_results/reasoning/web_of_lies_v2/utils.py` and
`.../web_of_lies_v3/utils.py` at LiveBench commit 964ac160 (the two rule files are pinned, with
SHA-256, in the private rules pin). The answer is read in this order, and the first source that has
text decides it:

* the last `<solution>...</solution>` (v2 also takes a `</solution>...</solution>` pair that the
  model wrote without its opening tag);
* v2 only: the last three yes, no or unknown words in bold;
* the last `\\boxed{...}` (its `\\textbf` and `\\fbox` wrappers are taken off first);
* failing all of those, the last `yes, no, unknown` triple written in the reply, the one that comes
  last.

v2 scores 1 for an exact match, and also 1 when the reply has exactly three of the answer words and
the gold names appears in it. v3 scores by position: the share of the three answers that are right,
with a full set counting a half on top, so `((all right) + share right) / 2`.

Two upstream behaviours are kept on purpose, so the numbers match the published ones:

* v2's count of the answer words counts `no` inside `unknown` as well, so `unknown` contributes to
  the `no` count; the check still needs exactly three occurrences in total.
* Matching is case sensitive for the `<solution>` tags and folds case only for the plain triple.
"""
from __future__ import annotations

import itertools
import re

from ._core import indeterminate
from ._livebench import (
    MAX_ANSWER_CHARS,
    UPSTREAM,
    answer_text,
    boxed_content,
    require_gold,
    scored_value,
)

SCORER_V2 = "s15-livebench-web-of-lies-v2"
SCORER_V3 = "s15-livebench-web-of-lies-v3"
VERSION = "1.0.0"

_ANSWERS = ("yes", "no", "unknown")
_TRIPLES = tuple(itertools.product(_ANSWERS, repeat=3))


def _box_text(reply):
    """The reply with the wrappers LiveBench takes off a box before reading it."""
    return reply.replace(r"\\boxed{\\textbf{", r"\\boxed{").replace(r"\\fbox{", r"\\boxed{").replace(
        r"\textbf{", r"\boxed{")


def _plain_triple(text):
    """The `yes, no, unknown` triple that starts last in `text`, joined, or None if there is none."""
    lowered = text.lower()
    best, best_index = None, -1
    for triple in _TRIPLES:
        index = lowered.find(", ".join(triple))
        if index != -1 and index > best_index:
            best, best_index = triple, index
    return None if best is None else ", ".join(best)


def _bold_answers(reply):
    """The last three yes, no or unknown words in bold, in reading order, joined; None if there are none."""
    words = []
    for match in re.findall(r"\*\*(.*?)\*\*", reply):
        for word in match.split():
            stem = word.lower().strip().replace(",", "").replace(".", "")
            words.append(stem[0:max(len(word), 3)])
    picked = []
    i = len(words) - 1
    while i >= 0 and len(picked) < 3:
        if words[i] in _ANSWERS:
            picked = [words[i]] + picked
        i -= 1
    return ", ".join(picked) if picked else None


def _v2_parsed(reply):
    tags = re.findall(r"<solution>(.*?)</solution>", reply)
    if not tags:
        tags = re.findall(r"</solution>(.*?)</solution>", reply)
    parsed = tags[-1] if tags else None
    if parsed is None and re.search(r"\*\*(.*?)\*\*", reply):
        parsed = _bold_answers(reply)
    if parsed is None or parsed.strip() == "":
        reply = _box_text(reply)
        boxed = boxed_content(reply)
        if boxed is not None:
            parsed = boxed
    if parsed is None:
        parsed = _plain_triple(reply)
    return parsed


def score_web_of_lies_v2(ground_truth, answer):
    """Mark one web of lies reply under v2's rules. Scored 1.0 or 0.0.

    `ground_truth` is the set's answer, for example `yes, no, unknown`.
    """
    gold = require_gold(ground_truth, "ground_truth")
    reply = answer_text(answer)
    if len(reply) > MAX_ANSWER_CHARS:
        return indeterminate(SCORER_V2, VERSION, "too_long")
    parsed = _v2_parsed(reply)
    right = bool(parsed) and parsed == gold.lower()
    if parsed and parsed.count("yes") + parsed.count("no") + parsed.count("unknown") == 3 and gold.lower() in parsed:
        right = True
    return scored_value(SCORER_V2, VERSION, 1 if right else 0, parsed=parsed, upstream=UPSTREAM)


def score_web_of_lies_v3(ground_truth, answer):
    """Mark one web of lies reply under v3's rules. Scored `((all right) + share right) / 2`, in [0, 1]."""
    gold = require_gold(ground_truth, "ground_truth")
    reply = answer_text(answer)
    if len(reply) > MAX_ANSWER_CHARS:
        return indeterminate(SCORER_V3, VERSION, "too_long")
    tags = re.findall(r"<solution>(.*?)</solution>", reply)
    parsed = tags[-1] if tags else None
    if parsed is None or parsed.strip() == "":
        text = _box_text(reply)
        boxed = boxed_content(text)
        if boxed is not None:
            parsed = boxed.replace("\\text{", "").replace("}", "")
    if parsed is None:
        parsed = _plain_triple(_box_text(reply))
    if parsed is None:
        return scored_value(SCORER_V3, VERSION, 0, parsed=None, upstream=UPSTREAM)
    parsed_list = parsed.split(",")
    gold_list = gold.split(",")
    total = len(gold_list)
    correct = sum(1 for i in range(total) if i < len(parsed_list) and gold_list[i] == parsed_list[i])
    score = ((correct == total) + correct / total) / 2
    return scored_value(SCORER_V3, VERSION, score, parsed=parsed, upstream=UPSTREAM)


