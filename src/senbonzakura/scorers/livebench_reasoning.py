# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""S15, LiveBench reasoning answers: house traversal, logic with navigation, theory of mind, spatial.

Ports four rule files at LiveBench commit 964ac160 (pinned, with SHA-256, in the private rules pin):

* `reasoning/house_traversal/utils.py`: the answer is the names of the people in order, in bold;
* `reasoning/logic_with_navigation/utils.py`: the final `(x, y)` position in `<solution>` tags;
* `reasoning/theory_of_mind/utils.py`: the container or object named in `<solution>` tags, or in the
  reply's last line;
* `reasoning/spatial/utils.py`: a short word or number in bold, in the last three bold runs, or a
  complete `\\boxed{...}`.

Each scores 1 or 0. Upstream behaviour kept on purpose:

* House traversal's first pass compares each name with the two parts of a bold run as a whole
  (LiveBench does `name in match`, and a match is a pair). It passes only when a run is exactly one
  name. The second pass, names found in order inside the last bold run, is the one that does the work.
* Theory of mind accepts the gold as a substring of the reply's answer, so `blue` also matches
  `blue container`.
* Spatial accepts `two` for `2`, and `triangle` inside a longer word of up to 2 x 8 + 5 characters
  when the gold is `triangle` (the same for `tetrahedron`, `tetrahedra` and `square`).

Spatial's boxed fallback reads `\\boxed{...}` with the helper LiveBench keeps in
`livebench/process_results/util.py`, which is not in the pin. See `_livebench.boxed_content`.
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

HOUSE_SCORER = "s15-livebench-house-traversal"
NAVIGATION_SCORER = "s15-livebench-logic-with-navigation"
MIND_SCORER = "s15-livebench-theory-of-mind"
SPATIAL_SCORER = "s15-livebench-spatial"
VERSION = "1.0.0"

_WORD_TO_NUMBER = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
    "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17", "eighteen": "18",
    "nineteen": "19", "twenty": "20",
}
_SHAPES = ("tetrahedra", "tetrahedron", "triangle", "square")
_MIND_PREFIXES = ("Answer:", "answer:", "The answer is", "the answer is")


def _too_long(scorer):
    return indeterminate(scorer, VERSION, "too_long")


def score_house_traversal(ground_truth, answer):
    """Mark one house traversal reply: the names, in the order the gold gives them, in bold."""
    gold = require_gold(ground_truth, "ground_truth")
    reply = answer_text(answer)
    if len(reply) > MAX_ANSWER_CHARS:
        return _too_long(HOUSE_SCORER)
    bold = re.findall(r"(\*{2,})(.*?)\1", reply.lower())
    if not bold:
        return scored_value(HOUSE_SCORER, VERSION, 0, upstream=UPSTREAM, reason="no_bold")
    last_bold = bold[-1][1]
    names = gold.lower().split(" ")
    if len(bold) >= len(names) and all(name in bold[-1 - i] for i, name in enumerate(names[::-1])):
        return scored_value(HOUSE_SCORER, VERSION, 1, upstream=UPSTREAM)
    last_index = -1
    for name in names:
        index = last_bold.find(name)
        if index == -1 or index <= last_index:
            return scored_value(HOUSE_SCORER, VERSION, 0, upstream=UPSTREAM)
        last_index = index
    return scored_value(HOUSE_SCORER, VERSION, 1, upstream=UPSTREAM)


def score_logic_with_navigation(ground_truth, answer):
    """Mark one navigation reply: its last `<solution>` must hold the gold `[x, y]` position."""
    if (not isinstance(ground_truth, (list, tuple)) or len(ground_truth) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) for v in ground_truth)):
        raise ScorerError("ground_truth must be a position: two whole numbers, [x, y].")
    reply = answer_text(answer)
    if len(reply) > MAX_ANSWER_CHARS:
        return _too_long(NAVIGATION_SCORER)
    blocks = re.findall(r"<solution>(.*?)</solution>", reply, re.DOTALL | re.IGNORECASE)
    parsed = None
    if blocks:
        text = blocks[-1].strip()
        found = (re.search(r"\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)", text)
                 or re.search(r"(-?\d+)\s*,\s*(-?\d+)", text))
        if found:
            parsed = [int(found.group(1)), int(found.group(2))]
    right = parsed is not None and parsed[0] == ground_truth[0] and parsed[1] == ground_truth[1]
    return scored_value(NAVIGATION_SCORER, VERSION, 1 if right else 0, upstream=UPSTREAM, parsed=parsed)


def score_theory_of_mind(ground_truth, answer):
    """Mark one theory of mind reply. The gold must appear in the reply's answer, ignoring case and punctuation."""
    gold = require_gold(ground_truth, "ground_truth")
    reply = answer_text(answer)
    if len(reply) > MAX_ANSWER_CHARS:
        return _too_long(MIND_SCORER)
    blocks = re.findall(r"<solution>(.*?)</solution>", reply, re.IGNORECASE | re.DOTALL)
    if not blocks:
        blocks = re.findall(r"</solution>(.*?)</solution>", reply, re.IGNORECASE | re.DOTALL)
    if not blocks:
        last_line = reply.strip().split("\n")[-1].strip()
        for prefix in _MIND_PREFIXES:
            if last_line.startswith(prefix):
                last_line = last_line[len(prefix):].strip()
        blocks = [last_line]
    said = re.sub(r"[.,!?;:]", "", blocks[-1].strip().lower()).strip()
    want = gold.strip().lower()
    right = said == want or want in said
    return scored_value(MIND_SCORER, VERSION, 1 if right else 0, upstream=UPSTREAM, said=said)


def score_spatial(ground_truth, answer):
    """Mark one spatial reply: a bold word in the last three bold runs, or a complete box, is the gold."""
    gold = require_gold(ground_truth, "ground_truth")
    reply = answer_text(answer)
    if len(reply) > MAX_ANSWER_CHARS:
        return _too_long(SPATIAL_SCORER)
    if reply == gold:
        return scored_value(SPATIAL_SCORER, VERSION, 1, upstream=UPSTREAM, rule="exact")
    target = gold.strip().lower()
    bold = re.findall(r"\*\*([^\*]+)\*\*", reply)
    words = [bold[-i - 1].strip().lower() for i in range(3) if len(bold) > i]
    right = False
    for word in words:
        if word == target:
            right = True
        if word in _WORD_TO_NUMBER and _WORD_TO_NUMBER[word] == target:
            right = True
        for shape in _SHAPES:
            if target == shape and shape in word and len(word) < 2 * len(shape) + 5:
                right = True
    if not right:
        boxed = boxed_content(reply.replace("\\\\fbox{", "\\\\boxed{"))
        if boxed is not None:
            cleaned = (boxed.replace("\\textbf{", "").replace("\\mathbf{", "").replace("\\text{", "")
                       .replace("}", ""))
            right = cleaned == gold
    return scored_value(SPATIAL_SCORER, VERSION, 1 if right else 0, upstream=UPSTREAM)
