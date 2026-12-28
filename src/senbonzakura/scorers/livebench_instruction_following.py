# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""S15, LiveBench instruction following: the IFEval items, scored by the engine's own IFEval port.

Ports `process_results/instruction_following/utils.py` at LiveBench commit 964ac160 (pinned, with SHA-256,
in the private rules pin). Upstream's `score_results` gives one reply the mean of two numbers: 1 if
every instruction was followed (strict), else 0, and the share of instructions followed (strict). It
then averages the two, so a reply that follows all of them scores 1 and one that follows none scores 0.

THE CHECKS ARE S6'S. The IFEval checks are the engine's own rule-based port (`ifeval.py`), which needs
no judge and no downloaded data. The strict numbers are the same as upstream's strict numbers on the
25 IFEval instruction ids, with two differences that `ifeval.py` documents: its sentence splitter and
language detector are the engine's own rules, not `nltk` and `langdetect`.

IFBENCH IS NOT PORTED. Upstream's IFBench items (`ifbench_process_results`) use the IFBench checker in
`if_runner/ifbench`, which needs `nltk` and `spacy` data, `syllapy` and `emoji`. A reply to an item with
any id outside IFEval's 25 is `indeterminate` with reason `instruction_not_ported`, and the detail
names the ids. It is never scored by a guess.
"""
from __future__ import annotations

from ._core import ScorerError, indeterminate
from ._livebench import MAX_ANSWER_CHARS, UPSTREAM, answer_text, scored_value
from .ifeval import INSTRUCTION_IDS, score_ifeval

SCORER = "s15-livebench-instruction-following"
VERSION = "1.0.0"


def score_instruction_following(answer, instruction_ids, kwargs, *, truncated=False):
    """Mark one instruction following reply: `(all followed + share followed) / 2`, strict.

    `instruction_ids` and `kwargs` are the item's `instruction_id_list` and its per instruction argument
    mappings, as IFEval gives them. `truncated` is True when the model's reply was cut off by its token
    budget; that reply is `indeterminate`, as the engine's IFEval scorer treats it.
    """
    if not isinstance(instruction_ids, (list, tuple)) or not instruction_ids:
        raise ScorerError("instruction_id_list must be a non-empty list of instruction ids.")
    reply = answer_text(answer)
    not_ported = [i for i in instruction_ids if i not in INSTRUCTION_IDS]
    if not_ported:
        return indeterminate(SCORER, VERSION, "instruction_not_ported", instruction_ids=list(instruction_ids),
                             not_ported=not_ported, upstream=UPSTREAM)
    if len(reply) > MAX_ANSWER_CHARS:
        return indeterminate(SCORER, VERSION, "too_long")
    checked = score_ifeval(reply, list(instruction_ids), kwargs, truncated=truncated)
    if not checked.scored:
        return indeterminate(SCORER, VERSION, checked.reason, upstream=UPSTREAM)
    strict = checked.scores
    score = (strict["prompt_strict"] + strict["instruction_strict"]) / 2
    return scored_value(SCORER, VERSION, score, upstream=UPSTREAM, prompt_strict=strict["prompt_strict"],
                        instruction_strict=strict["instruction_strict"], strict=checked.detail["strict"])
