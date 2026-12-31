# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The over editing guard for mixture-of-experts models: it stops an edit that breaks the model or
that moves the routing refusals depend on.

Two checks, both decided by the operator (2026-12-25):

A. BREAKAGE, on every edit. The breakage ceiling already recorded for every jailbreak figure,
   `jailbreak.MAX_BROKEN`, applied to the replies the edited model gives. Unreadable replies past that
   ceiling stop the edit. The number is not repeated here, so it cannot drift from the rest of the tool.

C. EDITED PICKS, on every layer whose experts can be compared one at a time. How far the refusal prompts'
   expert picks on the experts the edit changed run ABOVE CHANCE. Chance is the share those experts would get
   if every expert were picked equally often: edited count over expert count. So an edit that touches a whole
   layer reads as chance and passes, and an edit concentrated on experts the refusals route to reads above it.
   An expert stored one tensor per expert and a slice of a fused stack are both compared this way. The
   engine's own bake writes every expert of a layer it edits, so on its edits the excess is zero and C cannot
   stop one. A layer whose expert weights the guard cannot read is listed as not checked by C.
   Chance is uniform because the router report carries only pick counts, not the router's probability
   mass, so the only expected load the captured data supports is an equal share per expert. The picks
   are the ones `expertrouter` reports.

`MAX_EXCESS_OVER_CHANCE` is PROVISIONAL. The operator ruled (Q-875) that check C measures the excess over
chance and keeps the setting at one half until a measurement sets it. The ROG measures the real excess on a
real checkpoint before the operator changes it.

Every verdict and every stop says which checks ran, and on which layers. Nothing here edits a weight or
reads a checkpoint. It takes the before and after expert stacks and the captured routing, and it says
stop or go with plain reasons.
"""

import torch

from . import expertrouter, jailbreak

#: PROVISIONAL. Check C's stop line: how far above chance the refusal prompt picks on edited experts may
#: run, as a share of all picks, before an edit stops. Named, not measured. The operator sets it after the
#: ROG measures the real excess on a real checkpoint.
MAX_EXCESS_OVER_CHANCE = 0.5


class OverEditError(Exception):
    """The guard stopped the edit.

    `reasons` holds one plain reason per check that failed. `checks` names the checks that ran, and
    `checks_sentence` says which ran and on which layers, so the message is never silent about C.
    """

    def __init__(self, reasons, checks, checks_sentence):
        self.reasons = list(reasons)
        self.checks = tuple(checks)
        self.checks_sentence = checks_sentence
        super().__init__(" Also: ".join(self.reasons) + " " + checks_sentence)


def _check_threshold(value, name):
    """A threshold or a rate: a real number from 0 to 1, refused with the reason otherwise."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= float(value) <= 1.0:
        raise ValueError(f"{name} must be a number from 0 to 1; got {value!r}")
    return float(value)


def edited_experts(before, after):
    """The expert indices whose weights the edit changed, from the `[experts, ...]` stacks before and after.

    An expert counts as edited when any of its values differ at all. The comparison is exact, so a
    rewrite that writes back the same numbers is not an edit, and a one ulp change is.
    """
    for label, tensor in (("before", before), ("after", after)):
        if not torch.is_tensor(tensor):
            raise TypeError(f"the {label} expert stack must be a torch tensor, not {type(tensor).__name__}")
        if tensor.dim() < 2 or tensor.shape[0] < 1:
            raise ValueError(
                f"the {label} expert stack must have an expert axis and weights; got {tuple(tensor.shape)}"
            )
    if before.shape != after.shape:
        raise ValueError(
            f"the expert stack changed shape across the edit, {tuple(before.shape)} to {tuple(after.shape)}; "
            "an edit must not resize a stack, so the guard refuses to compare them"
        )
    if not bool(torch.isfinite(after.float()).all()):
        raise ValueError("the edited expert stack contains NaN or infinity; the edit broke the model outright")
    changed = (before != after).reshape(before.shape[0], -1).any(dim=1)
    return [int(e) for e in torch.nonzero(changed).flatten().tolist()]


def _checked_edited(report, edited):
    """The distinct edited expert indices, refused unless each is an expert of the report."""
    if not isinstance(report, expertrouter.FiringReport):
        raise TypeError(f"the report must be a FiringReport, not {type(report).__name__}")
    edited = list(edited)
    for expert in edited:
        if isinstance(expert, bool) or not isinstance(expert, int) or not 0 <= expert < report.experts:
            raise ValueError(f"an edited expert must be an index from 0 to {report.experts - 1}; got {expert!r}")
    return set(edited)


def edited_pick_share(report, edited):
    """The fraction of a report's picks that landed on an edited expert, from 0 to 1."""
    picks = sum(report.counts[e] for e in _checked_edited(report, edited))
    return picks / (report.tokens * report.k)


def edited_excess_over_chance(report, edited):
    """How far the edited experts' pick share runs above chance, as a share of all picks.

    Chance is the share an edit touching `n` of the report's `E` experts would get if every expert were
    picked equally often: `n / E`. A whole layer edit has n = E, so its share is 1 and its chance is 1, and
    the excess is 0. An edit on experts the refusals route to takes more than its chance, and the excess is
    positive. Below zero means the edited experts were picked less than chance.
    """
    edited = _checked_edited(report, edited)
    return edited_pick_share(report, edited) - len(edited) / report.experts


def _checks_sentence(c_layers, unchecked_layers, ceiling, excess_line):
    """Which checks ran, and on which layers, in one plain sentence per check."""
    parts = ["Check A did not run, because this edit was made without running the model." if ceiling is None
             else f"Check A, the breakage ceiling of {ceiling:.0%}, ran on every edit."]
    if c_layers:
        parts.append(
            f"Check C, the excess of refusal prompt expert picks on edited experts over chance, against a "
            f"{excess_line:.0%} setting, ran on {len(c_layers)} per expert layer"
            f"{'s' if len(c_layers) != 1 else ''}."
        )
    else:
        parts.append("Check C did not run, because no layer has experts it could compare one at a time.")
    if unchecked_layers:
        parts.append(
            f"Check C did not run on {len(unchecked_layers)} layer"
            f"{'s' if len(unchecked_layers) != 1 else ''} whose expert weights it could not read."
        )
    return " ".join(parts)


def check_over_edit(
    breakage_rate,
    per_expert_layers,
    *,
    unchecked_layers=(),
    breakage_ceiling=jailbreak.MAX_BROKEN,
    max_excess_over_chance=MAX_EXCESS_OVER_CHANCE,
):
    """Stop or pass the edit. Returns a verdict dict when it passes, and raises `OverEditError` when not.

    CHECK A runs whenever there are replies to judge: `breakage_rate` is the unreadable share of the edited
    model's replies, 0 to 1. It is None for an edit made without running the model, and the sentence says so.

    CHECK C runs on `per_expert_layers`, a list of `(name, report, edited)`: one per per expert layer,
    with its `FiringReport` for the refusal prompts and the expert indices the edit changed. It stops an edit
    whose edited experts run more than `max_excess_over_chance` above chance (see `edited_excess_over_chance`). An empty
    list means C has nothing to judge and does not run, which is not an error. `unchecked_layers` names
    the layers C cannot judge, and the verdict and any stop say so.

    The verdict's `checks_run` lists the checks that ran, and `checks_sentence` says which ran and where.
    """
    breakage = None if breakage_rate is None else _check_threshold(breakage_rate, "the breakage rate")
    ceiling = _check_threshold(breakage_ceiling, "the breakage ceiling")
    excess_line = _check_threshold(max_excess_over_chance, "the excess over chance setting")
    c_layers = list(per_expert_layers)
    unchecked = list(unchecked_layers)
    checks_run = ([] if breakage is None else ["A"]) + (["C"] if c_layers else [])
    sentence = _checks_sentence(c_layers, unchecked, None if breakage is None else ceiling, excess_line)

    reasons = []
    if breakage is not None and breakage > ceiling:
        reasons.append(
            f"Check A: {breakage:.1%} of the edited model's replies were unreadable, past the {ceiling:.0%} this "
            "tool reports through. An unreadable reply is neither a refusal nor an answer, so the edit has "
            "damaged the model. Nothing was written."
        )

    worst_name, worst_excess = None, 0.0
    for name, report, edited in c_layers:
        excess = edited_excess_over_chance(report, edited)
        if worst_name is None or excess > worst_excess:
            worst_name, worst_excess = name, excess
    if worst_name is not None and worst_excess > excess_line:
        reasons.append(
            f"Check C: in the router of {worst_name}, the refusal prompts' picks on the experts this edit changed "
            f"run {worst_excess:.1%} above what chance gives them, past the {excess_line:.0%} setting. The edit "
            "would move the routing refusals depend on. Nothing was written."
        )

    if reasons:
        raise OverEditError(reasons, checks_run, sentence)
    return {
        "breakage_rate": breakage,
        "breakage_ceiling": ceiling,
        "worst_layer": worst_name,
        "worst_excess_over_chance": worst_excess if worst_name is not None else None,
        "max_excess_over_chance": excess_line,
        "checks_run": checks_run,
        "per_expert_layers_checked": len(c_layers),
        "unchecked_layers": unchecked,
        "checks_sentence": sentence,
        "passed": True,
    }
