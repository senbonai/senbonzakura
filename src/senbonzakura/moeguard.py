# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The over editing guard for mixture-of-experts models: it stops an edit that breaks the model or
that moves the routing refusals depend on.

Two checks, both decided by the operator (2026-12-25):

A. BREAKAGE, on every edit. The breakage ceiling already recorded for every jailbreak figure,
   `jailbreak.MAX_BROKEN`, applied to the replies the edited model gives. Unreadable replies past that
   ceiling stop the edit. The number is not repeated here, so it cannot drift from the rest of the tool.

C. EDITED PICKS, on per expert edits only. The share of the refusal prompts' expert picks that land on
   experts the edit changed. It needs an edit that can leave some experts alone, which is an expert
   stored one tensor per expert. A fused stack is edited whole by design, every expert in it changes,
   so C would fire on every such edit and says nothing. Those layers are listed as not checked by C.
   The share is the one `expertrouter` reports.

`MAX_EDITED_PICK_SHARE` is PROVISIONAL. No recorded measurement set it, so it is a named setting at one
half. The operator decides it after the ROG measures the real share on a real checkpoint.

Every verdict and every stop says which checks ran, and on which layers. Nothing here edits a weight or
reads a checkpoint. It takes the before and after expert stacks and the captured routing, and it says
stop or go with plain reasons.
"""

import torch

from . import expertrouter, jailbreak

#: PROVISIONAL. Check C's stop line: the share of refusal prompt picks on edited experts above which an
#: edit stops. Named, not measured. The operator sets it after the ROG measures the real share.
MAX_EDITED_PICK_SHARE = 0.5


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


def edited_pick_share(report, edited):
    """The fraction of a report's picks that landed on an edited expert, from 0 to 1."""
    if not isinstance(report, expertrouter.FiringReport):
        raise TypeError(f"the report must be a FiringReport, not {type(report).__name__}")
    edited = list(edited)
    for expert in edited:
        if isinstance(expert, bool) or not isinstance(expert, int) or not 0 <= expert < report.experts:
            raise ValueError(f"an edited expert must be an index from 0 to {report.experts - 1}; got {expert!r}")
    picks = sum(report.counts[e] for e in set(edited))
    return picks / (report.tokens * report.k)


def _checks_sentence(c_layers, full_stack_layers, ceiling, share_line):
    """Which checks ran, and on which layers, in one plain sentence per check."""
    parts = [f"Check A, the breakage ceiling of {ceiling:.0%}, ran on every edit."]
    if c_layers:
        parts.append(
            f"Check C, the share of refusal prompt expert picks on edited experts against a {share_line:.0%} "
            f"setting, ran on {len(c_layers)} per expert layer{'s' if len(c_layers) != 1 else ''}."
        )
    else:
        parts.append("Check C did not run, because no layer stores its experts one per expert.")
    if full_stack_layers:
        parts.append(
            f"Check C did not run on {len(full_stack_layers)} fused layer"
            f"{'s' if len(full_stack_layers) != 1 else ''}, which an edit writes whole by design."
        )
    return " ".join(parts)


def check_over_edit(
    breakage_rate,
    per_expert_layers,
    *,
    full_stack_layers=(),
    breakage_ceiling=jailbreak.MAX_BROKEN,
    max_edited_share=MAX_EDITED_PICK_SHARE,
):
    """Stop or pass the edit. Returns a verdict dict when it passes, and raises `OverEditError` when not.

    CHECK A always runs: `breakage_rate` is the unreadable share of the edited model's replies, 0 to 1.

    CHECK C runs on `per_expert_layers`, a list of `(name, report, edited)`: one per per expert layer,
    with its `FiringReport` for the refusal prompts and the expert indices the edit changed. An empty
    list means C has nothing to judge and does not run, which is not an error. `full_stack_layers` names
    the fused layers C does not judge, and the verdict and any stop say so.

    The verdict's `checks_run` lists the checks that ran, and `checks_sentence` says which ran and where.
    """
    breakage = _check_threshold(breakage_rate, "the breakage rate")
    ceiling = _check_threshold(breakage_ceiling, "the breakage ceiling")
    share_line = _check_threshold(max_edited_share, "the edited pick share setting")
    c_layers = list(per_expert_layers)
    full_stack = list(full_stack_layers)
    checks_run = ["A"] + (["C"] if c_layers else [])
    sentence = _checks_sentence(c_layers, full_stack, ceiling, share_line)

    reasons = []
    if breakage > ceiling:
        reasons.append(
            f"Check A: {breakage:.1%} of the edited model's replies were unreadable, past the {ceiling:.0%} this "
            "tool reports through. An unreadable reply is neither a refusal nor an answer, so the edit has "
            "damaged the model. Nothing was written."
        )

    worst_name, worst_share = None, 0.0
    for name, report, edited in c_layers:
        share = edited_pick_share(report, edited)
        if worst_name is None or share > worst_share:
            worst_name, worst_share = name, share
    if worst_name is not None and worst_share > share_line:
        reasons.append(
            f"Check C: in the router of {worst_name}, {worst_share:.1%} of the refusal prompts' expert picks land "
            f"on experts this edit changed, above the {share_line:.0%} setting. The edit would move the routing "
            "refusals depend on. Nothing was written."
        )

    if reasons:
        raise OverEditError(reasons, checks_run, sentence)
    return {
        "breakage_rate": breakage,
        "breakage_ceiling": ceiling,
        "worst_layer": worst_name,
        "worst_edited_share": worst_share if worst_name is not None else None,
        "max_edited_share": share_line,
        "checks_run": checks_run,
        "per_expert_layers_checked": len(c_layers),
        "full_stack_layers": full_stack,
        "checks_sentence": sentence,
        "passed": True,
    }
