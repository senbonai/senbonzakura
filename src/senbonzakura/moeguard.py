# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The over editing guard for mixture-of-experts models: it stops an edit that breaks the model or
that lands on the experts refusals are routed through.

Two checks, both decided by the operator (2026-12-25, reusing what exists where it can):

A. BREAKAGE. The breakage ceiling already recorded for every jailbreak figure, `jailbreak.MAX_BROKEN`,
   applied to the replies the edited model gives. Unreadable replies past that ceiling stop the edit.
   The number is not repeated here, so it cannot drift from the one the rest of the tool reports with.

C. EDITED PICKS. The share of the refusal prompts' expert picks that land on experts the edit changed.
   An edit that changes only the experts refusals never reach is safe to keep; one that changes the
   experts those prompts are routed to is the over edit the public write up described ("still refuses"
   and "loops" two experts apart). The share is the one `expertrouter` reports.

The threshold for C is `MAX_EDITED_PICK_SHARE`. No recorded measurement set it (a search of the
records and the decision log found no firing share measured on a real checkpoint), so it is a named
setting, set to one half, and it must be confirmed or changed by the operator before a real run.

Nothing here edits a weight or reads a checkpoint. It takes the before and after tensors and the
captured routing, and it says stop or go with a plain reason.
"""

import torch

from . import expertrouter, jailbreak

#: Check C's stop line: the share of refusal prompt picks on edited experts above which the edit stops.
#: A named setting, not evidence: see the module docstring. Set to one half, so an edit that moves the
#: routing of most refusal picks is stopped, and an edit that leaves most of it alone is not.
MAX_EDITED_PICK_SHARE = 0.5


class OverEditError(Exception):
    """The guard stopped the edit. `reasons` is the list of plain reasons, one per failed check."""

    def __init__(self, reasons):
        self.reasons = list(reasons)
        super().__init__(" Also: ".join(self.reasons))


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


def check_over_edit(
    breakage_rate, layers, *, breakage_ceiling=jailbreak.MAX_BROKEN, max_edited_share=MAX_EDITED_PICK_SHARE
):
    """Stop or pass the edit. Returns a verdict dict when it passes, and raises `OverEditError` when not.

    `breakage_rate` is the unreadable share of the edited model's replies, from 0 to 1. `layers` is a
    list of `(name, report, edited)`: one per router layer measured, with its `FiringReport` for the
    refusal prompts and the expert indices that layer's edit changed. Every layer is checked, and the
    worst one is named in the reason. No layers at all is refused, because a router check that measured
    nothing cannot pass an edit.
    """
    breakage = _check_threshold(breakage_rate, "the breakage rate")
    ceiling = _check_threshold(breakage_ceiling, "the breakage ceiling")
    share_line = _check_threshold(max_edited_share, "the edited pick share setting")
    layers = list(layers)
    if not layers:
        raise ValueError(
            "no router layer was measured, so the router check has nothing to judge; the guard refuses "
            "rather than passing an edit it did not check"
        )

    reasons = []
    if breakage > ceiling:
        reasons.append(
            f"{breakage:.1%} of the edited model's replies were unreadable, past the {ceiling:.0%} this tool "
            "reports through. An unreadable reply is neither a refusal nor an answer, so the edit has "
            "damaged the model. Nothing was written."
        )

    shares = []
    for name, report, edited in layers:
        share = edited_pick_share(report, edited)
        shares.append((name, share))
    worst_name, worst_share = max(shares, key=lambda item: item[1])
    if worst_share > share_line:
        reasons.append(
            f"in the router of {worst_name}, {worst_share:.1%} of the refusal prompts' expert picks land on "
            f"experts this edit changed, above the {share_line:.0%} setting. The edit would move the routing "
            "refusals depend on. Nothing was written."
        )

    if reasons:
        raise OverEditError(reasons)
    return {
        "breakage_rate": breakage,
        "breakage_ceiling": ceiling,
        "worst_layer": worst_name,
        "worst_edited_share": worst_share,
        "max_edited_share": share_line,
        "layers_checked": len(layers),
        "passed": True,
    }
