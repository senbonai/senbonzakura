# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The router check for a mixture of experts: which experts a router sends a prompt to.

A mixture-of-experts layer picks `k` experts per token from the router's logits. An edit that
removes a direction from one expert changes the answer only for the tokens that reach that expert,
so before anything is blamed on an edit the report has to say which experts fire on the prompts the
model refuses. Gap 2 of the research (Q-759.2) found the public write up saying "still refuses" and
"loops" two experts apart, which is why this is a report and not a guess.

This module is the arithmetic only. It takes router logits already captured from a forward pass,
`[tokens, experts]`, and counts the top `k` picks. It does not run a model, it does not decide what
an over edit is, and it does not change any weight. The router itself is never edited (see
`streambake`, which leaves every router alone by design).
"""

from dataclasses import dataclass

import torch


def _check_logits(router_logits):
    """Refuse anything that is not a finite float matrix of logits, with the reason."""
    if not torch.is_tensor(router_logits):
        raise ValueError(f"router logits must be a torch tensor, not {type(router_logits).__name__}")
    if router_logits.dim() != 2:
        raise ValueError(
            f"router logits must be [tokens, experts], a 2-D tensor; got shape {tuple(router_logits.shape)}"
        )
    if not torch.is_floating_point(router_logits):
        raise ValueError(f"router logits must be a floating point tensor, not {router_logits.dtype}")
    if router_logits.shape[1] < 1:
        raise ValueError("router logits name no experts: the expert axis has length 0")
    if not bool(torch.isfinite(router_logits).all()):
        raise ValueError("router logits contain NaN or infinity, so no expert ranking is meaningful")


def _check_k(k, experts):
    """`k` is how many experts fire per token: a whole number from 1 to the expert count."""
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError(f"experts per token must be a whole number, not {k!r}")
    if not 1 <= k <= experts:
        raise ValueError(f"experts per token must be from 1 to the expert count {experts}; got {k}")


def top_k_experts(router_logits, k):
    """The `k` experts each token is routed to, as `[tokens, k]` indices, highest logit first.

    Computed in float32 whatever the stored dtype, so a bfloat16 router ranks the same way as its
    float32 copy. Ties are broken by the lower expert index, as `torch.topk` does on CPU.
    """
    _check_logits(router_logits)
    _check_k(k, router_logits.shape[1])
    return torch.topk(router_logits.float(), k, dim=1).indices


def firing_counts(router_logits, k):
    """How many tokens each expert receives, as an int64 `[experts]` tensor. The total is `tokens * k`."""
    indices = top_k_experts(router_logits, k)
    return torch.bincount(indices.flatten(), minlength=router_logits.shape[1])


@dataclass(frozen=True)
class FiringReport:
    """Which experts fire on a set of prompts, one router layer at a time.

    `counts[e]` is the number of (token, slot) picks that went to expert `e`. The picks sum to
    `tokens * k`, so `share(e)` is the expert's part of all the routing the prompts caused.
    """

    experts: int
    k: int
    tokens: int
    counts: tuple

    def share(self, expert):
        """The fraction of this report's picks that went to `expert`, from 0 to 1."""
        if not isinstance(expert, int) or isinstance(expert, bool) or not 0 <= expert < self.experts:
            raise ValueError(f"expert must be an index from 0 to {self.experts - 1}; got {expert!r}")
        return self.counts[expert] / (self.tokens * self.k)

    def ranked(self, limit=None):
        """`(expert, picks, share)` from the most used expert down. Ties go to the lower index."""
        order = sorted(range(self.experts), key=lambda e: (-self.counts[e], e))
        rows = [(e, self.counts[e], self.share(e)) for e in order]
        if limit is None:
            return rows
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError(f"limit must be a whole number from 1; got {limit!r}")
        return rows[:limit]


def report_from_indices(indices, experts):
    """The report from the experts a router actually selected, as `[tokens, k]` integer indices.

    This is what the capture uses. A router's own selection is the truth: some families rank with a
    bias or a sigmoid, so re-ranking its logits could name different experts than it routed to.

    Refuses an empty set of tokens: with no routing there is no share to report, and a share of
    zero for every expert would read as "no expert fires" when nothing was measured.
    """
    if not torch.is_tensor(indices) or indices.dim() != 2:
        raise ValueError(f"selected experts must be a [tokens, k] tensor; got {getattr(indices, 'shape', indices)!r}")
    if indices.is_floating_point() or indices.is_complex() or indices.dtype == torch.bool:
        raise ValueError(f"selected experts must be integer indices, not {indices.dtype}")
    if isinstance(experts, bool) or not isinstance(experts, int) or experts < 1:
        raise ValueError(f"the expert count must be a whole number from 1; got {experts!r}")
    k = int(indices.shape[1])
    if k < 1:
        raise ValueError("the router selected no experts per token, so no share can be reported")
    if indices.numel() and (int(indices.min()) < 0 or int(indices.max()) >= experts):
        raise ValueError(f"a selected expert index falls outside 0 to {experts - 1}; the router and the count disagree")
    tokens = int(indices.shape[0])
    if tokens == 0:
        raise ValueError(
            "no tokens were routed, so there is no firing report to give; the prompts produced no router output"
        )
    counts = torch.bincount(indices.flatten().to(torch.int64), minlength=experts)
    return FiringReport(experts=experts, k=k, tokens=tokens, counts=tuple(int(c) for c in counts.tolist()))


def firing_report(router_logits, k):
    """The report for one router layer, ranking its logits top k (see `report_from_indices` for routed indices)."""
    return report_from_indices(top_k_experts(router_logits, k), int(router_logits.shape[1]))
