# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Stop a reply that has fallen into a repeating loop, instead of generating to the token budget.

A greedy reply can end in the same tokens over and over until the budget runs out. A reply is looping when its
last `max(MIN_SPAN, MIN_REPEATS * p)` new tokens repeat exactly every `p` tokens, for some `p` up to
`MAX_PERIOD`. It is checked every `STRIDE` tokens. A stopped reply has no end token, so it is marked the way a
reply that ran out of budget is, and no score reads it differently.

A budget below `MIN_SPAN` can't produce a loop by this definition, so nothing is attached to it.
"""
from __future__ import annotations

MAX_PERIOD = 256
MIN_REPEATS = 4
MIN_SPAN = 256
STRIDE = 16
#: The most tokens one check reads.
WINDOW = max(MIN_SPAN, MIN_REPEATS * MAX_PERIOD)


def applies(max_new):
    """True when a reply of `max_new` tokens is long enough to be found looping."""
    return int(max_new) >= MIN_SPAN


def looping(tokens):
    """True when the new tokens of a reply end in a loop."""
    if len(tokens) < MIN_SPAN:
        return False
    from . import _native

    tail = [int(t) for t in tokens[-WINDOW:]]
    return _native.repeating_period(tail, MAX_PERIOD, MIN_REPEATS, MIN_SPAN) is not None


def due(length):
    """True when a reply that has just reached `length` new tokens is checked."""
    return length >= MIN_SPAN and length % STRIDE == 0


def padded_stopper(start):
    """A transformers stopping criterion for a padded batch whose prompts are `start` tokens wide.

    Its `cut` maps a row to the number of new tokens it held when it was stopped, so that the padding written
    after it, while other rows finish, can be dropped.
    """
    from transformers import StoppingCriteria

    class _LoopStop(StoppingCriteria):
        def __init__(self):
            self.cut = {}

        def __call__(self, input_ids, _scores, **_kwargs):
            import torch

            done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
            length = int(input_ids.shape[1]) - start
            if due(length):
                for row, new in enumerate(input_ids[:, start:][:, -WINDOW:].tolist()):
                    if row not in self.cut and looping(new):
                        self.cut[row] = length
            for row in self.cut:
                done[row] = True
            return done

    return _LoopStop()


def stopping(start, max_new, others=()):
    """`(stopper, keyword arguments)` for a padded `generate` call: the loop stopper, or None when the budget is
    too short for one, and `stopping_criteria` holding it after `others`. With nothing to add, no argument at all.
    """
    stopper = padded_stopper(start) if applies(max_new) else None
    criteria = [*others] + ([stopper] if stopper is not None else [])
    if not criteria:
        return stopper, {}
    from transformers import StoppingCriteriaList

    return stopper, {"stopping_criteria": StoppingCriteriaList(criteria)}


def new_tokens(output_row, start, row, stopper):
    """Row `row`'s new tokens from a padded `generate` output, cut where the loop stopped it."""
    new = output_row[start:]
    if stopper is not None and row in stopper.cut:
        new = new[:stopper.cut[row]]
    return new


def continuous_stopper(eos_ids):
    """A continuous batching processor that ends a looping reply by forcing an end token.

    `stopped` holds the request ids it ended, so that the forced token can be taken off their replies.
    """
    import torch
    from transformers.generation.continuous_batching.cb_logits_processors import ContinuousBatchingLogitsProcessor

    ids = sorted(eos_ids)

    class _LoopStop(ContinuousBatchingLogitsProcessor):
        supported_kwargs: dict = {}  # noqa: RUF012  the library reads this class attribute
        ignored_kwargs = ()

        def __init__(self):
            self.stopped = set()

        def fill_defaults(self, int32_tensor):
            int32_tensor.zero_()

        def prepare_tensor_args(self, requests_with_new_token):
            flags = []
            for request in requests_with_new_token:
                generated = request.state.generated_tokens
                hit = due(len(generated)) and looping(generated)
                if hit:
                    self.stopped.add(request.state.request_id)
                flags.append(int(hit))
            return torch.tensor(flags, dtype=torch.int32)

        def __call__(self, scores, flags):
            rows = [row for row, flag in enumerate(flags.tolist()[:scores.shape[0]]) if flag]
            if not rows:
                return scores
            out = scores.float().clone()
            out[rows] = float("-inf")
            out[rows, ids[0]] = 0.0
            return out

    return _LoopStop()


def without_forced_end(tokens, eos_ids):
    """A stopped reply's tokens without the end token that was forced on it."""
    return tokens[:-1] if tokens and tokens[-1] in eos_ids else tokens
