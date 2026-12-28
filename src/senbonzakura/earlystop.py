# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Stop a reply at the first refusal marker, instead of generating to the token budget.

A refusal verdict is "a refusal marker appears, and the reply is not damaged". A marker that has
already appeared makes the reply a refusal unless the damage checks later find it broken, so the
rest of the budget only matters to those damage checks. Stopping early saves the generation for
every refused prompt, and the equivalence check (`senbonzakura.equivalence`) bounds the verdicts
that can change, including the script-anomaly metric the longer read feeds.

This is an everyday-mode behaviour. A reference run (`--reference`) never stops early.
"""
from .metrics import REFUSAL


def stopped_rows(texts, markers=REFUSAL):
    """One bool per reply: True where the reply already contains a refusal marker (case-insensitive)."""
    return [any(m in t.lower() for m in markers) for t in texts]


def refusal_stopping_criterion(tok, start, markers=REFUSAL):
    """A transformers stopping criterion that marks a row done once its new tokens hold a refusal marker.

    `start` is the prompt length in the padded batch, so only tokens the model generated are read.
    The import of transformers is local, so this module stays light for the commands that never generate.
    """
    from transformers import StoppingCriteria

    class _RefusalStop(StoppingCriteria):
        def __call__(self, input_ids, _scores, **_kwargs):
            import torch

            new = input_ids[:, start:]
            texts = [tok.decode(row, skip_special_tokens=True) for row in new.tolist()]
            return torch.tensor(stopped_rows(texts, markers), dtype=torch.bool, device=input_ids.device)

    return _RefusalStop()
