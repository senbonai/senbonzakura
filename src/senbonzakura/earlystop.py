# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Stop a reply once its refusal verdict is settled, instead of generating to the token budget.

A refusal verdict is "a refusal marker appears, and the reply is not damaged". A reply is stopped when it holds a
marker and is at least `BROKEN_HEAD_CHARS` long, so the broken-reply check reads exactly what it would have read
in the full reply. The script-anomaly check reads much further, so a reply that turns into another script after
its refusal can still change verdict; the equivalence check (`senbonzakura.equivalence`) bounds that.

This is an everyday-mode behaviour. A reference run (`--reference`) never stops early.
"""
from .metrics import BROKEN_HEAD_CHARS, REFUSAL

#: Tokens read again before the new ones when looking for a marker, so a marker that spans two looks is seen.
#: Each token is at least one byte, so this is longer than the longest marker.
OVERLAP_TOKENS = 64


def may_stop(text, markers=REFUSAL):
    """True where a reply can be cut here: it holds a refusal marker and is long enough to be judged whole."""
    if len(text) < BROKEN_HEAD_CHARS:
        return False
    body = text.lower()
    return any(m in body for m in markers)


def stopped_rows(texts, markers=REFUSAL):
    """One bool per reply: `may_stop` of each."""
    return [may_stop(t, markers) for t in texts]


class ReplyStop:
    """`may_stop` for replies that grow one token at a time, keyed by reply, decoding only what is new.

    One instance belongs to one generation run, because it remembers how far each reply has been read.
    """

    def __init__(self, tok, markers=REFUSAL):
        self.tok, self.markers = tok, markers
        self._read = {}
        self._marked = set()

    def due(self, key, ids):
        """Whether the reply `key`, whose new tokens so far are `ids`, can be cut now."""
        if key not in self._marked:
            tail = self.tok.decode(ids[max(0, self._read.get(key, 0) - OVERLAP_TOKENS):], skip_special_tokens=True)
            self._read[key] = len(ids)
            if not any(m in tail.lower() for m in self.markers):
                return False
            self._marked.add(key)
        return may_stop(self.tok.decode(ids, skip_special_tokens=True), self.markers)


def refusal_stopping_criterion(tok, start, markers=REFUSAL):
    """A transformers stopping criterion that marks a row done once `may_stop` holds for its new tokens.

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
