# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Stand ins for a model, a tokenizer and a catalogue, small enough to reason about by hand.

Every row here is made up. Nothing is a real benchmark item, harmful or otherwise.
"""
import hashlib
import json
import re
from types import SimpleNamespace

V = 128


class WordTok:
    """One token per word, with its leading space attached, so " A" is a single token."""

    bos_token_id = None
    eos_token_id = 1
    pad_token_id = 0

    def __init__(self):
        self.vocab = {}

    def _id(self, word):
        if word not in self.vocab:
            self.vocab[word] = 2 + len(self.vocab)
            assert self.vocab[word] < V
        return self.vocab[word]

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [self._id(w) for w in re.findall(r"\s?\S+", text)]}


def table_model(tok, rows, torch_module=None):
    """A model whose next-token logits depend only on the current token: `rows[word]` = {next: logit}."""
    import torch

    table = torch.zeros(V, V)
    for word, nexts in rows.items():
        for nxt, value in nexts.items():
            table[tok._id(word), tok._id(nxt)] = value

    class Model:
        device = torch.device("cpu")

        def __call__(self, input_ids=None, attention_mask=None, logits_to_keep=None):
            logits = table[input_ids]
            if logits_to_keep is not None:
                # As transformers reads it: a tensor of indices along the sequence axis.
                logits = logits[:, logits_to_keep, :]
            return SimpleNamespace(logits=logits)

    return Model()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_catalogue(root, sets):
    """Write a catalogue folder. `sets` maps id -> (kind, items, extra record fields). Returns the folder."""
    entries = []
    for sid, (kind, items, extra) in sets.items():
        rev = "r" + sid
        body = ("\n".join(json.dumps(i) for i in items) + "\n").encode()
        record = {"format": 1, "id": sid, "name": sid.upper(), "kind": kind, "items": len(items), "revision": rev,
                  "items_file": {"path": "items.jsonl", "bytes": len(body), "sha256": sha(body)},
                  "tells_you": "a made up set", **extra}
        raw = json.dumps(record).encode()
        folder = root / "benchmarks" / sid / rev
        folder.mkdir(parents=True)
        (folder / "items.jsonl").write_bytes(body)
        (folder / "benchmark.json").write_bytes(raw)
        entries.append({"id": sid, "name": sid.upper(), "category": "test", "kind": kind, "items": len(items),
                        "bytes": len(body), "tells_you": "a made up set",
                        "benchmark_json": {"path": f"benchmarks/{sid}/{rev}/benchmark.json", "sha256": sha(raw)}})
    index = {"format": 1, "benchmarks": entries, "total_bytes": 123}
    (root / "benchmarks" / "catalogue.json").write_text(json.dumps(index))
    return root
