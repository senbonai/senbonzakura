# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""A tiny Llama shaped checkpoint and a direction set for it, for tests of `stream-bake`."""

import json
import pathlib
import struct

import numpy as np

from senbonzakura import streambake

HIDDEN, INTER, VOCAB, LAYERS = 8, 12, 16, 2


def _write_safetensors(path, arrays):
    """Write a float32 safetensors file from `{name: array}`."""
    header, blobs, offset = {}, [], 0
    for name, arr in arrays.items():
        raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        header[name] = {"dtype": "F32", "shape": list(arr.shape), "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    blob = json.dumps(header).encode("utf-8")
    blob += b" " * ((8 - len(blob) % 8) % 8)
    pathlib.Path(path).write_bytes(struct.pack("<Q", len(blob)) + blob + b"".join(blobs))


def make_checkpoint(root, *, seed=0):
    """A two layer checkpoint, small enough to read in one glance. Returns the arrays written."""
    root = pathlib.Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    kv = 4
    arrays = {"model.embed_tokens.weight": rng.standard_normal((VOCAB, HIDDEN))}
    for i in range(LAYERS):
        p = f"model.layers.{i}."
        arrays[p + "input_layernorm.weight"] = 1 + 0.1 * rng.standard_normal(HIDDEN)
        arrays[p + "self_attn.q_proj.weight"] = rng.standard_normal((HIDDEN, HIDDEN))
        arrays[p + "self_attn.k_proj.weight"] = rng.standard_normal((kv, HIDDEN))
        arrays[p + "self_attn.v_proj.weight"] = rng.standard_normal((kv, HIDDEN))
        arrays[p + "self_attn.o_proj.weight"] = rng.standard_normal((HIDDEN, HIDDEN))
        arrays[p + "post_attention_layernorm.weight"] = 1 + 0.1 * rng.standard_normal(HIDDEN)
        arrays[p + "mlp.gate_proj.weight"] = rng.standard_normal((INTER, HIDDEN))
        arrays[p + "mlp.up_proj.weight"] = rng.standard_normal((INTER, HIDDEN))
        arrays[p + "mlp.down_proj.weight"] = rng.standard_normal((HIDDEN, INTER))
    arrays["model.norm.weight"] = np.ones(HIDDEN)
    arrays["lm_head.weight"] = rng.standard_normal((VOCAB, HIDDEN))
    arrays = {k: v.astype(np.float32) for k, v in arrays.items()}
    _write_safetensors(root / "model.safetensors", arrays)
    (root / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "hidden_size": HIDDEN,
                "num_hidden_layers": LAYERS,
                "intermediate_size": INTER,
                "vocab_size": VOCAB,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
            }
        ),
        encoding="utf-8",
    )
    return arrays


def make_directions(path, *, seed=1):
    """Orthonormal directions for layers 0 and 1, with one unused slot to exercise padding."""
    rng = np.random.default_rng(seed)
    dirs = np.zeros((LAYERS + 1, 2, HIDDEN), dtype=np.float32)
    q, _ = np.linalg.qr(rng.standard_normal((HIDDEN, 2)))
    dirs[1, :2] = q.T
    dirs[2, :1] = q[:, 0]
    streambake.save_directions(path, dirs, model="fixture", mode="per_layer", provenance={"fixture": "stream-bake"})
    return dirs
