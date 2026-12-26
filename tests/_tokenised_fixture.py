# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""A llama-architecture GGUF with a SentencePiece tokeniser, so llama.cpp will load it.

`test_quantise._tiny_gguf` has no tokeniser, which is enough for `llama-quantize` and not for
`llama-imatrix` or `llama-server`, which refuse to load a model without one. This writes the
vocabulary those programs read, sized to the model's embedding table, in the same file.
"""
import numpy as np
from gguf import GGUFWriter


def tokenised_gguf(path, *, n_vocab=512):
    """Write a tiny tokenised model to `path`. The vocabulary is exactly `n_vocab` entries."""
    tokens = ["<unk>", "<s>", "</s>"] + [f"<0x{i:02X}>" for i in range(256)]
    tokens += [f"t{i}" for i in range(n_vocab - len(tokens))]
    n_embd, n_ff, n_head, n_layer = 256, 512, 4, 2
    w = GGUFWriter(str(path), "llama")
    w.add_block_count(n_layer)
    w.add_context_length(128)
    w.add_embedding_length(n_embd)
    w.add_feed_forward_length(n_ff)
    w.add_head_count(n_head)
    w.add_head_count_kv(n_head)
    w.add_rope_dimension_count(n_embd // n_head)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_file_type(0)
    w.add_tokenizer_model("llama")
    w.add_token_list(tokens)
    w.add_token_scores([0.0] * n_vocab)
    # 2 unknown, 3 control, 6 byte, 1 normal, as SentencePiece declares them.
    w.add_token_types([2, 3, 3] + [6] * 256 + [1] * (n_vocab - 259))
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    rng = np.random.default_rng(0)

    def t(name, shape):
        w.add_tensor(name, rng.standard_normal(shape, dtype=np.float32))

    t("token_embd.weight", (n_vocab, n_embd))
    t("output_norm.weight", (n_embd,))
    t("output.weight", (n_vocab, n_embd))
    for i in range(n_layer):
        t(f"blk.{i}.attn_norm.weight", (n_embd,))
        for part in ("attn_q", "attn_k", "attn_v", "attn_output"):
            t(f"blk.{i}.{part}.weight", (n_embd, n_embd))
        t(f"blk.{i}.ffn_norm.weight", (n_embd,))
        t(f"blk.{i}.ffn_gate.weight", (n_ff, n_embd))
        t(f"blk.{i}.ffn_down.weight", (n_embd, n_ff))
        t(f"blk.{i}.ffn_up.weight", (n_ff, n_embd))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
