# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""What `gguf_import` needs beyond a name table for the designs whose tensors llama.cpp merges, splits or reorders.

Each function here undoes one step of llama.cpp's converter (`conversion/qwen.py`, `qwen4exp.py`, `lfm2.py`,
`lfm3.py`), or reads the settings that design records back into Hugging Face's spelling. The tensor functions work on
torch tensors and know nothing about files; the settings functions take a `field(suffix)` reader of the header.
"""

from __future__ import annotations


def reorder_v_heads(tensor, dim, key_heads, value_heads, size):
    """Put value heads that llama.cpp tiled (`[K0, K1, K0, K1]`) back into Hugging Face's groups (`[K0, K0, K1, K1]`).

    `dim` holds `value_heads * size` numbers. Nothing changes when there is one value head per key head.
    """
    per_key = value_heads // key_heads
    if per_key == 1:
        return tensor
    shape = list(tensor.shape)
    dim %= len(shape)
    grouped = tensor.reshape(*shape[:dim], per_key, key_heads, size, *shape[dim + 1 :])
    return grouped.transpose(dim, dim + 1).reshape(shape)


def undo_value_order(name, tensor, config):
    """`tensor` for the Hugging Face name `name`, with llama.cpp's value head order undone (the gated delta net)."""
    if ".linear_attn." not in name:
        return tensor
    text = config.get_text_config()
    keys, values = int(text.linear_num_key_heads), int(text.linear_num_value_heads)
    key_width = keys * int(text.linear_key_head_dim)
    value_dim = int(text.linear_value_head_dim)

    def back(part, dim, size):
        return reorder_v_heads(part, dim, keys, values, size)

    leaf = name.split(".linear_attn.", 1)[1]
    if leaf == "in_proj_qkv.weight":
        return _after(tensor, 2 * key_width, lambda rest: back(rest, 0, value_dim))
    if leaf == "conv1d.weight":
        return _after(tensor, 2 * key_width, lambda rest: back(rest, 0, value_dim))
    if leaf == "in_proj_z.weight":
        return back(tensor, 0, value_dim)
    if leaf in ("in_proj_a.weight", "in_proj_b.weight", "A_log", "dt_bias"):
        return back(tensor, 0, 1)
    if leaf == "out_proj.weight":
        return back(tensor, 1, value_dim)
    return tensor


def _after(tensor, rows, change):
    """`tensor` with `change` applied to everything past its first `rows` rows."""
    import torch

    return torch.cat([tensor[:rows], change(tensor[rows:])], dim=0)


def interleave_qkvz(qkv, z, config):
    """Qwen3-Next's fused `in_proj_qkvz`, head by head, from llama.cpp's `attn_qkv` (all q, all k, all v) and gate."""
    import torch

    text = config.get_text_config()
    keys = int(text.linear_num_key_heads)
    size = int(text.linear_key_head_dim)
    value = int(text.linear_num_value_heads) // keys * int(text.linear_value_head_dim)
    width = qkv.shape[1]
    q, k, v = qkv.split([keys * size, keys * size, keys * value])
    parts = [q.reshape(keys, size, width), k.reshape(keys, size, width), v.reshape(keys, value, width)]
    parts.append(z.reshape(keys, value, width))
    return torch.cat(parts, dim=1).reshape(-1, width)


def _set(out, name, value):
    if value is not None:
        out[name] = value


def _rope(out, field, theta_key="rope.freq_base"):
    """`rope_parameters` for a design that records its multimodal sections and the size of the rotated part."""
    theta = field(theta_key)
    params = {"rope_type": "default"}
    if theta is not None:
        params["rope_theta"] = float(theta)
    turned, head = field("rope.dimension_count"), field("attention.key_length")
    if turned and head:
        params["partial_rotary_factor"] = int(turned) / int(head)
    sections = field("rope.dimension_sections")
    if sections:
        params["mrope_section"] = [int(s) for s in sections[:3]]
        params["mrope_interleaved"] = True
    out["rope_parameters"] = params


def _layers(out, field):
    """`num_hidden_layers` without the draft (MTP) blocks llama.cpp appends to the block count."""
    blocks, draft = int(field("block_count") or 0), int(field("nextn_predict_layers") or 0)
    out["num_hidden_layers"] = blocks - draft
    return blocks - draft


def _gated_delta(out, field, other="full_attention"):
    """The gated delta net settings and the layer kinds of Qwen3-Next, Qwen3.5 and Qwen4."""
    layers = _layers(out, field)
    _set(out, "linear_conv_kernel_dim", field("ssm.conv_kernel"))
    _set(out, "linear_key_head_dim", field("ssm.state_size"))
    _set(out, "linear_num_key_heads", field("ssm.group_count"))
    heads, inner = field("ssm.time_step_rank"), field("ssm.inner_size")
    if heads and inner:
        out["linear_num_value_heads"] = int(heads)
        out["linear_value_head_dim"] = int(inner) // int(heads)
    recurrent = field("attention.recurrent_layers")
    if recurrent:
        kinds = [bool(r) for r in recurrent[:layers]]
    else:
        every = int(field("full_attention_interval") or 4)
        kinds = [(i + 1) % every != 0 for i in range(layers)]
    out["layer_types"] = ["linear_attention" if linear else other for linear in kinds]


def _experts(out, field):
    _set(out, "num_experts", field("expert_count"))
    _set(out, "num_experts_per_tok", field("expert_used_count"))
    _set(out, "moe_intermediate_size", field("expert_feed_forward_length"))
    _set(out, "shared_expert_intermediate_size", field("expert_shared_feed_forward_length"))


def qwen35(out, field, _tensors):
    _rope(out, field)
    _gated_delta(out, field)
    if field("expert_count"):
        _experts(out, field)


def qwen3next(out, field, _tensors):
    qwen35(out, field, _tensors)
    out["rope_parameters"].pop("mrope_section", None)


def _padding(entries, table):
    """The multiple the n-gram table's rows were padded to (the checkpoint's shard count, 512 for Qwen4), or None."""
    if table is None:
        return None
    rows = max(int(d) for d in table.shape)
    return next((d for d in (128 << i for i in range(12)) if -(-entries // d) * d == rows), None)


def qwen4exp(out, field, tensors):
    _rope(out, field)
    _gated_delta(out, field, other="indexed_attention")
    _experts(out, field)
    _set(out, "hc_count", field("hyper_connection.count"))
    _set(out, "hc_lowrank", field("hyper_connection.low_rank"))
    _set(out, "indexer_n_heads", field("attention.indexer.head_count"))
    _set(out, "indexer_head_dim", field("attention.indexer.key_length"))
    _set(out, "indexer_budget", field("attention.indexer.top_k"))
    ratios = [r for r in field("attention.compress_ratios") or [] if r]
    if ratios:
        out["indexer_compress_ratio"] = int(ratios[0])
        out["indexer_kv_heads"] = 1
    ple = field("ple.layers")
    if not ple:
        out["ple_layer_ids"] = []
        return
    out["ple_layer_ids"] = [int(i) + 1 for i in ple]
    _set(out, "ngram_size", field("ple.ngram_size"))
    _set(out, "heads_per_ngram", field("ple.heads_per_ngram"))
    _set(out, "ple_conv_kernel_size", field("ple.conv_kernel"))
    _set(out, "eos_token_id", field("ple.eos_token_id"))
    _set(out, "image_token_id", field("ple.image_token_id"))
    per_head, sizes = field("embedding_length_per_layer_input"), field("ple.head_vocab_sizes")
    if per_head and sizes:
        out["ple_embed_dim"] = int(per_head) * len(sizes)
    if sizes:
        out["ngram_vocab_size_base"] = int(sizes[0])
        table = tensors.get("per_layer_token_embd.weight")
        _set(out, "make_ngram_vocab_size_divisible_by", _padding(sum(sizes), table))


#: Qwen4's n-gram hash constants, which llama.cpp keeps in the header: Hugging Face buffer name, header key.
PLE_BUFFERS = (
    ("layer_multipliers", "ple.layer_multipliers"),
    ("ngram_heads_offsets", "ple.head_offsets"),
    ("ngram_heads_vocab_sizes", "ple.head_vocab_sizes"),
)


def deepstack(out, field, _tensors):
    sections = field("rope.dimension_sections")
    if sections:
        theta = field("rope.freq_base")
        out["rope_parameters"] = {
            "rope_type": "default",
            "mrope_section": [int(s) for s in sections[:3]],
            "mrope_interleaved": True,
            **({"rope_theta": float(theta)} if theta is not None else {}),
        }
    if field("expert_count"):
        _set(out, "num_experts", field("expert_count"))
        _set(out, "num_experts_per_tok", field("expert_used_count"))
        _set(out, "moe_intermediate_size", field("expert_feed_forward_length"))


def qwen_vl(out, field, _tensors):
    deepstack(out, field, _tensors)
    if "rope_parameters" in out:
        out["rope_parameters"].pop("mrope_interleaved")


def _per_layer_heads(out, field):
    """LFM stores 0 key and value heads for a convolution layer; the rest have the model's count."""
    heads = field("attention.head_count_kv")
    if not isinstance(heads, list):
        return []
    out["num_key_value_heads"] = int(max(heads))
    return heads


def lfm2moe(out, field, _tensors):
    heads = _per_layer_heads(out, field)
    out["layer_types"] = ["full_attention" if h else "conv" for h in heads]
    _set(out, "conv_L_cache", field("shortconv.l_cache"))
    _set(out, "norm_eps", field("attention.layer_norm_rms_epsilon"))
    _set(out, "num_dense_layers", field("leading_dense_block_count"))
    _set(out, "num_experts", field("expert_count"))
    _set(out, "num_experts_per_tok", field("expert_used_count"))
    _set(out, "moe_intermediate_size", field("expert_feed_forward_length"))


def lfm3(out, field, tensors):
    heads = _per_layer_heads(out, field)
    sliding = field("attention.sliding_window_pattern") or [False] * len(heads)
    out["layer_types"] = [
        ("sliding_attention" if s else "full_attention") if h else "conv" for h, s in zip(heads, sliding, strict=False)
    ]
    _set(out, "conv_L_cache", field("shortconv.l_cache"))
    _set(out, "norm_eps", field("attention.layer_norm_rms_epsilon"))
    _set(out, "sliding_window", field("attention.sliding_window"))
    out["use_attention_gate"] = any(t.endswith(".attn_gate.weight") for t in tensors)
    out["use_sandwich_norm"] = any(t.endswith(".post_attention_norm.weight") for t in tensors)
    full = {"rope_type": "default", "rope_theta": float(field("rope.freq_base") or 1_000_000.0)}
    freqs = tensors.get("rope_freqs.weight")
    if freqs is not None:
        values = freqs.data.reshape(-1)
        turned = int((values < 1e29).sum())
        if turned < values.size:
            full.update(rope_type="proportional", partial_rotary_factor=turned / values.size)
    window = {"rope_type": "default", "rope_theta": float(field("rope.freq_base_swa") or full["rope_theta"])}
    out["rope_parameters"] = {"full_attention": full, "sliding_attention": window}
