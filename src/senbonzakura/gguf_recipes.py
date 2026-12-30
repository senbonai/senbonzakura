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


def _listed(value, layers, default=None):
    """A per layer header value as a list, whether the file records one number or one per layer."""
    if isinstance(value, list):
        return value
    return [default if value is None else value] * layers


def gemma4(out, field, tensors):
    layers = int(field("block_count") or 0)
    windowed = [bool(w) for w in _listed(field("attention.sliding_window_pattern"), layers, False)]
    wide, narrow = field("attention.key_length"), field("attention.key_length_swa")
    heads = _listed(field("attention.head_count_kv"), layers)
    _set(out, "head_dim", narrow or wide)
    out["per_layer_config"] = {
        i: {"head_dim": int(wide), **({"num_key_value_heads": int(heads[i])} if heads[i] is not None else {})}
        for i, window in enumerate(windowed)
        if wide and not window
    }
    local = [int(h) for h, window in zip(heads, windowed, strict=False) if window and h is not None]
    if local:
        out["num_key_value_heads"] = local[0]
    elif heads and heads[0] is not None:
        out["num_key_value_heads"] = int(heads[0])
    forward = field("feed_forward_length")
    if isinstance(forward, list):
        out["intermediate_size"] = int(min(forward))
        out["use_double_wide_mlp"] = len(set(forward)) > 1
    _set(out, "final_logit_softcapping", field("final_logit_softcapping"))
    _set(out, "sliding_window", field("attention.sliding_window"))
    _set(out, "num_kv_shared_layers", field("attention.shared_kv_layers"))
    out["attention_k_eq_v"] = any(
        f"blk.{i}.attn_k.weight" in tensors and f"blk.{i}.attn_v.weight" not in tensors
        for i, window in enumerate(windowed)
        if not window
    )
    out["hidden_size_per_layer_input"] = int(field("embedding_length_per_layer_input") or 0)
    table = tensors.get("per_layer_token_embd.weight")
    if table is not None:
        out["vocab_size_per_layer_input"] = max(int(d) for d in table.shape)
    experts = field("expert_count")
    out["enable_moe_block"] = bool(experts)
    if experts:
        out["num_experts"] = int(experts)
        _set(out, "top_k_experts", field("expert_used_count"))
        _set(out, "moe_intermediate_size", field("expert_feed_forward_length"))
    full = {"rope_type": "default", "rope_theta": float(field("rope.freq_base") or 1_000_000.0)}
    freqs = tensors.get("rope_freqs.weight")
    if freqs is not None:
        values = freqs.data.reshape(-1)
        turned = int((values < 1e29).sum())
        if turned < values.size:
            full.update(rope_type="proportional", partial_rotary_factor=turned / values.size)
    window = {"rope_type": "default", "rope_theta": float(field("rope.freq_base_swa") or 10_000.0)}
    rotated = field("rope.dimension_count_swa")
    if rotated and narrow and int(rotated) < int(narrow):
        window["partial_rotary_factor"] = int(rotated) / int(narrow)
    out["rope_parameters"] = {"full_attention": full, "sliding_attention": window}


def inkling2_loop(out, field, _tensors):
    layers = int(field("block_count") or 0)
    windowed = [bool(w) for w in _listed(field("attention.sliding_window_pattern"), layers, False)]
    out["layer_types"] = ["hybrid_sliding" if window else "hybrid" for window in windowed]
    for key, name, swa_name in (
        ("attention.head_count", "num_attention_heads", "swa_num_attention_heads"),
        ("attention.head_count_kv", "num_key_value_heads", "swa_num_key_value_heads"),
    ):
        counts = _listed(field(key), layers)
        for count, window in zip(counts, windowed, strict=False):
            if count is not None:
                out[swa_name if window else name] = int(count)
    for key, name in (
        ("attention.key_length", "head_dim"),
        ("attention.key_length_swa", "swa_head_dim"),
        ("attention.sliding_window", "sliding_window_size"),
        ("attention.relative_length", "d_rel"),
        ("attention.relative_extent", "rel_extent"),
        ("attention.log_scale_floor", "log_scaling_n_floor"),
        ("attention.log_scale_alpha", "log_scaling_alpha"),
        ("attention.qk_clip", "qk_l2_clip_threshold"),
        ("attention.relative_clip", "rel_l2_clip_threshold"),
        ("shortconv.l_cache", "conv_kernel_size"),
        ("expert_feed_forward_length", "moe_intermediate_size"),
        ("expert_count", "n_routed_experts"),
        ("expert_used_count", "num_experts_per_tok"),
        ("expert_weights_scale", "route_scale"),
        ("attn_res.block_size", "n_layers_per_attn_res_block"),
        ("activation.situ_beta", "mlp_gate_softcap"),
        ("activation.situ_linear_beta", "mlp_up_softcap"),
        ("final_logit_softcapping", "final_logit_softcapping"),
        ("vocab_size", "vocab_size"),
        ("vocab_size_unpadded", "unpadded_vocab_size"),
        ("loop.start", "loop_layer_index_start"),
        ("loop.end", "loop_layer_index_end"),
        ("loop.count", "loop_num_passes"),
        ("loop.gate_rank", "loop_gate_rank"),
    ):
        _set(out, name, field(key))


def stack_messages(parts):
    """Inkling 2's cross pass queries, one tensor for every core layer, back in one `(2, 2 * layers, size)` tensor.

    llama.cpp keeps a layer's four as `[q, kv, kv, q]` of the two passes; Hugging Face keeps all the query ones first
    and all the key and value ones second.
    """
    import torch

    out = torch.empty(2, 2 * len(parts), parts[0].shape[-1], dtype=parts[0].dtype)
    for i, four in enumerate(parts):
        out[0, 2 * i], out[1, 2 * i], out[1, 2 * i + 1], out[0, 2 * i + 1] = four[0], four[1], four[2], four[3]
    return out


def _shared_size(value):
    """The one size every layer with experts uses, from a number or a per layer list that is nought elsewhere."""
    if not isinstance(value, list):
        return value
    sizes = {int(v) for v in value if v}
    if len(sizes) > 1:
        raise ValueError(
            "its layers have experts of different sizes, which the transformers model of this design can't hold, so it "
            "can't be opened here"
        )
    return sizes.pop() if sizes else None


def nemotron_h(out, field, tensors):
    """Each layer's kind from the header: a feed forward length marks a feed forward layer, a head count an attention
    one, and the rest are Mamba 2.
    """
    layers = _layers(out, field)
    forward = _listed(field("feed_forward_length"), layers, 0)[:layers]
    heads = _listed(field("attention.head_count_kv"), layers, 0)[:layers]
    wide = "moe" if field("expert_count") else "mlp"
    out["layers_block_type"] = [
        wide if f else "full_attention" if h else "linear_attention" for f, h in zip(forward, heads, strict=False)
    ]
    if any(forward):
        out["intermediate_size"] = int(max(forward))
    out.pop("num_key_value_heads", None)
    if any(heads):
        out["num_key_value_heads"] = int(max(heads))
    _set(out, "conv_kernel", field("ssm.conv_kernel"))
    _set(out, "ssm_state_size", field("ssm.state_size"))
    _set(out, "n_groups", field("ssm.group_count"))
    rank, inner = field("ssm.time_step_rank"), field("ssm.inner_size")
    if rank and inner:
        out["mamba_num_heads"] = int(rank)
        out["mamba_head_dim"] = int(inner) // int(rank)
    _set(out, "use_conv_bias", "blk.0.ssm_conv1d.bias" in tensors or None)
    _set(out, "layer_norm_epsilon", field("attention.layer_norm_rms_epsilon"))
    if field("expert_count"):
        _set(out, "n_routed_experts", field("expert_count"))
        _set(out, "num_experts_per_tok", _shared_size(field("expert_used_count")))
        _set(out, "moe_intermediate_size", _shared_size(field("expert_feed_forward_length")))
        _set(out, "moe_shared_expert_intermediate_size", field("expert_shared_feed_forward_length"))
        _set(out, "n_shared_experts", field("expert_shared_count"))
        _set(out, "norm_topk_prob", field("expert_weights_norm"))
        _set(out, "routed_scaling_factor", field("expert_weights_scale"))
        _set(out, "moe_latent_size", field("moe_latent_size"))


def glm5_next(out, field, _tensors):
    """A head count of nought marks a linear attention layer, and the first few feed forward blocks are dense."""
    layers = _layers(out, field)
    heads = _listed(field("attention.head_count_kv"), layers, 0)[:layers]
    out["layer_types"] = ["indexed_attention" if h else "linear_attention" for h in heads]
    out["num_key_value_heads"] = out.get("num_attention_heads")
    dense = field("leading_dense_block_count")
    if dense is not None:
        out["first_k_dense_replace"] = int(dense)
        out["mlp_layer_types"] = ["dense" if i < int(dense) else "sparse" for i in range(layers)]
    indexer = field("attention.indexer.types")
    if indexer is not None:
        out["indexer_types"] = ["full" if full else "shared" for full in indexer][:layers]
    for key, name in (
        ("expert_count", "n_routed_experts"),
        ("expert_used_count", "num_experts_per_tok"),
        ("expert_feed_forward_length", "moe_intermediate_size"),
        ("expert_shared_count", "n_shared_experts"),
        ("expert_weights_scale", "routed_scaling_factor"),
        ("expert_weights_norm", "norm_topk_prob"),
        ("kda.head_dim", "linear_head_dim"),
        ("attention.head_count", "linear_num_heads"),
        ("ssm.conv_kernel", "linear_conv_kernel_dim"),
        ("kda.gate_lower_bound", "linear_lower_bound"),
        ("attention.kv_lora_rank", "kv_lora_rank"),
        ("attention.q_lora_rank", "q_lora_rank"),
        ("rope.dimension_count", "qk_rope_head_dim"),
        ("attention.value_length_mla", "v_head_dim"),
        ("attention.indexer.head_count", "index_n_heads"),
        ("attention.indexer.key_length", "index_head_dim"),
        ("attention.indexer.top_k", "index_topk"),
        ("attention.indexer.kpool", "index_kpool"),
        ("attention.indexer.kpool_select_tail", "index_kpool_always_select_tail"),
        ("hyper_connection.count", "hc_mult"),
        ("hyper_connection.sinkhorn_iterations", "hc_sinkhorn_iters"),
        ("hyper_connection.epsilon", "hc_eps"),
    ):
        _set(out, name, field(key))
    width = field("attention.key_length_mla")
    if width is not None:
        out["qk_nope_head_dim"] = int(width) - int(field("rope.dimension_count") or 0)
    limit = field("swiglu_clamp_exp")
    if limit:
        out["swiglu_limit"] = float(_listed(limit, 1)[0])


def deepseek2(out, field, _tensors):
    """Multi head latent attention: llama.cpp records one key value head, so the model's own count is its head count."""
    layers = _layers(out, field)
    out["num_key_value_heads"] = out.get("num_attention_heads")
    dense = field("leading_dense_block_count")
    if dense is not None:
        out["first_k_dense_replace"] = min(int(dense), layers)
    out["q_lora_rank"] = field("attention.q_lora_rank")
    _set(out, "head_dim", field("rope.dimension_count"))
    out["n_group"] = int(field("expert_group_count") or 1)
    out["topk_group"] = int(field("expert_group_used_count") or 1)
    for key, name in (
        ("expert_count", "n_routed_experts"),
        ("expert_used_count", "num_experts_per_tok"),
        ("expert_feed_forward_length", "moe_intermediate_size"),
        ("expert_shared_count", "n_shared_experts"),
        ("expert_weights_scale", "routed_scaling_factor"),
        ("expert_weights_norm", "norm_topk_prob"),
        ("attention.kv_lora_rank", "kv_lora_rank"),
        ("rope.dimension_count", "qk_rope_head_dim"),
        ("attention.value_length_mla", "v_head_dim"),
    ):
        _set(out, name, field(key))
    width = field("attention.key_length_mla")
    if width is not None:
        out["qk_nope_head_dim"] = int(width) - int(field("rope.dimension_count") or 0)


def glm_dsa(out, field, tensors):
    """GLM 5: DeepSeek's latent attention, with an indexer that picks the positions each layer attends to."""
    deepseek2(out, field, tensors)
    for key, name in (
        ("attention.indexer.head_count", "index_n_heads"),
        ("attention.indexer.key_length", "index_head_dim"),
        ("attention.indexer.top_k", "index_topk"),
    ):
        _set(out, name, field(key))
    kinds = field("attention.indexer.types")
    if kinds is not None:
        out["indexer_types"] = ["full" if full else "shared" for full in kinds][: out["num_hidden_layers"]]


def _dense_blocks(tensors, layers):
    """Which feed forward blocks are dense, from the blocks that hold a plain down weight."""
    return ["dense" if f"blk.{i}.ffn_down.weight" in tensors else "sparse" for i in range(layers)]


def hy_v3(out, field, tensors):
    layers = _layers(out, field)
    out["mlp_layer_types"] = _dense_blocks(tensors, layers)
    _set(out, "num_experts", field("expert_count"))
    _set(out, "num_experts_per_tok", field("expert_used_count"))
    size = field("expert_feed_forward_length")
    _set(out, "moe_intermediate_size", size)
    shared = field("expert_shared_feed_forward_length")
    if size and shared:
        out["num_shared_experts"] = int(shared) // int(size)
    _set(out, "router_scaling_factor", field("expert_weights_scale"))


def minicpm5_moe(out, field, tensors):
    layers = _layers(out, field)
    out["mlp_layer_types"] = _dense_blocks(tensors, layers)
    _set(out, "n_group", field("expert_group_count"))
    _set(out, "topk_group", field("expert_group_used_count"))
    for key, name in (
        ("expert_count", "n_routed_experts"),
        ("expert_used_count", "num_experts_per_tok"),
        ("expert_feed_forward_length", "moe_intermediate_size"),
        ("expert_shared_count", "n_shared_experts"),
        ("expert_weights_scale", "routed_scaling_factor"),
        ("expert_weights_norm", "norm_topk_prob"),
    ):
        _set(out, name, field(key))


def interleave_gate(query, gate, config):
    """MiniCPM5's `q_gate_proj` keeps each head's query rows and then its gate rows; llama.cpp keeps them apart."""
    import torch

    heads = int(config.get_text_config().num_attention_heads)
    width = query.shape[1]
    return torch.cat([query.reshape(heads, -1, width), gate.reshape(heads, -1, width)], dim=1).reshape(-1, width)


def _state_space(out, field, tensors, names):
    """The Mamba 2 settings, under the names one design's config gives them."""
    for key, name in (("ssm.conv_kernel", "kernel"), ("ssm.state_size", "state"), ("ssm.group_count", "groups")):
        if name in names:
            _set(out, names[name], field(key))
    rank, inner = field("ssm.time_step_rank"), field("ssm.inner_size")
    if rank and inner:
        out[names["heads"]] = int(rank)
        out[names["head_dim"]] = int(inner) // int(rank)
    out[names["conv_bias"]] = "blk.0.ssm_conv1d.bias" in tensors


def falcon_h1(out, field, tensors):
    """llama.cpp multiplies every one of Falcon H1's scale factors into the weights, so the rebuilt model has none."""
    _layers(out, field)
    _state_space(out, field, tensors, {
        "kernel": "mamba_d_conv", "state": "mamba_d_state", "groups": "mamba_n_groups", "heads": "mamba_n_heads",
        "head_dim": "mamba_d_head", "conv_bias": "mamba_conv_bias",
    })
    _set(out, "mamba_d_ssm", field("ssm.inner_size"))
    out["mamba_rms_norm"] = "blk.0.ssm_norm.weight" in tensors
    out["mamba_norm_before_gate"] = False
    for name in ("attention_in", "attention_out", "ssm_in", "ssm_out", "key", "lm_head", "embedding"):
        out[f"{name}_multiplier"] = 1.0
    out["mlp_multipliers"] = [1.0, 1.0]
    out["ssm_multipliers"] = [1.0] * 5


def mamba2(out, field, tensors):
    _layers(out, field)
    out.pop("num_attention_heads", None)
    out.pop("num_key_value_heads", None)
    _state_space(out, field, tensors, {
        "kernel": "conv_kernel", "state": "state_size", "groups": "n_groups", "heads": "num_heads",
        "head_dim": "head_dim", "conv_bias": "use_conv_bias",
    })
    inner = field("ssm.inner_size")
    if inner and out.get("hidden_size"):
        out["expand"] = int(inner) // int(out["hidden_size"])
    _set(out, "layer_norm_epsilon", field("attention.layer_norm_rms_epsilon"))


def granitehybrid(out, field, tensors):
    """A head count marks an attention layer and every other one is Mamba 2; both kinds have a feed forward block."""
    layers = _layers(out, field)
    heads = _listed(field("attention.head_count_kv"), layers, 0)[:layers]
    out["layer_types"] = ["attention" if h else "mamba" for h in heads]
    out.pop("num_key_value_heads", None)
    if any(heads):
        out["num_key_value_heads"] = int(max(heads))
    _state_space(out, field, tensors, {
        "kernel": "mamba_d_conv", "state": "mamba_d_state", "groups": "mamba_n_groups", "heads": "mamba_n_heads",
        "head_dim": "mamba_d_head", "conv_bias": "mamba_conv_bias",
    })
    inner = field("ssm.inner_size")
    if inner and out.get("hidden_size"):
        out["mamba_expand"] = int(inner) // int(out["hidden_size"])
    out["num_local_experts"] = int(field("expert_count") or 0)
    _set(out, "shared_intermediate_size", field("expert_shared_feed_forward_length"))
    out["position_embedding_type"] = "rope" if field("rope.scaling.finetuned") else None


_V4_KINDS = {0: "sliding_attention", 4: "compressed_sparse_attention", 128: "heavily_compressed_attention"}


def deepseek4(out, field, tensors):
    """Each layer's attention kind from its compression ratio, and the two rotary settings llama.cpp keeps apart."""
    ratios = [int(r) for r in field("attention.compress_ratios") or []]
    unknown = sorted(set(ratios) - set(_V4_KINDS) - {2})
    if unknown:
        raise ValueError(f"it records the compression ratios {unknown}, which this design doesn't have")
    layers = int(field("block_count") or 0)
    out["layer_types"] = [_V4_KINDS[r] for r in ratios[:layers]]
    out["compress_rates"] = {_V4_KINDS[r]: r for r in sorted(set(ratios)) if r}
    hashed = int(field("hash_layer_count") or 0)
    out["mlp_layer_types"] = ["hash_moe" if i < hashed else "moe" for i in range(layers)]
    width, turned = field("attention.key_length"), field("rope.dimension_count")
    part = {"partial_rotary_factor": int(turned) / int(width)} if width and turned else {}
    main = {"rope_type": "default", "rope_theta": float(field("rope.freq_base") or 10_000.0), **part}
    theta = float(field("attention.compress_rope_freq_base") or 160_000.0)
    packed = {"rope_type": "default", "rope_theta": theta, **part}
    if field("rope.scaling.type") == "yarn":
        packed.update(rope_type="yarn", factor=float(field("rope.scaling.factor")))
        for key, name in (
            ("rope.scaling.original_context_length", "original_max_position_embeddings"),
            ("rope.scaling.yarn_beta_fast", "beta_fast"),
            ("rope.scaling.yarn_beta_slow", "beta_slow"),
        ):
            _set(packed, name, field(key))
    out["rope_parameters"] = {"main": main, "compress": packed}
    out.update(part)
    for key, name in (
        ("expert_count", "n_routed_experts"),
        ("expert_used_count", "num_experts_per_tok"),
        ("expert_feed_forward_length", "moe_intermediate_size"),
        ("expert_shared_count", "n_shared_experts"),
        ("expert_weights_scale", "routed_scaling_factor"),
        ("expert_weights_norm", "norm_topk_prob"),
        ("attention.q_lora_rank", "q_lora_rank"),
        ("attention.output_lora_rank", "o_lora_rank"),
        ("attention.output_group_count", "o_groups"),
        ("attention.sliding_window", "sliding_window"),
        ("attention.indexer.head_count", "index_n_heads"),
        ("attention.indexer.key_length", "index_head_dim"),
        ("attention.indexer.top_k", "index_topk"),
        ("hyper_connection.count", "hc_mult"),
        ("hyper_connection.sinkhorn_iterations", "hc_sinkhorn_iters"),
        ("hyper_connection.epsilon", "hc_eps"),
    ):
        _set(out, name, field(key))
    limit = field("swiglu_clamp_exp")
    if limit:
        out["swiglu_limit"] = float(_listed(limit, 1)[0])


def ergo(out, field, _tensors):
    layers = int(field("block_count") or 0)
    dense = int(field("leading_dense_block_count") or 0)
    out["num_dense_blocks"] = dense
    out["mlp_layer_types"] = ["dense" if i < dense else "sparse" for i in range(layers)]
    for key, name in (
        ("feed_forward_length", "first_dense_intermediate_size"),
        ("expert_count", "num_experts"),
        ("expert_used_count", "num_experts_per_tok"),
        ("expert_feed_forward_length", "moe_intermediate_size"),
        ("expert_shared_feed_forward_length", "shared_intermediate_size"),
        ("expert_weights_scale", "moe_routed_scaling_factor"),
        ("attention.sliding_window", "sliding_window"),
        ("attention.global_period", "global_attention_every_n_layers"),
    ):
        _set(out, name, field(key))
    out.pop("intermediate_size", None)


def split_residual_gate(norm, merged):
    """Ergo's post norm weight and residual gate, from what llama.cpp makes of them.

    llama.cpp writes `norm * s` and `sqrt(1 - s^2)`, where `s` is the sigmoid of the gate's weight.
    """
    import torch

    if not bool(((merged > 0) & (merged < 1)).all()):
        raise ValueError("a residual scale outside nought to one can't have come from a residual gate")
    branch = torch.sqrt(1.0 - merged.double() ** 2)
    return (norm.double() / branch).float(), torch.logit(branch).float()


def hy_v4(out, field, tensors):
    """Hunyuan 4: DeepSeek's latent attention with an indexer, gated output, a sink and hyper connections."""
    deepseek2(out, field, tensors)
    layers = out["num_hidden_layers"]
    out["mlp_layer_types"] = _dense_blocks(tensors, layers)
    for key, name in (
        ("attention.indexer.head_count", "index_n_heads"),
        ("attention.indexer.key_length", "index_head_dim"),
        ("attention.indexer.top_k", "index_topk"),
        ("hyper_connection.count", "hc_mult"),
        ("hyper_connection.epsilon", "hc_eps"),
        ("hyper_connection.magnitude", "hc_magnitude"),
    ):
        _set(out, name, field(key))
    kinds = field("attention.indexer.types")
    if kinds is not None:
        out["indexer_types"] = ["full" if full else "shared" for full in kinds][:layers]
    limit = field("swiglu_clamp_exp")
    if limit:
        out["swiglu_limit"] = float(_listed(limit, 1)[0])


def merge_mla_b(keys, values):
    """`kv_b_proj` from the key and value parts llama.cpp keeps head by head, the key part transposed."""
    import torch

    return torch.cat([keys.transpose(1, 2), values], dim=1).reshape(-1, values.shape[2])
