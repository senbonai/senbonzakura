# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The designs whose tensors llama.cpp merges, splits or reorders: a tiny model, turned into a GGUF by llama.cpp's own
`modify_tensors`, unpacked, and compared with the model it came from.

Unlike `test_gguf_designs.py`, nothing here restates the converter: the vendored converter class of each design makes
the tensors, so a recipe that doesn't undo exactly what it does fails on the numbers. Only the header settings are
written here, under the names real files of each design carry.
"""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import re
import tempfile

import numpy as np
import pytest
import torch
import transformers
from safetensors.torch import load_file
from test_gguf_designs import _llama_cpp_converter, _on_disk, _tiny_model

from senbonzakura import gguf_import as G
from senbonzakura import gguf_recipes, llamagguf

llamagguf.activate()
import gguf  # noqa: E402
from gguf import LlamaFileType  # noqa: E402

IDS = torch.tensor([[1, 5, 9, 13, 2, 40, 7, 21, 3, 8]])

TEXT = dict(
    vocab_size=64,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=8,
    max_position_embeddings=128,
    pad_token_id=0,
    bos_token_id=1,
    eos_token_id=2,
    tie_word_embeddings=False,
)

GATED = dict(
    linear_conv_kernel_dim=4,
    linear_key_head_dim=8,
    linear_value_head_dim=8,
    linear_num_key_heads=2,
    linear_num_value_heads=4,
    layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
)

MOE = dict(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=16, shared_expert_intermediate_size=24)

ROPE = {
    "rope_type": "default",
    "rope_theta": 500000.0,
    "partial_rotary_factor": 0.5,
    "mrope_section": [2, 1, 1],
    "mrope_interleaved": True,
}

VISION = dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=32)


def _qwen35(cls, **kw):
    return lambda: cls(**{**TEXT, **GATED, "rope_parameters": dict(ROPE), **kw})


def _vl(cls, **text):
    rope = {"rope_type": "default", "rope_theta": 500000.0, "mrope_section": [2, 1, 1]}
    if cls is not transformers.Qwen2_5_VLConfig:
        rope["mrope_interleaved"] = True
    return lambda: cls(
        text_config={**TEXT, "rope_parameters": rope, **text},
        vision_config=dict(VISION),
        tie_word_embeddings=False,
    )


def _lfm2moe():
    return transformers.Lfm2MoeConfig(
        **{k: v for k, v in TEXT.items() if k not in ("head_dim", "tie_word_embeddings")},
        layer_types=["conv", "full_attention", "conv", "full_attention"],
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        num_dense_layers=2,
        conv_L_cache=3,
    )


def _lfm3():
    return transformers.Lfm3Config(
        **{**TEXT, "tie_word_embeddings": True},
        layer_types=["conv", "full_attention", "sliding_attention", "full_attention"],
        sliding_window=16,
        conv_L_cache=3,
    )


def _qwen4():
    return transformers.Qwen4ExpTextConfig(
        **{**TEXT, **GATED, **MOE, "rope_parameters": dict(ROPE)},
        hc_count=2,
        hc_lowrank=8,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=8,
        indexer_budget=16,
        indexer_compress_ratio=4,
        ple_layer_ids=[2],
        ple_embed_dim=32,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=11,
        make_ngram_vocab_size_divisible_by=128,
        split_ngram_parts=1,
    )


def _gemma4(**kw):
    return lambda: transformers.Gemma4TextConfig(
        **{k: v for k, v in TEXT.items() if k != "tie_word_embeddings"},
        global_head_dim=16,
        sliding_window=16,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        final_logit_softcapping=30.0,
        **{"num_kv_shared_layers": 2, "hidden_size_per_layer_input": 8, "vocab_size_per_layer_input": 64, **kw},
    )


def _inkling2():
    return transformers.Inkling2LoopTextConfig(
        **{**TEXT, "num_hidden_layers": 6},
        unpadded_vocab_size=60,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=8,
        sliding_window_size=16,
        d_rel=4,
        rel_extent=16,
        log_scaling_n_floor=16,
        moe_intermediate_size=32,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_layers_per_attn_res_block=2,
        loop_layer_index_start=2,
        loop_layer_index_end=4,
        loop_num_passes=2,
        loop_gate_rank=4,
    )


def _nemotron_h(moe=False):
    experts = dict(
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=24,
        moe_shared_expert_intermediate_size=40,
        n_shared_experts=1,
    )
    feed = "moe" if moe else "mlp"
    return lambda: transformers.NemotronHConfig(
        **{k: v for k, v in TEXT.items() if k != "head_dim"},
        head_dim=8,
        layers_block_type=["mamba", feed, "attention", feed],
        ssm_state_size=16,
        mamba_num_heads=8,
        mamba_head_dim=8,
        n_groups=2,
        conv_kernel=4,
        **(experts if moe else {}),
    )


def _text(config):
    return config.get_text_config()


# --------------------------------------------------------------------------- the header, per design


def _head(w, t):
    w.add_block_count(t.num_hidden_layers)
    w.add_context_length(getattr(t, "max_position_embeddings", 1024))
    w.add_embedding_length(t.hidden_size)
    if t.model_type not in ("inkling2_loop_text", "mamba2"):  # per layer in its own header, or none at all
        w.add_head_count(t.num_attention_heads)
    w.add_pad_token_id(0)
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_file_type(LlamaFileType.ALL_F32)


def _rms(w, t):
    w.add_layer_norm_rms_eps(getattr(t, "rms_norm_eps", None) or t.norm_eps)


def _rope(w, t):
    params = t.rope_parameters
    head = t.head_dim
    w.add_rope_freq_base(float(params["rope_theta"]))
    w.add_key_length(head)
    w.add_value_length(head)
    w.add_head_count_kv(t.num_key_value_heads)
    if "mrope_section" in params:
        w.add_rope_dimension_sections([*params["mrope_section"], 0])


def _gated(w, t):
    _rope(w, t)
    _rms(w, t)
    w.add_rope_dimension_count(int(t.head_dim * t.rope_parameters["partial_rotary_factor"]))
    w.add_ssm_conv_kernel(t.linear_conv_kernel_dim)
    w.add_ssm_state_size(t.linear_key_head_dim)
    w.add_ssm_group_count(t.linear_num_key_heads)
    w.add_ssm_time_step_rank(t.linear_num_value_heads)
    w.add_ssm_inner_size(t.linear_value_head_dim * t.linear_num_value_heads)
    w.add_recurrent_layers([kind == "linear_attention" for kind in t.layer_types])


def _moe(w, t):
    w.add_expert_count(t.num_experts)
    w.add_expert_used_count(t.num_experts_per_tok)
    w.add_expert_feed_forward_length(t.moe_intermediate_size)


def _meta_qwen35(w, t):
    _gated(w, t)
    w.add_feed_forward_length(t.intermediate_size)


def _meta_qwen35moe(w, t):
    _gated(w, t)
    _moe(w, t)
    w.add_expert_shared_feed_forward_length(t.shared_expert_intermediate_size)


def _meta_qwen4(w, t):
    _meta_qwen35moe(w, t)
    w.add_hyper_connection_count(t.hc_count)
    w.add_hyper_connection_low_rank(t.hc_lowrank)
    w.add_indexer_head_count(t.indexer_n_heads)
    w.add_indexer_key_length(t.indexer_head_dim)
    w.add_indexer_top_k(t.indexer_budget)
    w.add_attention_compress_ratios(
        [0 if kind == "linear_attention" else t.indexer_compress_ratio for kind in t.layer_types]
    )
    w.add_ple_layers([i - 1 for i in t.ple_layer_ids])
    w.add_ple_ngram_size(t.ngram_size)
    w.add_ple_heads_per_ngram(t.heads_per_ngram)
    w.add_ple_conv_kernel(t.ple_conv_kernel_size)
    w.add_ple_eos_token_id(t.eos_token_id)
    heads = (t.ngram_size - 1) * t.heads_per_ngram
    w.add_embedding_length_per_layer_input(t.ple_embed_dim // heads)


def _meta_vl(w, t):
    _rope(w, t)
    _rms(w, t)
    w.add_feed_forward_length(t.intermediate_size)


def _meta_vlmoe(w, t):
    _rope(w, t)
    _rms(w, t)
    _moe(w, t)


def _meta_lfm2moe(w, t):
    w.add_head_count_kv([t.num_key_value_heads if k != "conv" else 0 for k in t.layer_types])
    w.add_rope_freq_base(float(t.rope_parameters["rope_theta"]))
    _rms(w, t)
    w.add_feed_forward_length(t.intermediate_size)
    _moe(w, t)
    w.add_leading_dense_block_count(t.num_dense_layers)
    w.add_shortconv_l_cache(t.conv_L_cache)


def _meta_lfm3(w, t):
    w.add_head_count_kv([t.num_key_value_heads if k != "conv" else 0 for k in t.layer_types])
    w.add_rope_freq_base(float(t.rope_parameters["full_attention"]["rope_theta"]))
    w.add_rope_freq_base_swa(float(t.rope_parameters["sliding_attention"]["rope_theta"]))
    w.add_key_length(t.head_dim)
    w.add_value_length(t.head_dim)
    w.add_rope_dimension_count(t.head_dim)
    _rms(w, t)
    w.add_feed_forward_length(t.intermediate_size)
    w.add_sliding_window(t.sliding_window)
    w.add_sliding_window_pattern([k == "sliding_attention" for k in t.layer_types])
    w.add_shortconv_l_cache(t.conv_L_cache)


def _meta_gemma4(w, t):
    w.add_layer_norm_rms_eps(t.rms_norm_eps)
    w.add_feed_forward_length(t.intermediate_size)
    wide, narrow = 16, TEXT["head_dim"]
    w.add_key_length(wide)
    w.add_value_length(wide)
    w.add_key_length_swa(narrow)
    w.add_value_length_swa(narrow)
    windowed = [k == "sliding_attention" for k in t.layer_types]
    w.add_head_count_kv([t.num_key_value_heads] * len(windowed))
    w.add_sliding_window(t.sliding_window)
    w.add_sliding_window_pattern(windowed)
    w.add_shared_kv_layers(t.num_kv_shared_layers)
    w.add_embedding_length_per_layer_input(t.hidden_size_per_layer_input)
    w.add_final_logit_softcapping(t.final_logit_softcapping)
    w.add_rope_freq_base(float(t.rope_parameters["full_attention"]["rope_theta"]))
    w.add_rope_freq_base_swa(float(t.rope_parameters["sliding_attention"]["rope_theta"]))
    w.add_rope_dimension_count(wide)
    w.add_rope_dimension_count_swa(narrow)
    if t.enable_moe_block:
        w.add_expert_count(t.num_experts)
        w.add_expert_used_count(t.top_k_experts)
        w.add_expert_feed_forward_length(t.moe_intermediate_size)


def _meta_inkling2(w, t):
    windowed = [k == "hybrid_sliding" for k in t.layer_types]
    w.add_head_count([t.swa_num_attention_heads if s else t.num_attention_heads for s in windowed])
    w.add_head_count_kv([t.swa_num_key_value_heads if s else t.num_key_value_heads for s in windowed])
    w.add_layer_norm_rms_eps(t.rms_norm_eps)
    w.add_feed_forward_length(t.moe_intermediate_size)
    w.add_key_length(t.head_dim)
    w.add_value_length(t.head_dim)
    w.add_key_length_swa(t.swa_head_dim)
    w.add_value_length_swa(t.swa_head_dim)
    w.add_expert_count(t.n_routed_experts)
    w.add_expert_used_count(t.num_experts_per_tok)
    w.add_vocab_size(t.vocab_size)
    w.add_vocab_size_unpadded(t.unpadded_vocab_size)
    w.add_expert_feed_forward_length(t.moe_intermediate_size)
    w.add_sliding_window(t.sliding_window_size)
    w.add_sliding_window_pattern(windowed)
    w.add_shortconv_l_cache(t.conv_kernel_size)
    w.add_expert_weights_scale(t.route_scale)
    w.add_activation_situ_beta(t.mlp_gate_softcap)
    w.add_activation_situ_linear_beta(t.mlp_up_softcap)
    w.add_attn_res_block_size(t.n_layers_per_attn_res_block)
    w.add_final_logit_softcapping(t.final_logit_softcapping)
    w.add_relative_length(t.d_rel)
    w.add_relative_extent(t.rel_extent)
    w.add_qk_clip(t.qk_l2_clip_threshold)
    w.add_relative_clip(t.rel_l2_clip_threshold)
    w.add_log_scale_floor(t.log_scaling_n_floor)
    w.add_log_scale_alpha(t.log_scaling_alpha)
    w.add_loop_start(t.loop_layer_index_start)
    w.add_loop_end(t.loop_layer_index_end)
    w.add_loop_count(t.loop_num_passes)
    w.add_loop_gate_rank(t.loop_gate_rank)


def _meta_nemotron_h(w, t):
    kinds = t.layers_block_type
    feed = t.moe_intermediate_size if "moe" in kinds else t.intermediate_size
    w.add_feed_forward_length([feed if k in ("mlp", "moe") else 0 for k in kinds])
    w.add_head_count_kv([t.num_key_value_heads if k == "full_attention" else 0 for k in kinds])
    w.add_layer_norm_rms_eps(t.layer_norm_epsilon)
    w.add_key_length(t.head_dim)
    w.add_value_length(t.head_dim)
    w.add_rope_freq_base(10_000.0)
    w.add_rope_dimension_count(t.head_dim)
    w.add_ssm_conv_kernel(t.conv_kernel)
    w.add_ssm_state_size(t.ssm_state_size)
    w.add_ssm_group_count(t.n_groups)
    w.add_ssm_time_step_rank(t.mamba_num_heads)
    w.add_ssm_inner_size(t.mamba_num_heads * t.mamba_head_dim)
    if "moe" in kinds:
        w.add_expert_count(t.n_routed_experts)
        w.add_expert_used_count(t.num_experts_per_tok)
        w.add_expert_feed_forward_length(t.moe_intermediate_size)
        w.add_expert_shared_feed_forward_length(t.moe_shared_expert_intermediate_size)
        w.add_expert_shared_count(t.n_shared_experts)
        w.add_expert_weights_norm(t.norm_topk_prob)
        w.add_expert_weights_scale(t.routed_scaling_factor)


def _glm5_next():
    text = dict(
        {k: v for k, v in TEXT.items() if k != "tie_word_embeddings"},
        num_key_value_heads=4,
        intermediate_size=48,
        moe_intermediate_size=24,
        n_routed_experts=4,
        num_experts_per_tok=2,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "indexed_attention"],
        mlp_layer_types=["dense", "sparse", "sparse", "sparse"],
        indexer_types=["full"] * 4,
        kv_lora_rank=12,
        q_lora_rank=20,
        qk_nope_head_dim=8,
        v_head_dim=6,
        qk_rope_head_dim=0,
        linear_attn_config={"num_heads": 4, "head_dim": 10, "short_conv_kernel_size": 3, "gate_lower_bound": -5.0},
        hc_mult=2,
        index_head_dim=8,
        index_n_heads=2,
        index_topk=16,
        index_kpool=2,
    )
    vision = dict(VISION, num_heads=2, projection_intermediate_size=32)
    return transformers.Glm5NextConfig(text_config=text, vision_config=vision)


def _meta_glm5_next(w, t):
    w.add_head_count_kv([0 if kind == "linear_attention" else 1 for kind in t.layer_types])
    w.add_layer_norm_rms_eps(t.rms_norm_eps)
    w.add_feed_forward_length(t.intermediate_size)
    w.add_ssm_conv_kernel(t.linear_conv_kernel_dim)
    w.add_kda_head_dim(t.linear_head_dim)
    w.add_kda_gate_lower_bound(t.linear_lower_bound)
    w.add_q_lora_rank(t.q_lora_rank)
    w.add_kv_lora_rank(t.kv_lora_rank)
    w.add_rope_dimension_count(t.qk_rope_head_dim)
    w.add_key_length(t.kv_lora_rank)
    w.add_value_length(t.kv_lora_rank)
    w.add_key_length_mla(t.qk_nope_head_dim)
    w.add_value_length_mla(t.v_head_dim)
    w.add_indexer_head_count(t.index_n_heads)
    w.add_indexer_key_length(t.index_head_dim)
    w.add_indexer_top_k(t.index_topk)
    w.add_indexer_kpool(t.index_kpool)
    w.add_indexer_kpool_select_tail(t.index_kpool_always_select_tail)
    w.add_indexer_types([kind == "full" for kind in t.indexer_types])
    w.add_hyper_connection_count(t.hc_mult)
    w.add_hyper_connection_sinkhorn_iterations(t.hc_sinkhorn_iters)
    w.add_hyper_connection_epsilon(t.hc_eps)
    w.add_leading_dense_block_count(t.mlp_layer_types.count("dense"))
    w.add_expert_count(t.n_routed_experts)
    w.add_expert_used_count(t.num_experts_per_tok)
    w.add_expert_feed_forward_length(t.moe_intermediate_size)
    w.add_expert_shared_count(t.n_shared_experts)
    w.add_expert_weights_scale(t.routed_scaling_factor)
    w.add_expert_weights_norm(t.norm_topk_prob)
    w.add_swiglu_clamp_exp([t.swiglu_limit] * len(t.layer_types))


def _mla(cls):
    return lambda: cls(
        **{k: v for k, v in TEXT.items() if k not in ("num_key_value_heads", "head_dim", "intermediate_size")},
        num_key_value_heads=4,
        intermediate_size=48,
        moe_intermediate_size=24,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_shared_experts=1,
        first_k_dense_replace=1,
        kv_lora_rank=12,
        q_lora_rank=20,
        qk_nope_head_dim=8,
        qk_rope_head_dim=4,
        v_head_dim=6,
        n_group=1,
        topk_group=1,
    )


def _meta_mla(w, t):
    w.add_head_count_kv(1)
    w.add_layer_norm_rms_eps(t.rms_norm_eps)
    w.add_feed_forward_length(t.intermediate_size)
    w.add_rope_freq_base(float(t.rope_parameters["rope_theta"]))
    w.add_leading_dense_block_count(t.first_k_dense_replace)
    w.add_q_lora_rank(t.q_lora_rank)
    w.add_kv_lora_rank(t.kv_lora_rank)
    w.add_key_length(t.kv_lora_rank + t.qk_rope_head_dim)
    w.add_value_length(t.kv_lora_rank)
    w.add_key_length_mla(t.qk_nope_head_dim + t.qk_rope_head_dim)
    w.add_value_length_mla(t.v_head_dim)
    w.add_rope_dimension_count(t.qk_rope_head_dim)
    w.add_expert_count(t.n_routed_experts)
    w.add_expert_used_count(t.num_experts_per_tok)
    w.add_expert_feed_forward_length(t.moe_intermediate_size)
    w.add_expert_shared_count(t.n_shared_experts)
    w.add_expert_weights_scale(t.routed_scaling_factor)
    w.add_expert_weights_norm(t.norm_topk_prob)


def _glm_dsa():
    base = _mla(transformers.GlmMoeDsaConfig)()
    return transformers.GlmMoeDsaConfig(**{**base.to_dict(), "index_head_dim": 8, "index_n_heads": 2, "index_topk": 16})


def _meta_glm_dsa(w, t):
    _meta_mla(w, t)
    w.add_indexer_head_count(t.index_n_heads)
    w.add_indexer_key_length(t.index_head_dim)
    w.add_indexer_top_k(t.index_topk)


def _hy_v3():
    return transformers.HYV3Config(
        **{k: v for k, v in TEXT.items() if k != "intermediate_size"},
        intermediate_size=48,
        moe_intermediate_size=24,
        num_experts=4,
        num_experts_per_tok=2,
        num_shared_experts=1,
    )


def _meta_hy_v3(w, t):
    _rms(w, t)
    w.add_head_count_kv(t.num_key_value_heads)
    w.add_feed_forward_length(t.intermediate_size)
    w.add_rope_freq_base(float(t.rope_parameters["rope_theta"]))
    w.add_key_length(t.head_dim)
    w.add_value_length(t.head_dim)
    w.add_expert_count(t.num_experts)
    w.add_expert_used_count(t.num_experts_per_tok)
    w.add_expert_feed_forward_length(t.moe_intermediate_size)
    w.add_expert_shared_feed_forward_length(t.moe_intermediate_size * t.num_shared_experts)
    w.add_expert_weights_scale(t.router_scaling_factor)


def _minicpm5_moe():
    return transformers.MiniCPM5MoeConfig(
        **{k: v for k, v in TEXT.items() if k != "intermediate_size"},
        intermediate_size=48,
        moe_intermediate_size=24,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_shared_experts=1,
    )


def _meta_minicpm5_moe(w, t):
    _rms(w, t)
    w.add_head_count_kv(t.num_key_value_heads)
    w.add_feed_forward_length(t.intermediate_size)
    w.add_rope_freq_base(float(t.rope_parameters["rope_theta"]))
    w.add_key_length(t.head_dim)
    w.add_value_length(t.head_dim)
    w.add_rope_dimension_count(t.head_dim)
    w.add_expert_count(t.n_routed_experts)
    w.add_expert_used_count(t.num_experts_per_tok)
    w.add_expert_feed_forward_length(t.moe_intermediate_size)
    w.add_expert_shared_count(t.n_shared_experts)
    w.add_expert_weights_scale(t.routed_scaling_factor)
    w.add_expert_weights_norm(t.norm_topk_prob)


def _falcon_h1():
    return transformers.FalconH1Config(
        **{**TEXT, "intermediate_size": 48},
        mamba_d_ssm=64,
        mamba_n_heads=4,
        mamba_d_head=16,
        mamba_d_state=8,
        mamba_rms_norm=True,
        mamba_norm_before_gate=False,
        attention_in_multiplier=1.5,
        attention_out_multiplier=0.5,
        ssm_in_multiplier=0.75,
        ssm_out_multiplier=1.25,
        key_multiplier=0.25,
        lm_head_multiplier=0.125,
        embedding_multiplier=3.0,
        mlp_multipliers=[0.5, 2.0],
        ssm_multipliers=[1.0, 0.5, 0.25, 2.0, 1.5],
    )


def _meta_falcon_h1(w, t):
    _rms(w, t)
    w.add_head_count_kv(t.num_key_value_heads)
    w.add_feed_forward_length(t.intermediate_size)
    w.add_rope_freq_base(float(t.rope_parameters["rope_theta"]))
    w.add_key_length(t.head_dim)
    w.add_value_length(t.head_dim)
    _meta_state(w, t.mamba_d_conv, t.mamba_d_state, t.mamba_n_groups, t.mamba_n_heads, t.mamba_d_ssm)


def _meta_state(w, kernel, state, groups, heads, inner):
    w.add_ssm_conv_kernel(kernel)
    w.add_ssm_state_size(state)
    w.add_ssm_group_count(groups)
    w.add_ssm_time_step_rank(heads)
    w.add_ssm_inner_size(inner)


def _mamba2():
    return transformers.Mamba2Config(
        vocab_size=64, hidden_size=32, num_hidden_layers=4, num_heads=4, head_dim=16, expand=2, state_size=8,
        n_groups=1,
        pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )


def _meta_mamba2(w, t):
    w.add_layer_norm_rms_eps(t.layer_norm_epsilon)
    w.add_feed_forward_length(0)
    _meta_state(w, t.conv_kernel, t.state_size, t.n_groups, t.num_heads, t.expand * t.hidden_size)


def _granitehybrid():
    return transformers.GraniteMoeHybridConfig(
        **{**TEXT, "intermediate_size": 24},
        mamba_n_heads=4,
        mamba_d_head=16,
        mamba_d_state=8,
        num_local_experts=4,
        num_experts_per_tok=2,
        shared_intermediate_size=40,
        layer_types=["mamba", "attention", "mamba", "attention"],
        attention_multiplier=0.25,
        embedding_multiplier=3.0,
        residual_multiplier=0.5,
        logits_scaling=2.0,
    )


def _meta_granitehybrid(w, t):
    _rms(w, t)
    w.add_head_count_kv([t.num_key_value_heads if k == "full_attention" else 0 for k in t.layer_types])
    w.add_feed_forward_length(t.intermediate_size)
    w.add_rope_freq_base(float(t.rope_parameters["rope_theta"]) if t.rope_parameters else 10_000.0)
    w.add_expert_count(t.num_local_experts)
    w.add_expert_used_count(t.num_experts_per_tok)
    w.add_expert_shared_feed_forward_length(t.shared_intermediate_size)
    w.add_attention_scale(t.attention_multiplier)
    w.add_embedding_scale(t.embedding_multiplier)
    w.add_residual_scale(t.residual_multiplier)
    w.add_logit_scale(t.logits_scaling)
    w.add_rope_scaling_finetuned(t.position_embedding_type == "rope")
    _meta_state(w, t.mamba_d_conv, t.mamba_d_state, t.mamba_n_groups, t.mamba_n_heads, t.mamba_n_heads * t.mamba_d_head)


@dataclasses.dataclass
class Case:
    arch: str
    converter: str
    config: object
    meta: object
    loader: object = transformers.AutoModelForCausalLM
    scales_folded: bool = False  # llama.cpp multiplies scale factors into the weights, so only the output matches


CASES = {
    "qwen35": Case("qwen35", "Qwen3_5ForCausalLM", _qwen35(transformers.Qwen3_5TextConfig), _meta_qwen35),
    "qwen35moe": Case(
        "qwen35moe", "Qwen3_5MoeForCausalLM", _qwen35(transformers.Qwen3_5MoeTextConfig, **MOE), _meta_qwen35moe
    ),
    "qwen3next": Case(
        "qwen3next",
        "Qwen3NextForCausalLM",
        lambda: transformers.Qwen3NextConfig(
            **{**TEXT, **GATED, **MOE, "rope_parameters": {k: v for k, v in ROPE.items() if not k.startswith("mrope")}}
        ),
        _meta_qwen35moe,
    ),
    "qwen4exp": Case("qwen4exp", "Qwen4ExpForCausalLM", _qwen4, _meta_qwen4),
    "qwen3vl": Case(
        "qwen3vl",
        "Qwen3VLForConditionalGeneration",
        _vl(transformers.Qwen3VLConfig),
        _meta_vl,
        transformers.AutoModelForImageTextToText,
    ),
    "qwen3vlmoe": Case(
        "qwen3vlmoe",
        "Qwen3VLMoeForConditionalGeneration",
        _vl(transformers.Qwen3VLMoeConfig, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=24),
        _meta_vlmoe,
        transformers.AutoModelForImageTextToText,
    ),
    "qwen2vl": Case(
        "qwen2vl",
        "Qwen2_5_VLForConditionalGeneration",
        _vl(transformers.Qwen2_5_VLConfig),
        _meta_vl,
        transformers.AutoModelForImageTextToText,
    ),
    "lfm2moe": Case("lfm2moe", "Lfm2MoeForCausalLM", _lfm2moe, _meta_lfm2moe),
    "lfm3": Case("lfm3", "Lfm3ForCausalLM", _lfm3, _meta_lfm3),
    "gemma4": Case("gemma4", "Gemma4ForCausalLM", _gemma4(), _meta_gemma4),
    "inkling2_loop": Case("inkling2_loop", "Inkling2LoopForCausalLM", _inkling2, _meta_inkling2),
    "nemotron_h": Case("nemotron_h", "NemotronHForCausalLM", _nemotron_h(), _meta_nemotron_h),
    "nemotron_h_moe": Case("nemotron_h_moe", "NemotronHForCausalLM", _nemotron_h(moe=True), _meta_nemotron_h),
    "gemma4-moe": Case(
        "gemma4",
        "Gemma4ForCausalLM",
        _gemma4(enable_moe_block=True, num_experts=4, top_k_experts=2, moe_intermediate_size=24),
        _meta_gemma4,
    ),
    "glm5-next": Case(
        "glm5-next",
        "Glm5NextForConditionalGeneration",
        _glm5_next,
        _meta_glm5_next,
        transformers.AutoModelForImageTextToText,
    ),
    "deepseek-v3": Case("deepseek2", "DeepseekV3ForCausalLM", _mla(transformers.DeepseekV3Config), _meta_mla),
    "deepseek-v2": Case("deepseek2", "DeepseekV2ForCausalLM", _mla(transformers.DeepseekV2Config), _meta_mla),
    "glm4-moe-lite": Case("deepseek2", "Glm4MoeLiteForCausalLM", _mla(transformers.Glm4MoeLiteConfig), _meta_mla),
    "glm-dsa": Case("glm-dsa", "GlmMoeDsaForCausalLM", _glm_dsa, _meta_glm_dsa),
    "hy_v3": Case("hy_v3", "HYV3ForCausalLM", _hy_v3, _meta_hy_v3),
    "minicpm5_moe": Case("minicpm5_moe", "MiniCPM5MoeForCausalLM", _minicpm5_moe, _meta_minicpm5_moe),
    "falcon-h1": Case("falcon-h1", "FalconH1ForCausalLM", _falcon_h1, _meta_falcon_h1, scales_folded=True),
    "mamba2": Case("mamba2", "Mamba2ForCausalLM", _mamba2, _meta_mamba2),
    "granitehybrid": Case("granitehybrid", "GraniteMoeHybridForCausalLM", _granitehybrid, _meta_granitehybrid),
    "gemma4-keys-as-values": Case(
        "gemma4",
        "Gemma4ForCausalLM",
        _gemma4(attention_k_eq_v=True, num_kv_shared_layers=0),
        _meta_gemma4,
    ),
}


# --------------------------------------------------------------------------- llama.cpp's converter


def _needs_the_pinned_source():
    """Skip where llama.cpp's converter and gguf-py are not fetched, and fail in CI, which always fetches them."""
    if llamagguf.vendored_path() is None:
        reason = ("llama.cpp is not vendored here. "
                  "Fetch it with `python tools/packaging/vendor_llama.py --skip-binaries`")
        if os.environ.get("CI"):
            pytest.fail(reason, pytrace=False)
        pytest.skip(reason)


def _vocabulary(size):
    """A folder with the tokeniser llama.cpp's Gemma converter counts, to drop embedding rows past the vocabulary."""
    folder = pathlib.Path(tempfile.mkdtemp(prefix="gguf-hybrid-"))
    words = {"model": {"vocab": {str(i): i for i in range(size)}}, "added_tokens": []}
    (folder / "tokenizer.json").write_text(json.dumps(words))
    return folder


def _converted(case, model):
    """What llama.cpp's own `modify_tensors` makes of the model's checkpoint, as `{gguf name: array}`."""
    _needs_the_pinned_source()
    real = _llama_cpp_converter(case.converter.replace("MiniCPM5Moe", "MiniCPM5MoE"))
    config = model.config
    text = _text(config)
    spec = config.to_dict()
    spec.update(text.to_dict())
    # What the converter's constructor and tensor index set on the class before any tensor is filtered.
    on_class = {"model_arch": real.model_arch, "no_mtp": True, "mtp_only": False}
    if case.arch == "nemotron_h_moe":  # the constructor switches the design when the config has experts
        on_class["model_arch"] = gguf.MODEL_ARCH.NEMOTRON_H_MOE
    if case.converter.startswith(("Glm5Next", "Glm4MoeLite", "GlmMoeDsa", "HYV3")):
        on_class["_n_main_layers"] = text.num_hidden_layers
    cls = type("Tiny", (real,), {**on_class, "_original_block_count": text.num_hidden_layers})
    me = object.__new__(cls)
    me.hparams = spec
    me.block_count = text.num_hidden_layers
    me.tensor_map = gguf.get_tensor_name_map(cls.model_arch, me.block_count)
    me.rope_parameters = spec.get("rope_parameters") or {}
    me.hf_arch = case.converter
    me.dir_model = _vocabulary(text.vocab_size)
    if case.arch.startswith("nemotron_h"):  # what the converter's constructor works out from the config
        kinds = text.layers_block_type
        me.hparam_prefixes, me._experts, me._tok_embd, me._mtp_bid = ["mamba"], None, None, None
        me._ssm_layers = [i for i, kind in enumerate(kinds) if kind == "linear_attention"]
        me._mlp_layers = [i for i, kind in enumerate(kinds) if kind in ("mlp", "moe")]
        me._attn_layers = [i for i, kind in enumerate(kinds) if kind == "full_attention"]
        me.d_model, me.n_group = text.mamba_head_dim, text.n_groups
        me.d_inner, me.is_moe = text.mamba_num_heads * text.mamba_head_dim, case.arch.endswith("_moe")
    if case.arch == "falcon-h1":
        me.n_group, me.d_inner, me.hparam_prefixes = text.mamba_n_groups, text.mamba_d_ssm, ["mamba"]
        for name in ("attention_in", "attention_out", "ssm_in", "ssm_out", "key"):
            setattr(me, f"{name}_multiplier", getattr(text, f"{name}_multiplier"))
        me.mlp_multipliers = text.mlp_multipliers
    if case.arch == "mamba2":
        me.d_model, me.expand, me.n_group = text.hidden_size, text.expand, text.n_groups
        me.d_inner = text.expand * text.hidden_size
    if case.arch == "granitehybrid":
        me.hparam_prefixes, me.n_group, me.d_model = ["mamba"], text.mamba_n_groups, text.mamba_d_head
        me.d_inner = text.mamba_n_heads * text.mamba_d_head
        me._attn_layers = [i for i, kind in enumerate(text.layer_types) if kind == "full_attention"]
        me._ssm_layers = [i for i, kind in enumerate(text.layer_types) if kind == "linear_attention"]
    me.is_mistral_format = False
    me.fuse_gate_up_exps = False
    me.fuse_qkv = False
    me._experts = [{} for _ in range(me.block_count)] if case.arch == "minicpm5_moe" else None
    me._experts_cache = {}
    me._native_experts, me._packed_experts, me._queries = {}, {}, {}
    me.loop = spec.get("loop_config") or {
        "core_start": spec.get("loop_layer_index_start"),
        "core_end": spec.get("loop_layer_index_end"),
    }
    me._unfusable_gate_up_layers = set()
    me._merge_parts = {}
    me._fp8_e4m3_preserved = set()
    me._ple_shards = {}
    me._ple_row_dim = None
    me._ple_scale = None
    me._mtp_fc = {}
    me.hadamard_folded_names = set
    source = {}
    for name, saved in _on_disk(model).items():
        value = saved
        if name.startswith(("model.visual.", "visual.")) or (name == "lm_head.weight" and text.tie_word_embeddings):
            continue
        ff = getattr(text, "moe_intermediate_size", 0)
        # A Qwen3-VL MoE checkpoint keeps each expert as [hidden, rows]; transformers 5 saves it the other way round.
        if case.arch == "qwen3vlmoe" and ".experts." in name and value.shape[1] in (2 * ff, text.hidden_size):
            value = value.transpose(1, 2).contiguous()
        source[name.replace("ngram_embedding.weight", "ngram_embedding.shard_0.weight")] = value
    me.model_tensors = {name: (lambda v=value: v) for name, value in source.items()}
    out = {}
    for name, value in source.items():
        kept = cls.filter_tensors((name, lambda value=value: value))
        if kept is None:
            continue
        match = re.search(r"\.(\d+)\.", kept[0])
        bid = int(match.group(1)) if match else None
        data = value if value.dtype == torch.int64 else value.float().clone()
        for made, written in me.modify_tensors(data, kept[0], bid):
            tensor = written
            if isinstance(tensor, gguf.LazyChunkedTensor):  # the n-gram table, written a shard at a time
                tensor = np.concatenate([chunk() for chunk in tensor._chunks])
            out[made] = tensor.float().numpy() if isinstance(tensor, torch.Tensor) else np.asarray(tensor, np.float32)
    if case.arch in ("lfm3", "gemma4"):  # the rotary mask, which the converter writes as an extra tensor
        for made, tensor in me.generate_extra_tensors():
            out[made] = tensor.numpy()
    assert not me._merge_parts
    return out


def _constants(w, model):
    for name, value in model.state_dict().items():
        leaf = name.rsplit(".", 1)[-1]
        if leaf == "layer_multipliers":
            w.add_ple_layer_multipliers(value.tolist())
        elif leaf == "ngram_heads_offsets":
            w.add_ple_head_offsets(value.tolist())
        elif leaf == "ngram_heads_vocab_sizes":
            w.add_ple_head_vocab_sizes(value.tolist())


def _write(path, case, model, *, draft=False, tensors=None):
    _needs_the_pinned_source()
    t = _text(model.config)
    w = gguf.GGUFWriter(str(path), case.arch)
    if draft:
        more = {"mlp_layer_types": [*t.mlp_layer_types, "sparse"]} if hasattr(t, "mlp_layer_types") else {}
        if hasattr(t, "layers_block_type"):
            more = {"layers_block_type": [*t.layers_block_type, "full_attention"]}
        longer = t.__class__(**{**t.to_dict(), **more, "num_hidden_layers": t.num_hidden_layers + 1,
                                "layer_types": [*t.layer_types, "full_attention"]})
        _head(w, longer)
        case.meta(w, longer)
        w.add_nextn_predict_layers(1)
        w.add_tensor(f"blk.{t.num_hidden_layers}.nextn.enorm.weight", np.ones(t.hidden_size, dtype=np.float32))
    else:
        _head(w, t)
        case.meta(w, t)
    _constants(w, model)
    for name, array in (tensors or _converted(case, model)).items():
        w.add_tensor(name, np.ascontiguousarray(array, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def _model(case):
    return _tiny_model(case.config(), 0, case.loader)


def _logits(model):
    with torch.no_grad():
        return model(input_ids=IDS).logits.float()


def _round_trip(case, tmp_path, **options):
    model = _model(case)
    path = _write(tmp_path / "tiny.gguf", case, model, **options)
    # A model with a vision tower takes the tower's size from the base config, as a real file does.
    base = model.config.to_dict() if _text(model.config) is not model.config else None
    found = G.plan(str(path), base_config=base, fetch=None)
    out = tmp_path / "out"
    record = G.convert(str(path), str(out), found=found)
    return model, found, out, record


SETTINGS = (
    *("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim", "layer_types"),
    *("rms_norm_eps", "norm_eps", "linear_conv_kernel_dim", "linear_key_head_dim", "linear_value_head_dim"),
    *("linear_num_key_heads", "linear_num_value_heads", "num_experts", "num_experts_per_tok", "moe_intermediate_size"),
    *("shared_expert_intermediate_size", "hc_count", "hc_lowrank", "indexer_n_heads", "indexer_head_dim"),
    *("indexer_budget", "indexer_compress_ratio", "ple_layer_ids", "ple_embed_dim", "ngram_size", "heads_per_ngram"),
    *("conv_L_cache", "num_dense_layers", "sliding_window"),
)


def _held(config, name):
    """Whether a config has one value of `name` for every layer (Gemma 4 refuses to answer where layers differ)."""
    try:
        return hasattr(config, name)
    except ValueError:
        return False
    except Exception as error:
        if "per-layer" not in str(error):
            raise
        return False


def _same_settings(found, wanted):
    """The rebuilt config says what the model's does: a wrong one can still give close logits on tiny weights."""
    for name in SETTINGS:
        if _held(wanted, name) and _held(found, name):
            assert getattr(found, name) == pytest.approx(getattr(wanted, name)), name
    ours, theirs = getattr(found, "rope_parameters", None), getattr(wanted, "rope_parameters", None) or {}
    for kind, params in theirs.items() if "rope_type" not in theirs else [(None, theirs)]:
        mine = ours[kind] if kind else ours
        for key in ("rope_theta", "partial_rotary_factor", "mrope_section"):
            if key in params:
                assert mine.get(key) == pytest.approx(params[key]), (kind, key)


@pytest.mark.parametrize("name", sorted(CASES))
def test_a_hybrid_design_unpacks_to_the_model_it_came_from(name, tmp_path):
    case = CASES[name]
    model, found, out, record = _round_trip(case, tmp_path)
    _same_settings(_text(found.config), _text(model.config))
    # The default vision tower a text GGUF's config describes is gigabytes; the test model's tiny one stands in.
    tower = getattr(model.config, "vision_config", None)
    stand_in = {"vision_config": tower} if tower is not None and record["absent"] else {}
    loaded, info = case.loader.from_pretrained(str(out), dtype=torch.float32, output_loading_info=True, **stand_in)
    assert all(k.startswith(tuple(record["absent"])) for k in info["missing_keys"]), info
    assert not info["unexpected_keys"], info
    weights = {}
    for shard in sorted(out.glob("model-*.safetensors")):
        weights.update(load_file(str(shard)))
    text = _text(model.config)
    expected = {
        k: v
        for k, v in model.state_dict().items()
        if not (k == "lm_head.weight" and text.tie_word_embeddings) and not k.startswith(tuple(record["absent"]))
    }
    assert set(weights) == set(expected)
    for key, value in expected.items():
        assert tuple(weights[key].shape) == tuple(value.shape), key
        if value.dtype == torch.int64:
            assert torch.equal(weights[key], value), key
        elif not case.scales_folded:
            assert torch.allclose(weights[key].float(), value.float(), rtol=1e-2, atol=1e-6), f"{key} did not come back"
    model.float()
    assert torch.allclose(_logits(loaded), _logits(model), atol=1e-3), (
        (_logits(loaded) - _logits(model)).abs().max().item()
    )


@pytest.mark.parametrize("name", ["qwen35", "qwen35moe", "glm5-next", "nemotron_h", "nemotron_h_moe"])
def test_the_draft_blocks_llama_cpp_appends_are_dropped(name, tmp_path):
    case = CASES[name]
    model, found, _out, _record = _round_trip(case, tmp_path, draft=True)
    layers = _text(model.config).num_hidden_layers
    assert _text(found.config).num_hidden_layers == layers
    assert found.detail.dropped == [f"blk.{layers}.nextn.enorm.weight"]


def test_a_merged_tensor_of_the_wrong_size_is_refused(tmp_path):
    case = CASES["qwen35"]
    model = _model(case)
    tensors = _converted(case, model)
    name = "blk.0.attn_qkv_gate.weight" if "blk.0.attn_qkv_gate.weight" in tensors else "blk.0.attn_qkv.weight"
    tensors[name] = tensors[name][:-1]
    path = _write(tmp_path / "tiny.gguf", case, model, tensors=tensors)
    with pytest.raises(G.GGUFImportError, match="numbers"):
        G.plan(str(path), fetch=None)


def test_a_tensor_of_the_wrong_size_is_refused_before_any_number_is_read(tmp_path):
    case = CASES["lfm3"]
    model = _model(case)
    tensors = _converted(case, model)
    tensors["blk.0.ffn_up.weight"] = tensors["blk.0.ffn_up.weight"][:-1]
    path = _write(tmp_path / "tiny.gguf", case, model, tensors=tensors)
    with pytest.raises(G.GGUFImportError, match="the file isn't the design it says it is"):
        G.plan(str(path), fetch=None)


def test_an_n_gram_table_without_its_hash_constants_is_refused(tmp_path, monkeypatch):
    case = CASES["qwen4exp"]
    model = _model(case)
    path = _write(tmp_path / "tiny.gguf", case, model)
    real = G.field

    def without(reader, key, default=None):
        return default if key.endswith("ple.layer_multipliers") else real(reader, key, default)

    monkeypatch.setattr(G, "field", without)
    with pytest.raises(G.GGUFImportError, match=r"ple\.layer_multipliers"):
        G.plan(str(path), fetch=None)


def test_value_heads_come_back_to_their_groups():
    from senbonzakura import gguf_recipes

    grouped = torch.arange(2 * 3 * 4).reshape(2, 3, 4)
    tiled = grouped.transpose(0, 1).reshape(24)
    assert torch.equal(gguf_recipes.reorder_v_heads(tiled, 0, 2, 6, 4), grouped.reshape(24))
    assert gguf_recipes.reorder_v_heads(tiled, 0, 6, 6, 4) is tiled


@pytest.mark.parametrize(
    ("architecture", "kind", "words"),
    [("dflash", "draft", "draft model"), ("controlvector", "vector", "steering vector")],
)
def test_a_draft_or_a_steering_vector_is_refused_and_left_out_of_a_folder(tmp_path, architecture, kind, words):
    path = tmp_path / "other.gguf"
    w = gguf.GGUFWriter(str(path), architecture)
    w.add_tensor("token_embd.weight", np.ones((4, 4), dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    assert G.header_kind(str(path)) == kind
    assert G.gguf_files(str(tmp_path)) == []
    with pytest.raises(G.GGUFImportError, match=words):
        G.plan(str(path), fetch=None)


def test_a_base_config_of_the_whole_model_gives_its_text_part_to_a_text_only_rebuild(tmp_path):
    case = CASES["qwen35"]
    model = _model(case)
    path = _write(tmp_path / "tiny.gguf", case, model)
    text = model.config.to_dict()
    text.update(model_type="qwen3_5_text", bos_token_id=5)
    whole = {"model_type": "qwen3_5", "text_config": text, "vision_config": dict(VISION)}
    found = G.plan(str(path), base_config=whole, fetch=None)
    assert found.config.model_type == "qwen3_5_text"
    assert any("bos_token_id" in note for note in found.notes)


def test_a_base_config_of_the_older_design_that_shares_the_text_model_keeps_it(tmp_path):
    case = CASES["qwen2vl"]
    model = _model(case)
    path = _write(tmp_path / "tiny.gguf", case, model)
    base = transformers.Qwen2VLConfig(
        text_config={**TEXT, "rope_parameters": {"rope_type": "default", "mrope_section": [2, 1, 1]}},
        vision_config=dict(depth=1, embed_dim=16, hidden_size=32, num_heads=2),
    ).to_dict()
    found = G.plan(str(path), base_config=base, fetch=None)
    assert found.config.model_type == "qwen2_vl"


def test_a_merged_tensor_the_model_has_no_room_for_is_refused():
    design = G.Design("x", splits=(("attn_qkv_gate", ("a.weight", "b.weight")),))
    with pytest.raises(G.GGUFImportError, match="no place"):
        G._place("blk.0.attn_qkv_gate.weight", {}, design, None, {})


def _field(values):
    return values.get


def test_settings_a_header_does_not_record_are_left_to_the_config():
    from senbonzakura import gguf_recipes as R

    out = {}
    R.qwen35(out, _field({"block_count": 4}), {})
    assert out["rope_parameters"] == {"rope_type": "default"}
    assert out["layer_types"] == ["linear_attention"] * 3 + ["full_attention"]
    assert "linear_num_value_heads" not in out and "num_experts" not in out
    for recipe in (R.deepstack, R.qwen_vl):
        out = {}
        recipe(out, _field({}), {})
        assert out == {}
    out = {}
    R.lfm2moe(out, _field({}), {})
    assert out == {"layer_types": []}


def test_an_n_gram_free_qwen4_and_an_unpadded_table_are_read():
    from senbonzakura import gguf_recipes as R

    out = {}
    R.qwen4exp(out, _field({"block_count": 4, "nextn_predict_layers": 1}), {})
    assert out["ple_layer_ids"] == [] and out["num_hidden_layers"] == 3 and "indexer_compress_ratio" not in out
    out = {}
    R.qwen4exp(out, _field({"block_count": 2, "ple.layers": [1]}), {})
    assert out["ple_layer_ids"] == [2] and "ple_embed_dim" not in out
    assert R._padding(100, None) is None


def test_lfm3_rotary_settings_without_the_frequency_table_or_the_sliding_pattern():
    from senbonzakura import gguf_recipes as R

    out = {}
    R.lfm3(out, _field({"attention.head_count_kv": [0, 4]}), {})
    assert out["layer_types"] == ["conv", "full_attention"]
    assert out["rope_parameters"]["full_attention"] == {"rope_type": "default", "rope_theta": 1_000_000.0}
    assert not out["use_attention_gate"] and not out["use_sandwich_norm"]


def test_a_tensor_outside_the_value_order_is_left_alone():
    from types import SimpleNamespace

    from senbonzakura import gguf_recipes as R

    text = SimpleNamespace(
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=2, linear_value_head_dim=2
    )
    config = SimpleNamespace(get_text_config=lambda: text)
    kept = torch.zeros(3)
    assert R.undo_value_order("model.layers.0.linear_attn.norm.weight", kept, config) is kept
    assert R.undo_value_order("model.layers.0.mlp.gate.weight", kept, config) is kept


def test_keys_and_values_a_reusing_layer_has_no_use_for_are_dropped(tmp_path):
    case = CASES["gemma4"]
    model = _model(case)
    tensors = _converted(case, model)
    extra = ["blk.3.attn_k.weight", "blk.3.attn_v.weight", "blk.3.attn_k_norm.weight"]
    for name in extra:
        tensors[name] = tensors[name.replace("blk.3", "blk.1")]
    path = _write(tmp_path / "tiny.gguf", case, model, tensors=tensors)
    found = G.plan(str(path), fetch=None)
    assert set(extra) <= set(found.detail.dropped)


def test_a_tensor_with_no_place_in_a_layer_that_reuses_nothing_is_still_refused(tmp_path):
    case = CASES["gemma4"]
    model = _model(case)
    tensors = _converted(case, model)
    tensors["blk.0.attn_k_conv.weight"] = tensors["blk.0.attn_k.weight"]
    path = _write(tmp_path / "tiny.gguf", case, model, tensors=tensors)
    with pytest.raises(G.GGUFImportError, match="no place"):
        G.plan(str(path), fetch=None)


def test_a_gemma_4_file_that_shares_keys_and_values_is_unpacked_rather_than_read_by_transformers():
    shared = {"gemma4.attention.shared_kv_layers": 2}
    assert not G.native("gemma4", shared) and G.supported("gemma4", shared)
    assert G.native("gemma4", {"gemma4.attention.shared_kv_layers": 0})


def test_an_experts_scale_kept_apart_is_multiplied_back_in(tmp_path):
    case = CASES["inkling2_loop"]
    model = _model(case)
    tensors = _converted(case, model)
    factors = np.array([1.0, 2.0, 4.0, 0.5], dtype=np.float32)
    name = "blk.0.ffn_down_exps.weight"
    tensors[name] = tensors[name] / factors[:, None, None]
    tensors["blk.0.ffn_down_exps.scale"] = factors
    path = _write(tmp_path / "tiny.gguf", case, model, tensors=tensors)
    out = tmp_path / "out"
    G.convert(str(path), str(out), found=G.plan(str(path), fetch=None))
    weights = {}
    for shard in sorted(out.glob("model-*.safetensors")):
        weights.update(load_file(str(shard)))
    want = model.state_dict()["model.layers.0.mlp.experts.down_proj"]
    assert torch.allclose(weights["model.layers.0.mlp.experts.down_proj"].float(), want.float(), rtol=1e-2, atol=1e-6)


def test_a_draft_written_under_its_main_models_design_name_is_known_by_its_token_map(tmp_path):
    path = tmp_path / "fastmtp.gguf"
    w = gguf.GGUFWriter(str(path), "qwen35")
    w.add_tensor("d2t", np.arange(4, dtype=np.int32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    with pytest.raises(G.GGUFImportError, match="draft model"):
        G.plan(str(path), fetch=None)


def test_weights_packed_into_whole_number_tables_are_refused_as_a_custom_layout(tmp_path):
    path = tmp_path / "packed.gguf"
    w = gguf.GGUFWriter(str(path), "qwen35")
    w.add_tensor("blk.0.attn_q.nf_data", np.arange(64, dtype=np.int32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    with pytest.raises(G.GGUFImportError, match="custom layout"):
        G.plan(str(path), fetch=None)


@pytest.mark.parametrize(("sizes", "expected"), [([0, 24, 24], 24), ([0, 0], None), (24, 24)])
def test_a_per_layer_list_of_one_expert_size_is_that_size(sizes, expected):
    assert gguf_recipes._shared_size(sizes) == expected


def test_experts_of_different_sizes_in_different_layers_are_refused(tmp_path):
    path = tmp_path / "uneven.gguf"
    w = gguf.GGUFWriter(str(path), "nemotron_h_moe")
    w.add_block_count(2)
    w.add_expert_count(4)
    # The PyPI gguf's add_expert_feed_forward_length takes one number; only llama.cpp's takes one per layer.
    w.add_array(gguf.Keys.LLM.EXPERT_FEED_FORWARD_LENGTH.format(arch="nemotron_h_moe"), [16, 24])
    w.add_tensor("token_embd.weight", np.zeros((4, 4), dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    with pytest.raises(G.GGUFImportError, match="experts of different sizes"):
        G.plan(str(path), fetch=None)


@pytest.mark.parametrize("name", ["glm4-moe-lite", "deepseek-v3"])
def test_the_base_models_config_picks_which_of_the_look_alike_classes_is_built(tmp_path, name):
    case = CASES[name]
    model = _model(case)
    path = _write(tmp_path / "tiny.gguf", case, model)
    found = G.plan(str(path), base_config=model.config.to_dict(), fetch=None)
    assert found.model_class == case.converter
