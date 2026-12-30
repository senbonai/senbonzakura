# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Every design `gguf_import.DESIGNS` unpacks: a tiny model, written as a GGUF the way llama.cpp's converter writes it,
unpacked, and compared with the model it came from.

One row of `CASES` per design. For each, a tiny Hugging Face model with seeded random weights (every number already at
bf16, noise on the norms and biases so a shift or a reorder shows) is turned into GGUF tensors by `_forward`, which is
llama.cpp's converter for that design written out: the names from gguf's own table, then the reorder, offset or
re-layout `conversion/<design>.py` applies. The file is unpacked and the test insists on three things: every tensor
comes back exactly, the shapes are the model's, and the reloaded model gives the same logits (which also proves the
settings the file carries are enough to rebuild the config).

`test_each_recipe_is_what_llama_cpps_converter_does` runs the real converter's `modify_tensors` on the same tiny
models, when the pinned llama.cpp source is vendored here, so `_forward` can't drift from what it claims to be.
"""

from __future__ import annotations

import dataclasses
import os
import re
import sys

import numpy as np
import pytest
import torch
import transformers
from safetensors.torch import load_file

from senbonzakura import gguf_import as G
from senbonzakura import llamagguf, vendored

llamagguf.activate()
import gguf  # noqa: E402
from gguf import LlamaFileType  # noqa: E402

IDS = torch.tensor([[1, 5, 9, 13, 2, 40, 7, 21]])

#: Shapes shared by the tiny models: 4 query heads over 2 key and value heads of 8 numbers each.
BASE = dict(
    vocab_size=64,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    max_position_embeddings=128,
    pad_token_id=0,
    bos_token_id=1,
    eos_token_id=2,
)


# --------------------------------------------------------------------------- what llama.cpp does, per design


def _permute(array, heads):
    """llama.cpp's rotary reorder of a query or key weight or bias (`LlamaModel.permute`)."""
    return array.reshape(heads, 2, array.shape[0] // heads // 2, *array.shape[1:]).swapaxes(1, 2).reshape(array.shape)


def _neox_qkv(array, heads):
    """conversion/gptneox.py: `[head, (q, k, v), size]` rewritten as all the q, then all the k, then all the v."""
    rows = array.shape[0]
    rest = array.shape[1:]
    split = array.reshape(heads, 3, rows // heads // 3, *rest)
    return np.concatenate([split[:, i].reshape(-1, *rest) for i in range(3)], axis=0)


@dataclasses.dataclass
class Case:
    arch: str  # llama.cpp's architecture name
    config: object  # () -> the tiny Hugging Face config
    converter: str  # the Hugging Face class name llama.cpp's converter registers
    meta: object = None  # (writer, config) -> None: what the converter's set_gguf_parameters adds
    permute: bool = False  # q and k reordered
    norm_shift: float = 0.0  # added to every Hugging Face tensor whose name ends with `shift_suffix`
    shift_suffix: str = "norm.weight"
    neox_qkv: bool = False
    model_type: str | None = None  # what the unpack should rebuild; default the config's own
    feed_forward: object = None  # (config) -> the feed forward length the converter writes
    strip: str | None = None  # a Hugging Face name prefix the converter drops (`model.language_model.` -> `model.`)
    drop: tuple = ()  # Hugging Face name prefixes the text GGUF never holds (a vision tower)
    made_up: object = None  # (config) -> {gguf name: array} the converter makes up from settings
    loader: object = transformers.AutoModelForCausalLM  # how the unpacked folder is loaded back
    experts: str | None = None  # where each expert's weights sit on disk (`mlp.experts`); None for a dense design
    expert_weights: tuple = ("gate_proj", "up_proj", "down_proj")  # what the checkpoint calls each expert's weights
    expert_count: str = "num_experts"  # the config's name for how many experts there are
    stacked: bool = False  # the checkpoint already holds the experts stacked, the gate and up in one tensor
    variant: bool = False  # the design shares llama.cpp's architecture name with a dense one (llama, for Mixtral)


def _theta(cfg):
    params = getattr(cfg, "rope_parameters", None) or {}
    return params.get("rope_theta") or getattr(cfg, "rope_theta", None)


def _common(writer, cfg, case):
    """What `TextModel.set_gguf_parameters` writes for every design (conversion/base.py)."""
    writer.add_block_count(cfg.num_hidden_layers)
    writer.add_context_length(cfg.max_position_embeddings)
    writer.add_embedding_length(cfg.hidden_size)
    writer.add_feed_forward_length(case.feed_forward(cfg) if case.feed_forward else cfg.intermediate_size)
    writer.add_head_count(cfg.num_attention_heads)
    kv = getattr(cfg, "num_key_value_heads", None)
    if kv is not None:
        writer.add_head_count_kv(kv)
    if _theta(cfg) is not None:
        writer.add_rope_freq_base(float(_theta(cfg)))
    head_dim = getattr(cfg, "head_dim", None)
    if head_dim is not None:
        writer.add_key_length(head_dim)
        writer.add_value_length(head_dim)
    # What the converter's vocabulary step records, so a tiny vocabulary never meets a real model's default ids.
    writer.add_pad_token_id(0)
    writer.add_bos_token_id(1)
    writer.add_eos_token_id(2)
    writer.add_file_type(LlamaFileType.ALL_F32)


def _rms(eps):
    return lambda w, cfg: w.add_layer_norm_rms_eps(cfg.rms_norm_eps if eps is None else eps)


def _rope_dims(w, cfg):
    params = cfg.rope_parameters or {}
    head = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    w.add_rope_dimension_count(int(head * params.get("partial_rotary_factor", 1.0)))


def _olmo_meta(w, cfg):
    w.add_layer_norm_eps(1e-5)
    w.add_clamp_kqv(cfg.clip_qkv)


def _olmo3_meta(w, cfg):
    w.add_layer_norm_rms_eps(cfg.rms_norm_eps)
    w.add_sliding_window(cfg.sliding_window)
    w.add_sliding_window_pattern([t == "sliding_attention" for t in cfg.layer_types])


def _granite_meta(w, cfg):
    w.add_layer_norm_rms_eps(cfg.rms_norm_eps)
    w.add_attention_scale(cfg.attention_multiplier)
    w.add_embedding_scale(cfg.embedding_multiplier)
    w.add_residual_scale(cfg.residual_multiplier)
    w.add_logit_scale(cfg.logits_scaling)


def _smollm3_meta(w, cfg):
    w.add_layer_norm_rms_eps(cfg.rms_norm_eps)
    w.add_rope_pattern([bool(x) for x in cfg.no_rope_layers])


def _ministral3_meta(w, cfg):
    params = cfg.rope_parameters
    w.add_layer_norm_rms_eps(cfg.rms_norm_eps)
    w.add_rope_scaling_type(gguf.RopeScalingType.YARN)
    w.add_rope_scaling_factor(params["factor"])
    w.add_rope_scaling_orig_ctx_len(params["original_max_position_embeddings"])
    w.add_rope_scaling_yarn_beta_fast(params["beta_fast"])
    w.add_rope_scaling_yarn_beta_slow(params["beta_slow"])
    w.add_rope_scaling_yarn_log_mul(params["mscale_all_dim"])
    w.add_attn_temperature_scale(params["llama_4_scaling_beta"])


def _cohere_meta(w, cfg):
    w.add_layer_norm_eps(cfg.layer_norm_eps)
    w.add_logit_scale(cfg.logit_scale)
    w.add_rope_scaling_type(gguf.RopeScalingType.NONE)


def _cohere2_meta(w, cfg):
    _cohere_meta(w, cfg)
    w.add_sliding_window(cfg.sliding_window)
    w.add_vocab_size(cfg.vocab_size)


def _gemma_meta(w, cfg):
    w.add_layer_norm_rms_eps(cfg.rms_norm_eps)


def _phi_meta(w, cfg):
    w.add_layer_norm_eps(cfg.layer_norm_eps)
    _rope_dims(w, cfg)


def _neox_meta(w, cfg):
    w.add_layer_norm_eps(cfg.layer_norm_eps)
    w.add_parallel_residual(cfg.use_parallel_residual)
    _rope_dims(w, cfg)


def _starcoder_meta(w, cfg):
    w.add_layer_norm_eps(cfg.layer_norm_epsilon)


def _exaone_meta(w, cfg):
    w.add_layer_norm_rms_eps(cfg.rms_norm_eps)
    w.add_vocab_size(cfg.vocab_size)
    w.add_sliding_window(cfg.sliding_window)
    w.add_sliding_window_pattern([t == "sliding_attention" for t in cfg.layer_types])


def _jais_meta(w, cfg):
    w.add_layer_norm_eps(cfg.layer_norm_eps)
    w.add_rope_dimension_count(cfg.head_dim)


def _glm_meta(w, cfg):
    w.add_layer_norm_rms_eps(cfg.rms_norm_eps)
    _rope_dims(w, cfg)


def _cfg(cls, **kw):
    return lambda: cls(**{**BASE, **kw})


def _muse_config():
    return transformers.MuseGlimmerConfig(
        text_config=dict(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            sliding_window=16,
            qk_scale_factor=3.5,
            final_logit_softcapping=30.0,
            output_multiplier=0.5,
            layer_types=["sliding_attention", "full_attention"],
            rope_parameters={"rope_theta": 500000.0, "rope_type": "default"},
            max_position_embeddings=128,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
        ),
        vision_config=dict(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            layer_types=["full_attention"],
        ),
        out_hidden_size=32,
        projector_hidden_size=16,
    )


def _muse_meta(w, cfg):
    w.add_layer_norm_rms_eps(cfg.rms_norm_eps)
    w.add_final_logit_softcapping(cfg.final_logit_softcapping)
    w.add_logit_scale(cfg.output_multiplier)
    w.add_sliding_window(cfg.sliding_window)
    w.add_sliding_window_pattern([t == "sliding_attention" for t in cfg.layer_types])


def _muse_made_up(cfg):
    """conversion/muse_glimmer.py: q_norm holds qk_scale_factor and k_norm is ones, for every block."""
    out = {}
    for block in range(cfg.num_hidden_layers):
        out[f"blk.{block}.attn_q_norm.weight"] = np.full((cfg.head_dim,), cfg.qk_scale_factor, dtype=np.float32)
        out[f"blk.{block}.attn_k_norm.weight"] = np.ones((cfg.head_dim,), dtype=np.float32)
    return out


def _olmoe_meta(w, cfg):
    w.add_layer_norm_rms_eps(cfg.rms_norm_eps)
    w.add_expert_count(cfg.num_experts)
    w.add_expert_used_count(cfg.num_experts_per_tok)


def _mixtral_meta(w, cfg):
    w.add_layer_norm_rms_eps(cfg.rms_norm_eps)
    w.add_expert_count(cfg.num_local_experts)
    w.add_expert_used_count(cfg.num_experts_per_tok)


def _routed_meta(w, cfg):
    """conversion/glm.py and conversion/dots1.py: the routed and shared experts, and how the router weighs them."""
    w.add_layer_norm_rms_eps(cfg.rms_norm_eps)
    w.add_expert_count(cfg.n_routed_experts)
    w.add_expert_used_count(cfg.num_experts_per_tok)
    w.add_expert_feed_forward_length(cfg.moe_intermediate_size)
    w.add_expert_shared_count(cfg.n_shared_experts)
    w.add_leading_dense_block_count(cfg.first_k_dense_replace)
    w.add_expert_weights_scale(cfg.routed_scaling_factor)
    w.add_expert_weights_norm(cfg.norm_topk_prob)


def _glm4moe_meta(w, cfg):
    _routed_meta(w, cfg)
    _rope_dims(w, cfg)


_ROUTED = dict(
    intermediate_size=64,
    moe_intermediate_size=16,
    n_routed_experts=4,
    num_experts_per_tok=2,
    n_shared_experts=1,
    first_k_dense_replace=1,
    head_dim=8,
    routed_scaling_factor=2.5,
    norm_topk_prob=True,
)

CASES = {
    # conversion/granite.py: input_linear holds the gate then the up of every expert, output_linear the down.
    "granitemoe": Case(
        "granitemoe",
        _cfg(
            transformers.GraniteMoeConfig,
            intermediate_size=16,
            num_local_experts=4,
            num_experts_per_tok=2,
            attention_multiplier=0.5,
            embedding_multiplier=2.0,
            residual_multiplier=0.5,
            logits_scaling=4.0,
        ),
        "GraniteMoeForCausalLM",
        lambda w, cfg: (_granite_meta(w, cfg), w.add_expert_count(4), w.add_expert_used_count(2)),
        permute=True,
        experts="block_sparse_moe",
        expert_weights=("input_linear", "input_linear", "output_linear"),
        expert_count="num_local_experts",
        stacked=True,
    ),
    "glm4moe": Case(
        "glm4moe",
        _cfg(transformers.Glm4MoeConfig, **_ROUTED),
        "Glm4MoeForCausalLM",
        _glm4moe_meta,
        experts="mlp.experts",
        expert_count="n_routed_experts",
    ),
    "dots1": Case(
        "dots1",
        _cfg(transformers.Dots1Config, **_ROUTED),
        "Dots1ForCausalLM",
        _routed_meta,
        experts="mlp.experts",
        expert_count="n_routed_experts",
    ),
    # conversion/llama.py: Mixtral is a llama file with `expert_count`; w1 is the gate, w3 the up and w2 the down.
    "mixtral": Case(
        "llama",
        _cfg(transformers.MixtralConfig, intermediate_size=16, num_local_experts=4, num_experts_per_tok=2),
        "MixtralForCausalLM",
        _mixtral_meta,
        permute=True,
        experts="block_sparse_moe.experts",
        expert_weights=("w1.weight", "w3.weight", "w2.weight"),
        expert_count="num_local_experts",
        variant=True,
    ),
    "olmoe": Case(
        "olmoe",
        _cfg(transformers.OlmoeConfig, intermediate_size=16, num_experts=4, num_experts_per_tok=2),
        "OlmoeForCausalLM",
        _olmoe_meta,
        experts="mlp.experts",
    ),
    "muse-glimmer": Case(
        "muse-glimmer",
        _muse_config,
        "MuseGlimmerForConditionalGeneration",
        _muse_meta,
        permute=True,
        norm_shift=1.0,
        shift_suffix="layernorm.weight",
        strip="model.language_model.",
        drop=("model.vision_tower.", "model.vision_adapter.", "model.vision_projection."),
        made_up=_muse_made_up,
        loader=transformers.AutoModelForImageTextToText,
    ),
    "olmo": Case("olmo", _cfg(transformers.OlmoConfig, clip_qkv=8.0), "OlmoForCausalLM", _olmo_meta, permute=True),
    "olmo2": Case("olmo2", _cfg(transformers.Olmo2Config), "Olmo2ForCausalLM", _rms(None)),
    "olmo3": Case(
        "olmo2",
        _cfg(transformers.Olmo3Config, sliding_window=16, layer_types=["sliding_attention", "full_attention"]),
        "Olmo3ForCausalLM",
        _olmo3_meta,
        model_type="olmo3",
    ),
    "granite": Case(
        "granite",
        _cfg(
            transformers.GraniteConfig,
            attention_multiplier=0.1,
            embedding_multiplier=2.0,
            residual_multiplier=0.5,
            logits_scaling=4.0,
        ),
        "GraniteForCausalLM",
        _granite_meta,
        permute=True,
    ),
    "arcee": Case("arcee", _cfg(transformers.ArceeConfig), "ArceeForCausalLM", _rms(None), permute=True),
    "smollm3": Case(
        "smollm3",
        _cfg(transformers.SmolLM3Config, no_rope_layers=[1, 0], layer_types=["full_attention", "full_attention"]),
        "SmolLM3ForCausalLM",
        _smollm3_meta,
        permute=True,
    ),
    "mistral3": Case(
        "mistral3",
        _cfg(
            transformers.Ministral3Config,
            head_dim=8,
            rope_parameters={
                "rope_type": "yarn",
                "rope_theta": 50000.0,
                "factor": 4.0,
                "original_max_position_embeddings": 64,
                "max_position_embeddings": 128,
                "beta_fast": 16.0,
                "beta_slow": 2.0,
                "mscale_all_dim": 0.9,
                "mscale": 1.0,
                "llama_4_scaling_beta": 0.2,
            },
        ),
        "Ministral3ForCausalLM",
        _ministral3_meta,
        permute=True,
    ),
    "command-r": Case("command-r", _cfg(transformers.CohereConfig, logit_scale=0.5), "CohereForCausalLM", _cohere_meta),
    "command-r-qk-norm": Case(
        "command-r",
        _cfg(transformers.CohereConfig, logit_scale=0.5, use_qk_norm=True),
        "CohereForCausalLM",
        _cohere_meta,
    ),
    "cohere2": Case(
        "cohere2",
        _cfg(transformers.Cohere2Config, logit_scale=0.5, sliding_window=16),
        "Cohere2ForCausalLM",
        _cohere2_meta,
    ),
    "gemma": Case("gemma", _cfg(transformers.GemmaConfig, head_dim=8), "GemmaForCausalLM", _gemma_meta, norm_shift=1.0),
    "phi2": Case(
        "phi2",
        _cfg(transformers.PhiConfig, intermediate_size=128, num_key_value_heads=4),
        "PhiForCausalLM",
        _phi_meta,
        feed_forward=lambda cfg: 4 * cfg.hidden_size,
    ),
    "gptneox": Case(
        "gptneox",
        _cfg(transformers.GPTNeoXConfig, num_key_value_heads=None),
        "GPTNeoXForCausalLM",
        _neox_meta,
        neox_qkv=True,
    ),
    "starcoder": Case(
        "starcoder",
        lambda: transformers.GPTBigCodeConfig(
            vocab_size=64, n_positions=128, n_embd=32, n_layer=2, n_head=4, n_inner=128, bos_token_id=1, eos_token_id=2
        ),
        "GPTBigCodeForCausalLM",
        _starcoder_meta,
        feed_forward=lambda cfg: 4 * cfg.hidden_size,
    ),
    "seed_oss": Case("seed_oss", _cfg(transformers.SeedOssConfig, head_dim=8), "SeedOssForCausalLM", _rms(None)),
    "exaone4": Case(
        "exaone4",
        _cfg(transformers.Exaone4Config, sliding_window=16, layer_types=["sliding_attention", "full_attention"]),
        "Exaone4ForCausalLM",
        _exaone_meta,
    ),
    "ernie4_5": Case("ernie4_5", _cfg(transformers.Ernie4_5Config, head_dim=8), "Ernie4_5ForCausalLM", _rms(None)),
    "hunyuan-dense": Case(
        "hunyuan-dense",
        _cfg(transformers.HunYuanDenseV1Config, head_dim=8),
        "HunYuanDenseV1ForCausalLM",
        _rms(None),
    ),
    "jais2": Case("jais2", _cfg(transformers.Jais2Config, head_dim=8), "Jais2ForCausalLM", _jais_meta),
    "glm4": Case("glm4", _cfg(transformers.Glm4Config, head_dim=8), "Glm4ForCausalLM", _glm_meta),
    "chatglm": Case("chatglm", _cfg(transformers.GlmConfig, head_dim=8), "GlmForCausalLM", _glm_meta),
}


# --------------------------------------------------------------------------- writing the tiny GGUF


def _tiny_model(cfg, seed=0, loader=transformers.AutoModelForCausalLM):
    """A seeded tiny model, every weight at bf16 and noise on every vector (norms and biases) so offsets show."""
    torch.manual_seed(seed)
    model = loader.from_config(cfg)
    with torch.no_grad():
        for param in model.parameters():
            if param.ndim == 1:
                param.add_(torch.randn_like(param) * 0.1)
            param.copy_(param.to(torch.bfloat16).float())
    return model.eval()


def _text(cfg):
    return cfg.get_text_config()


def _heads_of(cfg, name):
    text = _text(cfg)
    kv = getattr(text, "num_key_value_heads", None) or text.num_attention_heads
    return text.num_attention_heads if name.endswith(("attn_q.weight", "attn_q.bias")) else kv


def _forward(case, cfg, hf_name, gguf_name, array):
    """One Hugging Face tensor as llama.cpp's converter for this design writes it."""
    if case.permute and re.search(r"attn_[qk]\.(weight|bias)$", gguf_name):
        array = _permute(array, _heads_of(cfg, gguf_name))
    if case.norm_shift and hf_name.endswith(case.shift_suffix):
        array = array + case.norm_shift
    if case.neox_qkv and "attn_qkv" in gguf_name:
        array = _neox_qkv(array, _text(cfg).num_attention_heads)
    return array


def _on_disk(model):
    """The model's tensors as `save_pretrained` writes them: the format a checkpoint on the Hub has, and the one
    llama.cpp's converter reads. For a mixture of experts that is one tensor per expert and weight, where the
    model in memory keeps every expert's weights in one fused tensor. transformers does the unfusing, so the layout
    of the fused tensors is its word and not this test's.
    """
    import tempfile

    from safetensors.torch import load_file as load

    with tempfile.TemporaryDirectory(prefix="gguf-designs-") as folder:
        model.save_pretrained(folder)
        merged = {}
        for shard in sorted(__import__("pathlib").Path(folder).glob("*.safetensors")):
            merged.update(load(str(shard)))
    return merged


def _is_expert_weight(case, name):
    """Whether a checkpoint tensor is one of the experts' own weights, which llama.cpp stacks."""
    if case.stacked:
        return name.endswith(tuple(f".{case.experts}.{leaf}.weight" for leaf in set(case.expert_weights)))
    return f".{case.experts}." in name


def _stack_experts(case, source, cfg):
    """llama.cpp's stacking: for each block and kind, the experts' weights joined into one `[experts, rows, cols]`."""
    kinds = {
        "gate": gguf.MODEL_TENSOR.FFN_GATE_EXP,
        "up": gguf.MODEL_TENSOR.FFN_UP_EXP,
        "down": gguf.MODEL_TENSOR.FFN_DOWN_EXP,
    }
    out = {}
    for block in range(cfg.num_hidden_layers):
        if not any(k.startswith(f"model.layers.{block}.{case.experts}.") for k in source):
            continue  # a dense block, ahead of the first mixture of experts block
        if case.stacked:  # `input_linear` is [experts, 2 * ff, hidden]: the gate half, then the up half
            joined = source[f"model.layers.{block}.{case.experts}.{case.expert_weights[0]}.weight"].float().numpy()
            halves = {"gate": joined[:, : joined.shape[1] // 2], "up": joined[:, joined.shape[1] // 2 :]}
            down = source[f"model.layers.{block}.{case.experts}.{case.expert_weights[2]}.weight"]
            halves["down"] = down.float().numpy()
            for kind, tensor in kinds.items():
                out[gguf.TENSOR_NAMES[tensor].format(bid=block) + ".weight"] = np.ascontiguousarray(halves[kind])
            continue
        for kind, tensor in kinds.items():
            leaf = case.expert_weights[("gate", "up", "down").index(kind)]
            leaf = leaf if leaf.endswith(".weight") else f"{leaf}.weight"
            parts = [
                source[f"model.layers.{block}.{case.experts}.{e}.{leaf}"].float().numpy()
                for e in range(getattr(cfg, case.expert_count))
            ]
            out[gguf.TENSOR_NAMES[tensor].format(bid=block) + ".weight"] = np.stack(parts)
    return out


def _gguf_tensors(case, model):
    """`{gguf name: array}` for the model, by gguf's own name table and this design's recipe."""
    cfg = model.config
    text = _text(cfg)
    arch = next(a for a, n in gguf.MODEL_ARCH_NAMES.items() if n == case.arch)
    table = gguf.get_tensor_name_map(arch, text.num_hidden_layers)
    out = {}
    source = _on_disk(model) if case.experts else model.state_dict()
    for hf, value in source.items():
        if (hf == "lm_head.weight" and text.tie_word_embeddings) or hf.startswith(case.drop):
            continue
        if case.experts and _is_expert_weight(case, hf):
            continue
        mapped = hf.replace(case.strip, "model.", 1) if case.strip else hf
        # conversion/base.py: `e_score_correction_bias` is renamed to `e_score_correction.bias` before the lookup.
        looked_up = mapped.replace("e_score_correction_bias", "e_score_correction.bias")
        name = table.get_name(looked_up, try_suffixes=(".weight", ".bias"))
        assert name is not None, f"gguf has no name for {hf}"
        out[name] = _forward(case, cfg, hf, name, value.float().numpy().copy())
    if case.made_up:
        out.update(case.made_up(text))
    if case.experts:
        out.update(_stack_experts(case, source, text))
    return out


def _write(path, case, model, tensors=None):
    cfg = model.config
    writer = gguf.GGUFWriter(str(path), case.arch)
    _common(writer, _text(cfg), case)
    case.meta(writer, _text(cfg))
    for name, array in (tensors or _gguf_tensors(case, model)).items():
        writer.add_tensor(name, array)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def _unpack(case, tmp_path, cfg=None, seed=0):
    model = _tiny_model((cfg or case.config)(), seed, case.loader)
    source = tmp_path / "src"
    source.mkdir(exist_ok=True)
    path = _write(source / "tiny.gguf", case, model)
    found = G.plan(str(path), fetch=None)
    out = tmp_path / "out"
    record = G.convert(str(path), str(out), found=found)
    return model, found, out, record


def _logits(model):
    with torch.no_grad():
        return model(input_ids=IDS).logits.float()


# --------------------------------------------------------------------------- the round trips


#: The designs whose files carry something the PyPI `gguf` (0.19.0) cannot write or name: a tensor it has no entry for
#: (`exp_probs_b`, `ffn_gate_inp`) or a writer call it lacks (`add_rope_pattern`). llama.cpp's own gguf-py, vendored at
#: the pinned tag, has them all. A plain install reads these files too, since the unpack child prefers the vendored copy
#: and refuses a design it cannot read with a plain reason; it is only this test, which writes the file with the
#: `gguf` imported above, that needs the pinned copy.
NEEDS_THE_PINNED_GGUF_PY = frozenset({"dots1", "glm4moe", "granitemoe", "muse-glimmer", "smollm3"})


def require_the_pinned_gguf_py(name, *, environ=None, vendored_path=None):
    """Skip with the reason where the pinned gguf-py is absent, and fail where it must not be: CI.

    A developer's checkout fetches the vendored tree only when somebody asks, so the designs that need it skip there
    with the command that fetches it. A runner (`CI` is set) fetches it in every job, so its absence is a broken
    job and not a reason to skip: it fails, and the failure names the step that went missing.
    """
    if name not in NEEDS_THE_PINNED_GGUF_PY:
        return
    environ = os.environ if environ is None else environ
    folder = llamagguf.vendored_path() if vendored_path is None else vendored_path()
    if folder is not None:
        return
    reason = (
        f"the {name} design needs llama.cpp's gguf-py at the pinned tag, which is not vendored here. Fetch it with "
        f"`python tools/packaging/vendor_llama.py --skip-binaries`"
    )
    if environ.get("CI"):
        pytest.fail(f"{reason}. CI fetches it in every job, so this job lost that step.", pytrace=False)
    pytest.skip(reason)


@pytest.mark.parametrize("name", sorted(CASES))
def test_a_design_unpacks_to_the_model_it_came_from(name, tmp_path):
    require_the_pinned_gguf_py(name)
    case = CASES[name]
    model, found, out, record = _unpack(case, tmp_path)
    assert found.config.model_type == (case.model_type or model.config.model_type)
    assert record["format"] == "gguf" and record["quant"] == "F32"
    # A text GGUF holds no vision tower, so the unpacked config describes the default one, which is gigabytes of
    # random weights to load. The test model's own tiny tower stands in for it.
    tower = getattr(model.config, "vision_config", None)
    stand_in = {"vision_config": tower} if tower is not None and record["absent"] else {}
    loaded, info = case.loader.from_pretrained(str(out), dtype=torch.float32, output_loading_info=True, **stand_in)
    assert all(k.startswith(tuple(record["absent"])) for k in info["missing_keys"]), info
    assert not info["unexpected_keys"], info
    assert tuple(record["absent"]) == tuple(G.DESIGNS[case.arch].absent)
    weights = {}
    for shard in sorted(out.glob("model-*.safetensors")):
        weights.update(load_file(str(shard)))
    expected = {
        k: v
        for k, v in model.state_dict().items()
        if not (k == "lm_head.weight" and _text(model.config).tie_word_embeddings) and not k.startswith(case.drop)
    }
    assert set(weights) == set(expected)
    for key, value in expected.items():
        assert weights[key].dtype == torch.bfloat16
        assert tuple(weights[key].shape) == tuple(value.shape), key
        assert torch.equal(weights[key].float(), value.float()), f"{key} did not come back"
    assert torch.allclose(_logits(loaded), _logits(model), atol=1e-5), (
        (_logits(loaded) - _logits(model)).abs().max().item()
    )


# --------------------------------------------------------------------------- the recipes are llama.cpp's


def _llama_cpp_converter(hf_arch):
    """llama.cpp's converter class for a Hugging Face architecture, from the vendored source, or a skip."""
    src = vendored.VENDOR_SRC
    if not (src / "conversion" / "__init__.py").is_file():
        pytest.skip("llama.cpp's converter is fetched at build time and is not in this checkout")
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    try:
        import conversion
    except ImportError as exc:  # a converter dependency (the mistral tools, say) isn't installed here
        pytest.skip(f"llama.cpp's converter can't be imported here: {exc}")
    cls = conversion.get_model_class(hf_arch)
    return getattr(cls, "Ministral3Model", cls)


def _converter_output(case, model):
    """What llama.cpp's own `modify_tensors` makes of the model's tensors, as `{gguf name: array}`."""
    cls = _llama_cpp_converter(case.converter)
    cfg = model.config
    text = _text(cfg)
    spec = cfg.to_dict()
    spec.update(text.to_dict())
    me = object.__new__(cls)
    if "n_routed_experts" in spec:  # what the dots1 converter's constructor does
        spec["num_experts"] = spec["n_routed_experts"]
    me.hparams = spec
    if hasattr(cls, "_n_main_layers"):  # the glm4moe converter's index_tensors step
        cls._n_main_layers = text.num_hidden_layers
    me.block_count = text.num_hidden_layers
    me.tensor_map = gguf.get_tensor_name_map(cls.model_arch, me.block_count)
    me.rope_parameters = spec.get("rope_parameters") or {}
    me.hf_arch = case.converter
    me.is_mistral_format = False
    me.fuse_gate_up_exps = False
    me.fuse_qkv = False
    me._experts = None
    me._unfusable_gate_up_layers = set()
    out = {}
    for name, value in (_on_disk(model) if case.experts else model.state_dict()).items():
        if (name == "lm_head.weight" and text.tie_word_embeddings) or name.startswith(case.drop):
            continue
        kept = cls.filter_tensors((name, lambda value=value: value))
        if kept is None:
            continue
        match = re.search(r"\.(\d+)\.", kept[0])
        bid = int(match.group(1)) if match else None
        for made, tensor in me.modify_tensors(value.float().clone(), kept[0], bid):
            out[made] = tensor.float().numpy()
    return out


@pytest.mark.parametrize("name", sorted(CASES))
def test_each_recipe_is_what_llama_cpps_converter_does(name):
    case = CASES[name]
    model = _tiny_model(case.config(), 0, case.loader)
    real = _converter_output(case, model)
    mine = _gguf_tensors(case, model)
    assert set(mine) == set(real), sorted(set(mine) ^ set(real))
    for key, array in real.items():
        assert mine[key].shape == array.shape, key
        assert np.array_equal(mine[key], array), f"{key} is not what llama.cpp's converter writes"


# --------------------------------------------------------------------------- the pieces, and what they refuse


def _fake(fields=None, tensors=()):
    """A reader stand-in with only metadata fields and tensor names."""
    from types import SimpleNamespace

    return SimpleNamespace(
        fields={k: SimpleNamespace(contents=lambda v=v: v) for k, v in (fields or {}).items()},
        tensors=[SimpleNamespace(name=n) for n in tensors],
    )


def test_every_recipe_here_is_a_design_the_import_knows():
    for case in CASES.values():
        header = {f"{case.arch}.expert_count": 4} if case.variant else None
        assert case.arch in G.DESIGNS and G.supported(case.arch, header)
        assert not G.native(case.arch, header), f"{case.arch} is read by transformers' own table, so it needs no entry"


def test_the_per_head_attention_layout_is_undone_for_a_weight_and_for_a_bias():
    heads, size, hidden = 4, 8, 32
    weight = np.random.default_rng(0).standard_normal((heads * 3 * size, hidden)).astype(np.float32)
    bias = np.random.default_rng(1).standard_normal((heads * 3 * size,)).astype(np.float32)
    for original in (weight, bias):
        written = _neox_qkv(original, heads)
        assert np.array_equal(G._per_head_qkv(torch.from_numpy(written), heads).numpy(), original)


def test_a_fused_attention_tensor_that_cannot_be_split_over_the_heads_is_refused():
    with pytest.raises(G.GGUFImportError, match="10 rows can't be split over 4 heads"):
        G._per_head_qkv(torch.zeros(10, 4), 4)
    with pytest.raises(G.GGUFImportError, match="can't be split over 0 heads"):
        G._per_head_qkv(torch.zeros(12, 4), 0)


def test_linear_and_yarn_rope_scaling_are_read_back_and_other_kinds_are_not():
    linear = _fake({"x.rope.scaling.type": "linear", "x.rope.scaling.factor": 4.0})
    assert G._rope_scaling(linear, "x") == {"rope_type": "linear", "factor": 4.0}
    yarn = _fake(
        {
            "x.rope.scaling.type": "yarn",
            "x.rope.scaling.factor": 8.0,
            "x.rope.scaling.original_context_length": 4096,
            "x.rope.scaling.yarn_beta_fast": 32.0,
            "x.rope.scaling.yarn_log_multiplier": 0.5,
            "x.attention.temperature_scale": 0.25,
        }
    )
    assert G._rope_scaling(yarn, "x") == {
        "rope_type": "yarn",
        "factor": 8.0,
        "original_max_position_embeddings": 4096,
        "beta_fast": 32.0,
        "mscale_all_dim": 0.5,
        "llama_4_scaling_beta": 0.25,
        "mscale": 1.0,
    }
    assert G._rope_scaling(_fake({"x.rope.scaling.type": "longrope", "x.rope.scaling.factor": 2.0}), "x") == {}
    assert G._rope_scaling(_fake({"x.rope.scaling.type": "linear"}), "x") == {}
    assert G._rope_scaling(_fake(), "x") == {}


def test_the_rotary_fraction_is_the_dimension_count_over_the_head_size():
    reader = _fake({"x.rope.dimension_count": 4})
    assert G._rotary_fraction({"head_dim": 8}, reader, "x") == 0.5
    assert G._rotary_fraction({"hidden_size": 32, "num_attention_heads": 4}, reader, "x") == 0.5
    assert G._rotary_fraction({}, reader, "x") is None
    assert G._rotary_fraction({"head_dim": 8}, _fake(), "x") is None


def test_a_rotary_fraction_and_a_rope_pattern_reach_the_settings(tmp_path):
    reader = _fake(
        {"x.rope.dimension_count": 2, "x.attention.key_length": 8, "x.attention.rope_pattern": [True, False]}
    )
    out = G._settings(reader, "x", G.Design("phi", rotary="partial_rotary_factor"))
    assert out["rope_parameters"] == {"partial_rotary_factor": 0.25}
    assert out["no_rope_layers"] == [1, 0]


def test_a_design_variant_is_picked_by_the_first_metadata_key_the_file_records():
    design = G.Design("olmo2", variants=(("attention.sliding_window", "olmo3"),))
    assert G._variant(_fake({"olmo2.attention.sliding_window": 16}), "olmo2", design).model_type == "olmo3"
    assert G._variant(_fake(), "olmo2", design).model_type == "olmo2"


def test_a_config_class_that_cannot_be_probed_sets_no_presence_settings():
    class Broken:
        def __init__(self):
            raise ValueError("needs arguments")

    assert G._presence_settings(_fake(tensors=["blk.0.attn_q.bias"]), Broken, G.Design("x")) == {}


def test_biases_and_query_norms_are_switched_by_the_tensors_the_file_holds():
    config = transformers.Jais2Config
    held = _fake(tensors=["blk.0.attn_q.bias", "blk.0.ffn_up.bias"])
    assert G._presence_settings(held, config, G.Design("jais2")) == {"attention_bias": True, "mlp_bias": True}
    bare = _fake(tensors=[])
    assert G._presence_settings(bare, config, G.Design("jais2")) == {"attention_bias": False, "mlp_bias": False}


def test_linear_rope_scaling_reaches_the_rebuilt_config(tmp_path):
    case = CASES["olmo"]
    model = _tiny_model(case.config())
    path = tmp_path / "scaled.gguf"
    writer = gguf.GGUFWriter(str(path), case.arch)
    _common(writer, model.config, case)
    case.meta(writer, model.config)
    writer.add_rope_scaling_type(gguf.RopeScalingType.LINEAR)
    writer.add_rope_scaling_factor(4.0)
    for name, array in _gguf_tensors(case, model).items():
        writer.add_tensor(name, array)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    found = G.plan(str(path), fetch=None)
    assert found.config.rope_parameters["rope_type"] == "linear"
    assert found.config.rope_parameters["factor"] == 4.0


# --------------------------------------------------------------------------- fused experts


def test_a_fused_name_that_the_model_does_not_hold_is_refused():
    down = "model.layers.0.mlp.experts.down_proj.weight"
    inverse = {"blk.0.ffn_down_exps": [down.removesuffix(".weight")]}
    with pytest.raises(G.GGUFImportError, match="no place"):
        G._fused_name(
            "blk.0.ffn_gate_exps.weight", "blk.0.ffn_gate_exps", "ffn_gate_exps", inverse, G.DESIGNS["olmoe"], {down}
        )


def test_a_gguf_holding_only_half_of_a_gate_and_up_pair_is_refused(tmp_path):
    case = CASES["olmoe"]
    model = _tiny_model(case.config(), 0, case.loader)
    kept = {k: v for k, v in _gguf_tensors(case, model).items() if k != "blk.1.ffn_up_exps.weight"}
    path = _write(tmp_path / "half.gguf", case, model, kept)
    found = G.plan(str(path), fetch=None)
    with pytest.raises(G.GGUFImportError, match="only part"):
        list(G.tensors(found))


# --------------------------------------------------------------------------- Mixtral shares llama's name


def test_a_llama_file_is_mixtral_only_when_it_records_experts(tmp_path):
    case = CASES["mixtral"]
    model, found, out, record = _unpack(case, tmp_path)
    assert found.config.model_type == "mixtral" and found.config.num_local_experts == 4
    assert found.detail.design.fused_gate_up and found.detail.design.model_type == "mixtral"
    # the dense design is untouched, so a dense llama file isn't read as a mixture of experts
    assert not G.DESIGNS["llama"].fused_gate_up and G.DESIGNS["llama"].model_type == "llama"
    assert G._variant(_fake({"llama.block_count": 2}), "llama", G.DESIGNS["llama"]) is G.DESIGNS["llama"]


def test_transformers_reads_a_dense_llama_but_not_one_with_experts():
    assert G.native("llama") is True
    assert G.native("llama", {"llama.block_count": 2}) is True
    assert G.native("llama", {"llama.expert_count": 0}) is True
    assert G.native("llama", {"llama.expert_count": 8}) is False
    assert G.native("llama", {"llama.expert_count": "eight"}) is True
    assert G.native("qwen2", {"qwen2.expert_count": 8}) is True
    assert G.supported("llama", {"llama.expert_count": 8}) is True
    assert G.native("olmo2", {"olmo2.expert_count": 8}) is False  # a variant that is not about experts


def test_the_largest_tensor_of_a_fused_design_counts_the_joined_gate_and_up(tmp_path):
    model, found, _out, _record = _unpack(CASES["mixtral"], tmp_path)
    cfg = model.config
    joined = cfg.num_local_experts * 2 * cfg.intermediate_size * cfg.hidden_size
    assert found.largest >= joined


# --------------------------------------------------------------------------- the pinned gguf-py a design needs


def test_a_design_that_needs_the_pinned_gguf_py_skips_with_the_command_when_it_is_absent_and_not_in_ci():
    with pytest.raises(pytest.skip.Exception, match=r"vendor_llama\.py --skip-binaries"):
        require_the_pinned_gguf_py("smollm3", environ={}, vendored_path=lambda: None)


def test_the_same_absence_is_a_failure_in_ci():
    with pytest.raises(pytest.fail.Exception, match=r"CI fetches it in every job"):
        require_the_pinned_gguf_py("smollm3", environ={"CI": "true"}, vendored_path=lambda: None)


def test_a_design_that_needs_nothing_special_and_a_present_copy_both_pass_through():
    require_the_pinned_gguf_py("olmo", environ={"CI": "true"}, vendored_path=lambda: None)
    require_the_pinned_gguf_py("smollm3", environ={"CI": "true"}, vendored_path=lambda: "/there")


def test_every_design_that_needs_the_pinned_gguf_py_is_a_design_here():
    assert set(CASES) >= NEEDS_THE_PINNED_GGUF_PY
