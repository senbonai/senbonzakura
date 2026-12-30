# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""GGUF, the first format of `unpackers`: a GGUF read back into a bf16 Hugging Face model folder.

WHY THIS EXISTS

Some models are published only as a GGUF. The measuring steps read a model through transformers, and
transformers reads a GGUF only for the designs in its own table (`GGUF_CONFIG_MAPPING`). A design missing
from that table, such as muse-glimmer, couldn't be measured at all, even when transformers runs the same
design from safetensors. This module is the general path: it rebuilds a bf16 safetensors folder from any
GGUF whose design is in `DESIGNS`, and that folder is then read like any other model.

HOW, TENSOR BY TENSOR

1. Names. llama.cpp's own name table (`gguf.get_tensor_name_map`) maps each Hugging Face name to a GGUF
   one. It is inverted for the file's design, and of the candidate Hugging Face names a GGUF name has,
   the one the Hugging Face model actually holds is taken. None, or two, is a refusal, never a guess.
2. Numbers. Every tensor is unpacked with `gguf.dequantize` (K-quants and IQ quants included) and cast
   to bfloat16, one tensor at a time, so a large model fits in ordinary memory.
3. What llama.cpp changed on the way in is undone, per design, as recorded in `DESIGNS`: the query and
   key rows reordered for its rotary layout, a constant added to some norms, and tensors it made up
   (which are checked against the setting they stand for, then dropped).
4. Shapes. Each tensor is checked against the shape the Hugging Face model, built on the `meta` device,
   expects. A missing or surplus tensor is a refusal.

The settings come from the GGUF's own metadata, laid over the base model's config.json when the GGUF
names a base model and that file can be read (it is JSON and carries no code). The GGUF wins on every
setting it records, so the result always matches the weights in the file.

WHAT IS LOST

A quantised GGUF's numbers were rounded when it was quantised, and unpacking can't undo that. The
result is the quantised model at bf16, not the original, and `unpackers.SIDECAR` says which quant type it came
from so every reading can say so.

SPLIT FILES

A model published as `name-00001-of-00003.gguf` and so on is read as one: `gguf_split` finds every part,
checks that they belong together (each part's own place keys, the architecture, the tensor total) and gives
this module a reader over all of them, so a tensor is read from whichever part holds it and no part is ever held whole.

WHICH GGUF-PY

The numbers and names come from llama.cpp's own gguf-py, pinned by commit and checksum in `vendor/pins.json` and put
ahead of the PyPI `gguf` package by `llamagguf` before the first read, so quant types and designs newer than the PyPI
release read back. Where this install doesn't carry it, the PyPI package is used and the refusals below say so.

WHAT IS REFUSED, WITH A REASON

Three refusals are honest ones, where nothing is wrong with what the person did, and a front end should not present them
as a fault: a design with no Hugging Face way to rebuild it (not in `DESIGNS` and not in transformers' table); a LoRA
adapter or a vision add on on its own (an mmproj file), which is not a whole model; and a header that can't be read (a
file that isn't a GGUF, or is damaged or only partly downloaded). The rest are about the files or this machine: a split
model with a part missing, or parts that don't belong together; a design the gguf-py in use doesn't know; a quant type
it can't unpack; and too little disk or memory, checked before the first byte is written.
"""

from __future__ import annotations

import dataclasses
import json
import os
import shutil

from . import gguf_recipes, gguf_split, unpackers
from .modelmap import GGUF_METADATA_SPELLINGS, gguf_suffix
from .unpackers import Plan, UnpackError

#: The GGUF types copied at full size. Every other type is quantised and is unpacked.
FULL_TYPES = ("F32", "F16", "BF16")
INTEGER_TYPES = frozenset({"I8", "I16", "I32", "I64"})

#: Tensors llama.cpp computes from the settings rather than copying from the model. They carry nothing
#: the settings don't, so they are dropped and named in the record.
DERIVED = ("rope_freqs",)


class GGUFImportError(UnpackError):
    """A GGUF this module won't rebuild, with the reason in plain words."""


@dataclasses.dataclass(frozen=True)
class Detail:
    """The GGUF part of a plan: the design, each GGUF tensor's Hugging Face name, and the tensors dropped."""

    architecture: str
    design: object
    mapping: dict
    dropped: list
    generated: dict = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class Design:
    """What llama.cpp's converter did to one design on the way into a GGUF, so it can be undone.

    model_type: transformers' config name for the rebuilt model.
    text_prefix: where llama.cpp's `model.` names sit in the Hugging Face class (a multimodal class
      keeps its text model one level down).
    permute_qk: the query and key rows were reordered from the rotate-half layout to the interleaved one.
    shift: (Hugging Face name suffix, amount llama.cpp added) pairs; the amount is taken off again.
    synthesised: GGUF tensor kinds llama.cpp made up from a setting; checked, then dropped.
    absent: Hugging Face module prefixes a text GGUF never holds (a vision tower).
    text_config: the key the text settings sit under in a multimodal config, or None.
    rotary: the key, in the Hugging Face `rope_parameters`, that holds the fraction of each head the rotary embedding
      turns, which llama.cpp records as a dimension count (`rope.dimension_count`); None when the model turns it all.
    qkv_per_head: the Hugging Face model keeps query, key and value in one tensor interleaved head by head, and
      llama.cpp's converter writes them as all the queries, then all the keys, then all the values; the order is
      put back.
    variants: (metadata key suffix, model type) pairs, or (suffix, model type, fields) triples, for designs llama.cpp
      writes under one name but Hugging Face splits in two; the first key the file records picks that model type
      instead of `model_type`, and a triple's fields replace the design's own (a mixture of experts is fused).
    renames: (text llama.cpp's name table has, text the Hugging Face model has) pairs, applied to the Hugging Face
      names the table gives, for a model whose parameters the table spells differently (granitemoe's `output_linear`).
    fused_gate_up: the Hugging Face model keeps every expert's gate and up weights in one `gate_up_proj` tensor,
      and llama.cpp stores them as two stacked tensors (`ffn_gate_exps`, `ffn_up_exps`); they are joined again.
    unshifted: Hugging Face name suffixes a `shift` suffix also matches but llama.cpp did not shift.
    negexp: GGUF tensor kinds stored as `-exp(x)`, put back to `x`.
    splits: (GGUF tensor kind, Hugging Face names under a layer) pairs, for weights llama.cpp concatenated by rows.
    joins: (GGUF tensor kind, Hugging Face name under a layer, place) triples, for one Hugging Face weight llama.cpp
        stores as several tensors; the places are put together in order.
    drop_draft: drop the draft (MTP) blocks llama.cpp appends after the model's own, which the text model never holds.
    value_order: the gated delta net's value heads are tiled in the GGUF and grouped in Hugging Face.
    settings: a `gguf_recipes` function that reads the design's own settings.
    alternates: other model types with the same text model, used when the base model's config is one of them.
    reused: GGUF tensor kinds a layer that reuses another layer's keys and values has no use for, so they are
        dropped where the model holds none (Gemma 4).
    bare: (GGUF tensor kind with its suffix, Hugging Face name under a layer) pairs llama.cpp's name table lacks.
    scaled: GGUF tensor kinds whose `.scale` sibling (one number an expert) llama.cpp keeps apart, multiplied back in.
    transposed: Hugging Face name suffixes llama.cpp writes transposed.
    padded_output: the output weights carry rows the Hugging Face model does not (a padded vocabulary), cut off.
    flattened: GGUF tensor kinds llama.cpp writes split into groups, flattened back.
    unbiased: the model type of a file whose routers have no score correction bias (DeepSeek V2).
    integers: GGUF tensor kinds that hold whole numbers, such as a routing table, copied as they are.
    swapped: GGUF tensor kinds of stacked experts whose last two dimensions llama.cpp transposes.
    gated_norms: (post norm kind, residual scale kind) pairs llama.cpp folds a residual gate into.
    original_config: set for a design whose settings come from the original model's config.json alone, to the model
        type that file gives the text model; without it the file is refused.
    """

    model_type: str
    text_prefix: str = "model."
    permute_qk: bool = False
    shift: tuple = ()
    synthesised: tuple = ()
    absent: tuple = ()
    text_config: str | None = None
    rotary: str | None = None
    qkv_per_head: bool = False
    variants: tuple = ()
    fused_gate_up: bool = False
    renames: tuple = ()
    unshifted: tuple = ()
    negexp: tuple = ()
    splits: tuple = ()
    joins: tuple = ()
    drop_draft: bool = False
    value_order: bool = False
    settings: object = None
    alternates: tuple = ()
    reused: tuple = ()
    scaled: tuple = ()
    transposed: tuple = ()
    flattened: tuple = ()
    padded_output: bool = False
    bare: tuple = ()
    unbiased: str | None = None
    integers: tuple = ()
    swapped: tuple = ()
    gated_norms: tuple = ()
    original_config: str | None = None


#: The gated delta net of Qwen3-Next, Qwen3.5 and Qwen4, as llama.cpp stores it: zero centred norms raised by 1,
#: `-exp(A_log)`, and `dt_bias` named as a bias of `dt_proj`.
_GATED_DELTA = {
    "shift": (("norm.weight", 1.0),),
    "unshifted": ("linear_attn.norm.weight",),
    "negexp": ("ssm_a",),
    "renames": (("linear_attn.dt_proj", "linear_attn.dt_bias"),),
    "drop_draft": True,
}

_SHARED_INPUTS = (
    ("attn_qkv_gate", ("linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight")),
    ("ssm_beta_alpha", ("linear_attn.in_proj_b.weight", "linear_attn.in_proj_a.weight")),
)

_HYPER_INPUTS = tuple(
    (
        f"hc_{ours}_down_inject",
        (
            f"{theirs}_hyper_connection.input_mix_weight_down.weight",
            f"{theirs}_hyper_connection.block_inject_weight.weight",
        ),
    )
    for ours, theirs in (("attn", "attn"), ("ffn", "mlp"))
)

_INDEXER_QK = "self_attn.indexer.index_qk_proj.weight"

#: Where Inkling 2 keeps each tensor llama.cpp names: the GGUF kind and suffix, and the Hugging Face name under a layer
#: (a whole name for a tensor outside the layers).
_INKLING2 = (
    *((f"attn_{leaf}.weight", f"self_attn.{leaf}_proj.linear.weight") for leaf in ("q", "k", "v")),
    ("attn_output.weight", "self_attn.o_proj.linear.weight"),
    ("attn_gate.weight", "self_attn.o_proj.gate_proj.weight"),
    ("attn_sink_proj.weight", "self_attn.sink_proj.weight"),
    *((f"attn_{leaf}_conv.weight", f"self_attn.{leaf}_proj.sconv.conv1d.weight") for leaf in ("k", "v")),
    *((f"attn_{leaf}_conv.weight", f"self_attn.{leaf}_proj.sconv.static_weight") for leaf in ("k", "v")),
    *((f"attn_{leaf}_conv_proj.weight", f"self_attn.{leaf}_proj.sconv.weight_proj.weight") for leaf in ("k", "v")),
    *((f"attn_{leaf}_inp_norm.weight", f"{leaf}_input_layernorm.weight") for leaf in ("q", "k", "v")),
    ("attn_q_clip.weight", "self_attn.q_proj.norm.scale"),
    ("attn_rel.weight", "self_attn.relative_position_bias.linear.weight"),
    ("attn_rel_bias.weight", "self_attn.relative_position_bias.proj"),
    ("attn_rel_clip.weight", "self_attn.relative_position_bias.norm.scale"),
    ("attn_norm.weight", "input_layernorm.weight"),
    ("ffn_norm.weight", "post_attention_layernorm.weight"),
    ("attn_post_conv.weight", "post_attention_convolution.conv1d.weight"),
    ("ffn_post_conv.weight", "post_mlp_convolution.conv1d.weight"),
    ("attn_res_query.weight", "attention_input.query"),
    ("ffn_res_query.weight", "mlp_input.query"),
    ("exp_probs_b.bias", "mlp.gate.e_score_correction_bias"),
    ("ffn_gate_inp.weight", "mlp.gate.weight"),
    ("ffn_gate_up_exps.weight", "mlp.experts.gate_up_proj"),
    ("ffn_down_exps.weight", "mlp.experts.down_proj"),
    *(
        (f"loop_{ours}_ctrl_{leaf}.weight", f"{theirs}_message_gate.{name}.weight")
        for ours, theirs in (("q", "q"), ("k", "k"), ("v", "v"), ("ffn", "mlp"))
        for leaf, name in (("down", "down_proj"), ("forget", "forget_gate_proj"), ("gain", "message_gate_proj"))
    ),
    ("token_embd_norm.weight", "model.embed_tokens.embed_norm.weight"),
    ("output_res_query.weight", "model.final_input.query"),
)
_MESSAGES = "model.message_input.query"

#: Where Nemotron H keeps each tensor: a layer's mixer is a Mamba 2 block, an attention block or a feed forward one, and
#: all three sit under `mixer`.
_NEMOTRON_H = (
    ("attn_norm.weight", "norm.weight"),
    ("ssm_in.weight", "mixer.in_proj.weight"),
    ("ssm_conv1d.weight", "mixer.conv1d.weight"),
    ("ssm_conv1d.bias", "mixer.conv1d.bias"),
    ("ssm_dt.bias", "mixer.dt_bias"),
    ("ssm_a", "mixer.A_log"),
    ("ssm_d", "mixer.D"),
    ("ssm_norm.weight", "mixer.norm.weight"),
    ("ssm_out.weight", "mixer.out_proj.weight"),
    *((f"attn_{ours}.weight", f"mixer.{theirs}_proj.weight") for ours, theirs in
      (("q", "q"), ("k", "k"), ("v", "v"), ("output", "o"))),
    *((f"ffn_{leaf}.weight", f"mixer.{leaf}_proj.weight") for leaf in ("up", "down")),
    *((f"ffn_{leaf}_exps.weight", f"mixer.experts.{leaf}_proj") for leaf in ("up", "down")),
    *((f"ffn_{leaf}_shexp.weight", f"mixer.shared_experts.{leaf}_proj.weight") for leaf in ("up", "down")),
    ("ffn_gate_inp.weight", "mixer.gate.weight"),
    ("exp_probs_b.bias", "mixer.gate.e_score_correction_bias"),
    ("ffn_latent_down.weight", "mixer.pre_expert_proj.weight"),
    ("ffn_latent_up.weight", "mixer.post_expert_proj.weight"),
)

#: Where GLM-5 Next keeps each tensor llama.cpp names, under a layer.
_GLM5_NEXT = (
    *((f"attn_{ours}.weight", f"self_attn.{theirs}_proj.weight") for ours, theirs in
      (("q", "q"), ("k", "k"), ("v", "v"), ("output", "o"))),
    ("attn_norm.weight", "input_layernorm.weight"),
    ("ffn_norm.weight", "post_attention_layernorm.weight"),
    *((f"ffn_{leaf}.weight", f"mlp.{leaf}_proj.weight") for leaf in ("gate", "up", "down")),
    *((f"ffn_{leaf}_shexp.weight", f"mlp.shared_experts.{leaf}_proj.weight") for leaf in ("gate", "up", "down")),
    ("ffn_down_exps.weight", "mlp.experts.down_proj"),
    ("ffn_gate_inp.weight", "mlp.gate.weight"),
    ("exp_probs_b.bias", "mlp.gate.e_score_correction_bias"),
    *(
        (f"hc_{half}_{leaf}.weight", f"{half}_hc.{leaf}")
        for half in ("attn", "ffn")
        for leaf in ("fn", "base", "scale")
    ),
    ("ssm_a", "self_attn.forget_gate.A_log"),
    ("ssm_dt.bias", "self_attn.forget_gate.dt_bias"),
    *((f"ssm_f_{leaf}.weight", f"self_attn.forget_gate.f_{leaf}_proj.weight") for leaf in ("a", "b")),
    *((f"ssm_g_{leaf}.weight", f"self_attn.g_{leaf}_proj.weight") for leaf in ("a", "b")),
    ("ssm_beta.weight", "self_attn.b_proj.weight"),
    ("ssm_norm.weight", "self_attn.o_norm.weight"),
    ("attn_q_a.weight", "self_attn.q_a_proj.weight"),
    ("attn_q_a_norm.weight", "self_attn.q_a_layernorm.weight"),
    ("attn_q_b.weight", "self_attn.q_b_proj.weight"),
    ("attn_kv_a_mqa.weight", "self_attn.kv_a_proj_with_mqa.weight"),
    ("attn_kv_a_norm.weight", "self_attn.kv_a_layernorm.weight"),
    ("indexer.attn_k.weight", "self_attn.indexer.wk.weight"),
    ("indexer.attn_q_b.weight", "self_attn.indexer.wq_b.weight"),
    ("indexer.proj.weight", "self_attn.indexer.weights_proj.weight"),
    ("indexer.k_norm.weight", "self_attn.indexer.k_norm.weight"),
    ("indexer.k_norm.bias", "self_attn.indexer.k_norm.bias"),
    ("indexer_compressor_ape.weight", "self_attn.indexer.index_kpool_compress_ape"),
    ("indexer_compressor_gate.weight", "self_attn.indexer.index_kpool_compress_gate"),
)

#: Where each design that holds Mamba 2 layers keeps them, under a layer, after its own name for the block.
_MAMBA2 = (
    ("ssm_in.weight", "in_proj.weight"),
    ("ssm_conv1d.weight", "conv1d.weight"),
    ("ssm_conv1d.bias", "conv1d.bias"),
    ("ssm_dt.bias", "dt_bias"),
    ("ssm_a", "A_log"),
    ("ssm_d", "D"),
    ("ssm_norm.weight", "norm.weight"),
    ("ssm_out.weight", "out_proj.weight"),
)


def _mamba_under(block):
    return tuple((ours, f"{block}.{theirs}") for ours, theirs in _MAMBA2)


#: Where DeepSeek V4 keeps each tensor, under a layer.
_DEEPSEEK4 = (
    *(
        (f"{kind}.weight", f"{name}.weight")
        for kind, name in (
            ("attn_q_a", "self_attn.q_a_proj"),
            ("attn_q_a_norm", "self_attn.q_a_norm"),
            ("attn_q_b", "self_attn.q_b_proj"),
            ("attn_kv", "self_attn.kv_proj"),
            ("attn_kv_a_norm", "self_attn.kv_norm"),
            ("attn_output_a", "self_attn.o_a_proj"),
            ("attn_output_b", "self_attn.o_b_proj"),
            ("attn_compressor_kv", "self_attn.compressor.kv_proj"),
            ("attn_compressor_gate", "self_attn.compressor.gate_proj"),
            ("attn_compressor_norm", "self_attn.compressor.kv_norm"),
            ("indexer.attn_q_b", "self_attn.compressor.indexer.q_b_proj"),
            ("indexer.proj", "self_attn.compressor.indexer.scorer.weights_proj"),
            ("indexer_compressor_kv", "self_attn.compressor.indexer.kv_proj"),
            ("indexer_compressor_gate", "self_attn.compressor.indexer.gate_proj"),
            ("indexer_compressor_norm", "self_attn.compressor.indexer.kv_norm"),
            ("attn_norm", "input_layernorm"),
            ("ffn_norm", "post_attention_layernorm"),
            ("ffn_gate_inp", "mlp.gate"),
            ("ffn_gate_shexp", "mlp.shared_experts.gate_proj"),
            ("ffn_down_shexp", "mlp.shared_experts.down_proj"),
            ("ffn_up_shexp", "mlp.shared_experts.up_proj"),
        )
    ),
    ("attn_sinks.weight", "self_attn.sinks"),
    ("attn_compressor_ape.weight", "self_attn.compressor.position_bias"),
    ("indexer_compressor_ape.weight", "self_attn.compressor.indexer.position_bias"),
    ("exp_probs_b.bias", "mlp.gate.e_score_correction_bias"),
    ("ffn_gate_tid2eid.weight", "mlp.gate.tid2eid"),
    ("ffn_down_exps.weight", "mlp.experts.down_proj"),
    *(
        (f"hc_{half}_{leaf}.weight", f"{half}_hc.{leaf}")
        for half in ("attn", "ffn")
        for leaf in ("fn", "base", "scale")
    ),
    *((f"output_hc_{leaf}.weight", f"model.hc_head.hc_{leaf}") for leaf in ("fn", "base", "scale")),
)

#: Where Ergo keeps each tensor, under a layer.
_ERGO = (
    *(
        (f"{kind}.weight", f"{name}.weight")
        for kind, name in (
            ("attn_norm", "input_layernorm"),
            ("post_attn_norm", "post_attention_layernorm"),
            ("attn_residual", "attention_residual_gate"),
            ("ffn_norm", "pre_feedforward_layernorm"),
            ("post_ffn_norm", "post_feedforward_layernorm"),
            ("ffn_residual", "feedforward_residual_gate"),
            ("attn_qkv", "self_attn.qkv_proj"),
            ("attn_output", "self_attn.o_proj"),
            ("attn_q_norm", "self_attn.q_norm"),
            ("attn_k_norm", "self_attn.k_norm"),
            ("ffn_up", "mlp.up_proj"),
            ("ffn_down", "mlp.down_proj"),
            ("ffn_gate_inp", "mlp.gate.linear"),
            ("ffn_shexp_norm", "mlp.shared_experts.norm"),
            ("ffn_up_shexp", "mlp.shared_experts.up_proj"),
            ("ffn_down_shexp", "mlp.shared_experts.down_proj"),
            ("ffn_exp_norm", "mlp.experts.post_expert_norm"),
            ("post_attention_norm", "post_attention_layernorm"),
            ("post_ffw_norm", "post_feedforward_layernorm"),
            ("attn_resid_scale", "attention_residual_gate"),
            ("ffn_resid_scale", "feedforward_residual_gate"),
            ("ffn_post_shexp_norm", "mlp.shared_experts.norm"),
            ("ffn_post_exp_norm", "mlp.experts.post_expert_norm"),
        )
    ),
    ("exp_probs_b.weight", "mlp.gate.e_score_correction_bias"),
    ("ffn_up_exps.weight", "mlp.experts.up_proj"),
    ("ffn_down_exps.weight", "mlp.experts.down_proj"),
)

#: Where Hunyuan 4 keeps each tensor, under a layer (a whole name for the last hyper connection).
_HY_V4 = (
    *(
        (f"{kind}.weight", f"{name}.weight")
        for kind, name in (
            ("attn_q_a", "self_attn.q_a_proj"),
            ("attn_q_a_norm", "self_attn.q_a_layernorm"),
            ("attn_q_b", "self_attn.q_b_proj"),
            ("attn_kv_a_mqa", "self_attn.kv_a_proj_with_mqa"),
            ("attn_kv_a_norm", "self_attn.kv_a_layernorm"),
            ("attn_output", "self_attn.o_proj"),
            ("attn_gate", "self_attn.gate_proj"),
            ("indexer.attn_k", "self_attn.indexer.wk"),
            ("indexer.attn_q_b", "self_attn.indexer.wq_b"),
            ("indexer.proj", "self_attn.indexer.weights_proj"),
            ("indexer.k_norm", "self_attn.indexer.k_norm"),
            ("attn_norm", "input_layernorm"),
            ("ffn_norm", "post_attention_layernorm"),
            ("ffn_gate_inp", "mlp.gate"),
            ("ffn_gate", "mlp.gate_proj"),
            ("ffn_up", "mlp.up_proj"),
            ("ffn_down", "mlp.down_proj"),
            ("ffn_gate_shexp", "mlp.shared_experts.gate_proj"),
            ("ffn_up_shexp", "mlp.shared_experts.up_proj"),
            ("ffn_down_shexp", "mlp.shared_experts.down_proj"),
        )
    ),
    ("indexer.k_norm.bias", "self_attn.indexer.k_norm.bias"),
    ("attn_sinks.weight", "self_attn.sinks"),
    ("exp_probs_b.bias", "mlp.gate.e_score_correction_bias"),
    ("ffn_down_exps.weight", "mlp.experts.down_proj"),
    *(
        (f"hc_{half}_{leaf}.weight", f"{half}_hc.{leaf}")
        for half in ("attn", "ffn")
        for leaf in ("fn", "base", "scale")
    ),
    *((f"output_hc_{leaf}.weight", f"model.hc_head.hc_{leaf}") for leaf in ("fn", "base", "scale")),
)

#: Where Step keeps each tensor, under a layer.
_STEP35 = (
    *(
        (f"attn_{ours}.weight", f"self_attn.{theirs}.weight")
        for ours, theirs in (
            ("q", "q_proj"),
            ("k", "k_proj"),
            ("v", "v_proj"),
            ("output", "o_proj"),
            ("gate", "g_proj"),
            ("q_norm", "q_norm"),
            ("k_norm", "k_norm"),
        )
    ),
    ("attn_norm.weight", "input_layernorm.weight"),
    ("ffn_norm.weight", "post_attention_layernorm.weight"),
    *((f"ffn_{leaf}.weight", f"mlp.{leaf}_proj.weight") for leaf in ("gate", "up", "down")),
    *((f"ffn_{leaf}_shexp.weight", f"mlp.shared_experts.{leaf}_proj.weight") for leaf in ("gate", "up", "down")),
    ("ffn_down_exps.weight", "mlp.experts.down_proj"),
    ("ffn_gate_inp.weight", "mlp.gate.weight"),
    ("exp_probs_b.bias", "mlp.gate.e_score_correction_bias"),
)

#: The designs this module rebuilds, by llama.cpp's architecture name. Each entry is what llama.cpp's
#: converter for that design does, read from its source (`conversion/<design>.py`), not inferred.
DESIGNS = {
    # conversion/llama.py: a llama file that records `expert_count` is Mixtral, whose experts are stacked.
    "llama": Design("llama", permute_qk=True, variants=(("expert_count", "mixtral", {"fused_gate_up": True}),)),
    "qwen2": Design("qwen2"),
    "qwen3": Design("qwen3"),
    # conversion/muse_glimmer.py: q and k unpermuted for ggml's interleaved rope, 1.0 added to the four
    # centred layer norms, q_norm and k_norm synthesised from qk_scale_factor. The vision tower goes to a
    # separate mmproj file, so a text GGUF never holds it.
    "muse-glimmer": Design(
        "muse_glimmer",
        text_prefix="model.language_model.",
        permute_qk=True,
        shift=(("layernorm.weight", 1.0),),
        synthesised=("attn_q_norm", "attn_k_norm"),
        absent=("model.vision_tower.", "model.vision_adapter.", "model.vision_projection."),
        text_config="text_config",
    ),
    # The designs below are the ones transformers has a model class for and llama.cpp has a name for, and whose
    # GGUF transformers can't read itself. Each recipe is what conversion/<design>.py does to the Hugging Face
    # tensors, read from llama.cpp's converter and checked against it (`test_gguf_designs.py`), not inferred.
    #
    # conversion/olmo.py: q and k reordered as llama's are. Its norms have no weights, so there is nothing to shift.
    "olmo": Design("olmo", permute_qk=True),
    # conversion/olmo.py: no reorder; q and k are normalised over the whole projection. llama.cpp writes OLMo 2 and
    # OLMo 3 under one name, and only OLMo 3 records a sliding window.
    "olmo2": Design("olmo2", variants=(("attention.sliding_window", "olmo3"),)),
    # conversion/granite.py is llama's converter with four scales in the metadata: q and k reordered.
    "granite": Design("granite", permute_qk=True),
    # conversion/llama.py: ArceeModel and SmolLM3Model are llama's converter, so q and k are reordered.
    "arcee": Design("arcee", permute_qk=True),
    "smollm3": Design("smollm3", permute_qk=True),
    # conversion/mistral3.py: Ministral3Model is llama's converter, so q and k are reordered. The vision tower of a
    # Mistral Small 3.1 goes to a separate mmproj file, so the text model alone is rebuilt, as Ministral 3.
    "mistral3": Design("ministral3", permute_qk=True),
    # conversion/command_r.py: tensors copied as they are; the logit scale and norm epsilon are in the metadata.
    "command-r": Design("cohere"),
    "cohere2": Design("cohere2"),
    # conversion/gemma.py: 1 added to every norm weight, which the unpack takes off again.
    "gemma": Design("gemma", shift=(("norm.weight", 1.0),)),
    # conversion/phi.py: tensors copied as they are; the rotary dimension count is in the metadata.
    "phi2": Design("phi", rotary="partial_rotary_factor"),
    # conversion/gptneox.py: the fused query, key and value tensor is rewritten from head by head to q, k, v.
    "gptneox": Design("gpt_neox", rotary="partial_rotary_factor", qkv_per_head=True),
    # conversion/starcoder.py: tensors copied as they are (the fused attention tensor keeps its layout).
    "starcoder": Design("gpt_bigcode"),
    # conversion/olmo.py (SeedOssModel), exaone.py, ernie.py, hunyuan.py, jais.py: tensors copied as they are.
    "seed_oss": Design("seed_oss"),
    "exaone4": Design("exaone4"),
    "ernie4_5": Design("ernie4_5"),
    "hunyuan-dense": Design("hunyuan_v1_dense"),
    "jais2": Design("jais2"),
    # conversion/glm.py and chatglm.py: tensors copied as they are; half of each head is turned by the rotary.
    "glm4": Design("glm4", rotary="partial_rotary_factor"),
    "chatglm": Design("glm", rotary="partial_rotary_factor"),
    # conversion/olmo.py (OlmoeModel): each expert's weights are stacked into one tensor per kind. transformers keeps
    # the gate and up weights of every expert in one `gate_up_proj` and the down weights in `down_proj`; nothing else
    # is reordered (the queries and keys are normalised, not reordered).
    "olmoe": Design("olmoe", fused_gate_up=True),
    # conversion/glm.py: neox ordered, so no unpermute; the stacked experts are joined as in olmoe.
    "glm4moe": Design("glm4_moe", fused_gate_up=True, rotary="partial_rotary_factor"),
    # conversion/dots1.py, over conversion/qwen.py's Qwen2MoeModel: q and k are written as they are.
    "dots1": Design("dots1", fused_gate_up=True),
    # conversion/granite.py (GraniteMoeModel): input_linear is split in two at the middle, gate then up, which is
    # the order the fused tensor keeps; output_linear is the down tensor. Both are written stacked.
    "granitemoe": Design(
        "granitemoe",
        permute_qk=True,
        fused_gate_up=True,
        renames=(("block_sparse_moe.output_linear", "block_sparse_moe.experts.down_proj"),),
    ),
    # conversion/qwen.py: the text models of Qwen3.5 and Qwen3.6. The vision tower goes to a separate mmproj file, so
    # the text model is what is rebuilt.
    "qwen35": Design(
        "qwen3_5_text", splits=_SHARED_INPUTS, value_order=True, settings=gguf_recipes.qwen35, **_GATED_DELTA
    ),
    "qwen35moe": Design(
        "qwen3_5_moe_text",
        splits=_SHARED_INPUTS,
        value_order=True,
        fused_gate_up=True,
        settings=gguf_recipes.qwen35,
        **_GATED_DELTA,
    ),
    # conversion/qwen.py (Qwen3NextModel): the gate is split off the fused attention input and the heads regrouped.
    "qwen3next": Design(
        "qwen3_next",
        fused_gate_up=True,
        joins=(
            ("attn_qkv", "linear_attn.in_proj_qkvz.weight", 0),
            ("attn_gate", "linear_attn.in_proj_qkvz.weight", 1),
        ),
        settings=gguf_recipes.qwen3next,
        **_GATED_DELTA,
    ),
    # conversion/qwen4exp.py: the Qwen3.5 recipe, plus hyper connections, the sparse attention indexer (its query and
    # key projection split in two) and the n-gram embeddings (its hash constants in the header).
    "qwen4exp": Design(
        "qwen4_exp_text",
        splits=_SHARED_INPUTS + _HYPER_INPUTS,
        joins=(("indexer.q_proj", _INDEXER_QK, 0), ("indexer.k_proj", _INDEXER_QK, 1)),
        shift=(("norm.weight", 1.0), *((f"ple.norm_{n}.weight", 1.0) for n in ("key", "query", "conv"))),
        value_order=True,
        fused_gate_up=True,
        settings=gguf_recipes.qwen4exp,
        **{k: v for k, v in _GATED_DELTA.items() if k != "shift"},
    ),
    # conversion/qwen.py (Qwen3VLTextModel): the text model is Qwen3's with rotary sections; no text only class exists,
    # so the multimodal one is rebuilt without its vision tower.
    "qwen3vl": Design(
        "qwen3_vl",
        text_prefix="model.language_model.",
        text_config="text_config",
        absent=("model.visual.",),
        settings=gguf_recipes.deepstack,
    ),
    "qwen3vlmoe": Design(
        "qwen3_vl_moe",
        text_prefix="model.language_model.",
        text_config="text_config",
        absent=("model.visual.",),
        fused_gate_up=True,
        settings=gguf_recipes.deepstack,
    ),
    # conversion/qwenvl.py: Qwen2-VL and Qwen2.5-VL share one name, and their text models are the same.
    "qwen2vl": Design(
        "qwen2_5_vl",
        alternates=("qwen2_vl",),
        text_prefix="model.language_model.",
        text_config="text_config",
        absent=("model.visual.",),
        settings=gguf_recipes.qwen_vl,
    ),
    # conversion/lfm2.py and lfm3.py: the convolution kernel is squeezed, and each layer's head count says its kind.
    "lfm2moe": Design("lfm2_moe", fused_gate_up=True, settings=gguf_recipes.lfm2moe),
    "lfm3": Design("lfm3", settings=gguf_recipes.lfm3),
    # conversion/gemma.py (Gemma4Model): the norms are copied as they are; per layer embeddings, keys and values shared
    # between layers, and a mixture of experts whose router carries its own scales. transformers reads the dense designs
    # without shared layers itself.
    # conversion/inkling2.py (Inkling2LoopModel): the experts are unpacked from their scales, the relative position bias
    # is transposed, the static convolution is flipped and transposed, and the cross pass queries are split by layer.
    "inkling2_loop": Design(
        "inkling2_loop_text",
        bare=_INKLING2,
        scaled=("ffn_gate_up_exps", "ffn_down_exps"),
        transposed=("relative_position_bias.proj",),
        padded_output=True,
        settings=gguf_recipes.inkling2_loop,
    ),
    # conversion/nemotron.py (NemotronHModel): `-exp(A_log)`, the Mamba norm split into its groups, and every block's
    # weights under its mixer. llama.cpp writes the version with experts under its own name.
    **{
        name: Design(
            "nemotron_h",
            bare=_NEMOTRON_H,
            permute_qk=True,
            negexp=("ssm_a",),
            flattened=("ssm_norm",),
            drop_draft=True,
            settings=gguf_recipes.nemotron_h,
        )
        for name in ("nemotron_h", "nemotron_h_moe")
    },
    # conversion/glm.py (Glm5NextModel): the latent key and value projection is split, the three short convolutions of
    # linear attention are kept apart, `-exp(A_log)`, and the draft block is appended after the model's own.
    "glm5-next": Design(
        "glm5_next",
        text_prefix="model.language_model.",
        text_config="text_config",
        absent=("model.visual.",),
        fused_gate_up=True,
        negexp=("ssm_a",),
        drop_draft=True,
        bare=_GLM5_NEXT,
        joins=(
            *(("ssm_conv1d_" + leaf, "self_attn.conv1d.weight", place) for place, leaf in enumerate("qkv")),
            ("attn_k_b", "self_attn.kv_b_proj.weight", 0),
            ("attn_v_b", "self_attn.kv_b_proj.weight", 1),
        ),
        settings=gguf_recipes.glm5_next,
    ),
    # conversion/deepseek.py (DeepseekV2Model), and glm.py's Glm4MoeLiteModel over it: DeepSeek V2 and V3, the models
    # built like them and GLM 4.7 Flash. The latent key and value projection is split, and the experts are stacked.
    "deepseek2": Design(
        "deepseek_v3",
        alternates=("deepseek_v2", "glm4_moe_lite"),
        unbiased="deepseek_v2",
        fused_gate_up=True,
        drop_draft=True,
        bare=(("exp_probs_b.bias", "mlp.gate.e_score_correction_bias"),),
        joins=(("attn_k_b", "self_attn.kv_b_proj.weight", 0), ("attn_v_b", "self_attn.kv_b_proj.weight", 1)),
        settings=gguf_recipes.deepseek2,
    ),
    # conversion/glm.py (GlmMoeDsaModel): DeepSeek's recipe, plus the sparse attention indexer's own weights.
    "glm-dsa": Design(
        "glm_moe_dsa",
        fused_gate_up=True,
        drop_draft=True,
        bare=(
            ("exp_probs_b.bias", "mlp.gate.e_score_correction_bias"),
            ("indexer.attn_k.weight", "self_attn.indexer.wk.weight"),
            ("indexer.attn_q_b.weight", "self_attn.indexer.wq_b.weight"),
            ("indexer.proj.weight", "self_attn.indexer.weights_proj.weight"),
            ("indexer.k_norm.weight", "self_attn.indexer.k_norm.weight"),
            ("indexer.k_norm.bias", "self_attn.indexer.k_norm.bias"),
        ),
        joins=(("attn_k_b", "self_attn.kv_b_proj.weight", 0), ("attn_v_b", "self_attn.kv_b_proj.weight", 1)),
        settings=gguf_recipes.glm_dsa,
    ),
    # conversion/hunyuan.py (HYV3Model): the experts are stacked; the router and shared experts are renamed.
    "hy_v3": Design(
        "hy_v3",
        fused_gate_up=True,
        drop_draft=True,
        bare=(
            ("exp_probs_b", "mlp.e_score_correction_bias"),
            ("exp_probs_b.bias", "mlp.e_score_correction_bias"),
            ("ffn_gate_inp.weight", "mlp.gate.weight"),
            *(
                (f"ffn_{leaf}_shexp.weight", f"mlp.shared_experts.{leaf}_proj.weight")
                for leaf in ("gate", "up", "down")
            ),
        ),
        settings=gguf_recipes.hy_v3,
    ),
    # conversion/minicpm.py (MiniCPM5MoEModel): the query and gate rows of each head are written as two tensors.
    "minicpm5_moe": Design(
        "minicpm5_moe",
        fused_gate_up=True,
        bare=(("exp_probs_b.bias", "mlp.gate.e_score_correction_bias"),),
        joins=(("attn_q", "self_attn.q_gate_proj.weight", 0), ("attn_gate", "self_attn.q_gate_proj.weight", 1)),
        settings=gguf_recipes.minicpm5_moe,
    ),
    # conversion/falcon_h1.py: attention with q and k as they are, Mamba 2 beside it, scale factors multiplied in.
    "falcon-h1": Design(
        "falcon_h1",
        negexp=("ssm_a",),
        flattened=("ssm_norm",),
        bare=(
            *_mamba_under("mamba"),
            ("ffn_norm", "pre_ff_layernorm.weight"),
            ("ffn_norm.weight", "pre_ff_layernorm.weight"),
        ),
        settings=gguf_recipes.falcon_h1,
    ),
    # conversion/mamba.py (Mamba2Model): `-exp(A_log)` and the norm split into its groups.
    "mamba2": Design(
        "mamba2",
        text_prefix="backbone.",
        negexp=("ssm_a",),
        flattened=("ssm_norm",),
        bare=(
            *_mamba_under("mixer"),
            ("attn_norm.weight", "norm.weight"),
            ("token_embd.weight", "backbone.embeddings.weight"),
            ("output_norm.weight", "backbone.norm_f.weight"),
        ),
        settings=gguf_recipes.mamba2,
    ),
    # conversion/granite.py (GraniteHybridModel): llama's attention or Mamba 2 by layer, then stacked experts beside a
    # shared one whose gate and up weights are written apart.
    "granitehybrid": Design(
        "granitemoehybrid",
        permute_qk=True,
        negexp=("ssm_a",),
        flattened=("ssm_norm",),
        fused_gate_up=True,
        renames=(("block_sparse_moe.output_linear", "block_sparse_moe.experts.down_proj"),),
        bare=(
            *_mamba_under("mamba"),
            *(
                (f"attn_{ours}.weight", f"self_attn.{theirs}_proj.weight")
                for ours, theirs in (("q", "q"), ("k", "k"), ("v", "v"), ("output", "o"))
            ),
            ("attn_norm.weight", "input_layernorm.weight"),
            ("ffn_norm.weight", "post_attention_layernorm.weight"),
            ("ffn_gate_inp.weight", "block_sparse_moe.router.weight"),
            ("ffn_down_shexp.weight", "shared_mlp.output_linear.weight"),
        ),
        joins=(
            ("ffn_gate_shexp", "shared_mlp.input_linear.weight", 0),
            ("ffn_up_shexp", "shared_mlp.input_linear.weight", 1),
        ),
        settings=gguf_recipes.granitehybrid,
    ),
    # conversion/deepseek.py (DeepseekV4Model): the experts are stacked and the hash routing table is kept as whole
    # numbers. Every other tensor is copied.
    "deepseek4": Design(
        "deepseek_v4",
        fused_gate_up=True,
        bare=_DEEPSEEK4,
        integers=("ffn_gate_tid2eid",),
        settings=gguf_recipes.deepseek4,
    ),
    # conversion/ergo.py: each residual gate is folded into the post norm before it, and the experts are transposed.
    # The published GGUF spells the four gate tensors differently from the converter, so both are read.
    "ergo": Design(
        "ergo",
        bare=_ERGO,
        swapped=("ffn_up_exps", "ffn_down_exps"),
        gated_norms=(
            ("post_attention_norm", "attn_resid_scale"),
            ("post_ffw_norm", "ffn_resid_scale"),
            ("post_attn_norm", "attn_residual"),
            ("post_ffn_norm", "ffn_residual"),
        ),
        settings=gguf_recipes.ergo,
    ),
    # conversion/hy_v4.py: the latent key and value projection is split and the fused experts are parted.
    "hy_v4": Design(
        "hy_v4",
        fused_gate_up=True,
        drop_draft=True,
        bare=_HY_V4,
        joins=(("attn_k_b", "self_attn.kv_b_proj.weight", 0), ("attn_v_b", "self_attn.kv_b_proj.weight", 1)),
        settings=gguf_recipes.hy_v4,
    ),
    # conversion/step3.py (Step35Model): 1 added to every norm weight and the experts stacked. The header doesn't
    # hold the rotary scaling's settings, so the original model's config is the only source of the settings.
    "step35": Design(
        "step3p7",
        text_prefix="model.language_model.",
        text_config="text_config",
        absent=("model.vision_model.", "model.vision_downsampler", "model.multi_modal_projector."),
        shift=(("norm.weight", 1.0),),
        fused_gate_up=True,
        drop_draft=True,
        bare=_STEP35,
        original_config="step3p5",
    ),
    "gemma4": Design(
        "gemma4_text",
        fused_gate_up=True,
        bare=(("ffn_gate_inp.scale", "router.scale"), ("ffn_down_exps.scale", "router.per_expert_scale")),
        reused=("attn_k", "attn_v", "attn_k_norm"),
        settings=gguf_recipes.gemma4,
    ),
}

#: GGUF settings every design shares, and the Hugging Face setting each one is.
#: The shared spellings are the model map's own (`modelmap.GGUF_METADATA_SPELLINGS`, the one resolver), less the
#: expert counts a dense rebuild doesn't set; the two the map has no use for are added here.
_COMMON_SETTINGS = {
    **{k: v for k, v in GGUF_METADATA_SPELLINGS.items() if not k.startswith("expert")},
    "attention.key_length": "head_dim",
    "attention.layer_norm_rms_epsilon": "rms_norm_eps",
}

_LAYER_NORM_EPS = {"attention.layer_norm_epsilon": "layer_norm_eps"}
_SLIDING = {"attention.sliding_window": "sliding_window"}
#: The expert keys' GGUF spellings come from the model map (`gguf_suffix`), so no table here repeats them: only the
#: Hugging Face name each design gives them differs.
_COUNT = gguf_suffix("num_local_experts")
_USED = gguf_suffix("num_experts_per_tok")
_FFN = gguf_suffix("moe_intermediate_size")
_EXPERTS = {_COUNT: "num_experts", _USED: "num_experts_per_tok"}
#: The DeepSeek style settings (routed and shared experts, dense blocks first) glm4moe and dots1 write.
_ROUTED_EXPERTS = {
    _COUNT: "n_routed_experts",
    _USED: "num_experts_per_tok",
    _FFN: "moe_intermediate_size",
    "expert_shared_count": "n_shared_experts",
    "leading_dense_block_count": "first_k_dense_replace",
    "expert_weights_scale": "routed_scaling_factor",
    "expert_weights_norm": "norm_topk_prob",
}

_GRANITE = {
    "attention.scale": "attention_multiplier",
    "embedding_scale": "embedding_multiplier",
    "residual_scale": "residual_multiplier",
    "logit_scale": "logits_scaling",
}
_EXPERTS_LOCAL = {_COUNT: "num_local_experts", _USED: "num_experts_per_tok"}

#: Settings particular to one design, by llama.cpp's architecture name.
_DESIGN_SETTINGS = {
    "muse-glimmer": {
        "final_logit_softcapping": "final_logit_softcapping",
        "logit_scale": "output_multiplier",
        "attention.sliding_window": "sliding_window",
    },
    "olmo": {"attention.clamp_kqv": "clip_qkv"},
    "olmo2": _SLIDING,
    "granitemoe": {**_GRANITE, **_EXPERTS_LOCAL},
    "granite": _GRANITE,
    "command-r": {"logit_scale": "logit_scale", **_LAYER_NORM_EPS},
    "cohere2": {"logit_scale": "logit_scale", **_LAYER_NORM_EPS, **_SLIDING},
    "phi2": _LAYER_NORM_EPS,
    "gptneox": {"use_parallel_residual": "use_parallel_residual", **_LAYER_NORM_EPS},
    "starcoder": {"attention.layer_norm_epsilon": "layer_norm_epsilon"},
    "exaone4": _SLIDING,
    "jais2": _LAYER_NORM_EPS,
    "olmoe": _EXPERTS,
    "glm4moe": _ROUTED_EXPERTS,
    "dots1": _ROUTED_EXPERTS,
    "llama": _EXPERTS_LOCAL,
    "granitehybrid": {**_GRANITE, **_EXPERTS_LOCAL},
}


# ----------------------------------------------------------------------------- what kind of file


def _gguf():
    """The `gguf` package, llama.cpp's own vendored one when this install carries it (see `llamagguf`)."""
    from . import llamagguf

    llamagguf.activate()
    import gguf

    return gguf


def _reader(path):
    """gguf-py's reader over the GGUF at `path`, or over every part of it when it is one part of a split model."""
    GGUFReader = _gguf().GGUFReader

    try:
        return gguf_split.open_reader(path, GGUFReader)
    except (ValueError, OSError, IndexError) as exc:
        raise GGUFImportError(
            f"{os.path.basename(path)} isn't a GGUF file this can read ({exc}). It may be damaged or only partly "
            f"downloaded, so download it again."
        ) from exc


def field(reader, key, default=None):
    """The value of one metadata field, decoded, or `default` when the file doesn't record it."""
    item = reader.fields.get(key)
    if item is None:
        return default
    return item.contents()


def quant_type(reader):
    """The file's own quant label (`general.file_type`), such as Q3_K_M, or None when it records none."""
    from . import gguf_io

    value = field(reader, "general.file_type")
    return gguf_io.FILE_TYPES.get(value) if isinstance(value, int) else None


#: Small models that only help another model write faster (speculative decoding), and steering vectors: neither is a
#: model that answers on its own.
DRAFT_ARCHITECTURES = frozenset({"dflash", "eagle3", "gemma4-assistant", "deepseek4-dspark"})
VECTOR_ARCHITECTURES = frozenset({"controlvector"})


def _other_kind(architecture):
    """`draft` or `vector` for a file of one of those designs, else `model`."""
    if architecture in DRAFT_ARCHITECTURES:
        return "draft"
    return "vector" if architecture in VECTOR_ARCHITECTURES else "model"


def kind_of(reader):
    """`model`, `adapter` (a LoRA), `mmproj` (a vision tower on its own), `draft` or `vector` (a steering vector)."""
    declared = str(field(reader, "general.type", "model") or "model").lower()
    architecture = str(field(reader, "general.architecture", "") or "")
    if declared == "adapter" or field(reader, "adapter.type") is not None:
        return "adapter"
    if declared in ("mmproj", "clip-vision") or architecture == "clip":
        return "mmproj"
    # A FastMTP draft is written under its main model's design name, and only its token map (`d2t`) says what it is.
    if any(t.name == "d2t" for t in reader.tensors):
        return "draft"
    return _other_kind(architecture)


def refusal_for_kind(name, kind):
    """The sentence for a GGUF that isn't a whole model, or None when it is one."""
    if kind == "adapter":
        return (
            f"{name} is a LoRA adapter: a small set of changes that goes on top of another model, not a whole model, "
            f"so it can't be measured by itself. Open the model it was made for instead."
        )
    if kind == "mmproj":
        return (
            f"{name} holds only the vision add on of a model (an mmproj file), not the model itself. Measuring reads "
            f"text, so open the model's main GGUF file instead."
        )
    if kind == "draft":
        return (
            f"{name} is a draft model: a small helper that makes another model write faster, not a model that answers "
            f"on its own. Open the main model's GGUF file instead."
        )
    if kind == "vector":
        return (
            f"{name} is a steering vector: a change applied to another model, not a model, so it can't be measured by "
            f"itself. Open the model it was made for instead."
        )
    return None


def _experts_in(architecture, metadata):
    """How many experts the header records for a design a variant turns into a mixture of experts, else 0."""
    design = DESIGNS.get(str(architecture).lower())
    if design is None or not metadata:
        return 0
    for suffix, _model_type, *_changes in design.variants:
        if suffix == "expert_count":
            try:
                return int(metadata.get(f"{architecture}.expert_count") or 0)
            except (TypeError, ValueError):
                return 0
    return 0


def native(architecture, metadata=None):
    """True when transformers reads this design from a GGUF itself, which is preferred.

    `metadata` is the file's header settings. A llama file that records experts is Mixtral, which transformers'
    own llama reader can't rebuild, so it is this module's to unpack.
    """
    from transformers.integrations.ggml import GGUF_CONFIG_MAPPING

    if shares_kv(architecture, (metadata or {}).get(shared_kv_key(architecture))):
        return False
    if _experts_in(architecture, metadata) > 0:
        return False
    name = str(architecture).lower()
    spelled = {"qwen2moe": "qwen2_moe", "qwen3moe": "qwen3_moe", "gpt-oss": "gpt_oss", "minimax-m2": "minimax_m2"}.get(
        name, name
    )
    return spelled in GGUF_CONFIG_MAPPING


#: Designs whose header can say that some layers reuse another layer's keys and values. transformers' GGUF reader
#: ignores that setting, so it builds every layer's own key and value projections, and the reusing layers' weights
#: are not in the file. Loading such a file runs on random numbers (the MedGemma E4B Q4_K_M: 96 weights missing).
#: Only designs checked this way are listed; any other design keeps its answer.
KV_SHARING_DESIGNS = frozenset({"gemma4"})


def shared_kv_key(architecture):
    """The header key that holds how many final layers reuse another layer's keys and values."""
    return f"{architecture}.attention.shared_kv_layers"


def shares_kv(architecture, shared_layers):
    """True when a design in KV_SHARING_DESIGNS says some of its layers reuse keys and values.

    `shared_layers` is the header's value for `shared_kv_key`, or None when the header has no such key. A value
    that is not a whole number counts as sharing: the file cannot be trusted to load under transformers.
    """
    if str(architecture).lower() not in KV_SHARING_DESIGNS or shared_layers is None:
        return False
    if isinstance(shared_layers, bool) or not isinstance(shared_layers, int):
        return True
    return shared_layers > 0


def supported(architecture, metadata=None):
    """Whether a GGUF of this design can be rebuilt, natively or here."""
    return native(architecture, metadata) or str(architecture).lower() in DESIGNS


def unsupported_reason(architecture):
    return (
        f"This GGUF holds a model of the {architecture or 'unnamed'} design, and neither transformers nor this tool "
        f"knows how to rebuild that design as a Hugging Face model, so it can't be measured. Open the model's "
        f"original Hugging Face copy instead, if its publisher shares one."
    )


# ----------------------------------------------------------------------------- names


def _arch_enum(architecture):
    gguf = _gguf()
    for enum, name in gguf.MODEL_ARCH_NAMES.items():
        if name == architecture:
            return enum
    from . import llamagguf

    if llamagguf.source() == "vendored":
        raise GGUFImportError(
            f"llama.cpp, at the version this tool carries, doesn't know the {architecture} design, so its tensor "
            f"names can't be read back. A newer release of this tool may, so check for an update."
        )
    raise GGUFImportError(
        f"this install doesn't carry llama.cpp's gguf-py, and the gguf package that came with it doesn't know the "
        f"{architecture} design, so its tensor names can't be read back. Reinstall this tool from a release, which "
        f"carries gguf-py, then try again."
    )


def inverse_names(architecture, blocks):
    """GGUF base name -> the Hugging Face names llama.cpp maps to it, for this design."""
    gguf = _gguf()

    table = gguf.get_tensor_name_map(_arch_enum(architecture), blocks)
    out = {}
    for hf_name, (_kind, gguf_name) in table.mapping.items():
        out.setdefault(gguf_name, []).append(hf_name.removesuffix(".weight").removesuffix(".bias"))
    return out


def _split(name):
    for suffix in (".weight", ".bias", ".scale"):
        if name.endswith(suffix):
            return name[: -len(suffix)], suffix
    return name, ""


def _kind(gguf_base):
    """`blk.3.attn_q` -> `attn_q`; `token_embd` -> `token_embd`."""
    parts = gguf_base.split(".")
    return ".".join(parts[2:]) if parts[0] == "blk" and len(parts) > 2 else gguf_base


#: Marks the up half of a fused gate and up pair in the mapping, so the two GGUF tensors don't share one name.
UP_HALF = "#up"
_FUSED_KINDS = ("ffn_gate_exps", "ffn_up_exps")


def _fused_name(gguf_name, base, kind, inverse, design, expected):
    """The Hugging Face `gate_up_proj` a stacked gate or up tensor goes into, found from its sibling `down_proj`.

    llama.cpp's name table knows the stacked down tensor's Hugging Face name and not the fused one, so the fused name
    is the down tensor's with `down_proj` swapped for `gate_up_proj`, and it must be a tensor the model holds.
    """
    down = hf_name(base[: -len(kind)] + "ffn_down_exps" + gguf_name[len(base) :], inverse, design, expected)
    fused = down[: -len("down_proj")] + "gate_up_proj" if down.endswith("down_proj") else None
    if fused not in expected:
        raise GGUFImportError(
            f"the GGUF tensor {gguf_name} has no place in the Hugging Face model, so the file isn't the design it "
            f"says it is"
        )
    return fused + (UP_HALF if kind == "ffn_up_exps" else "")


def hf_name(gguf_name, inverse, design, expected):
    """The Hugging Face name for one GGUF tensor, or a `GGUFImportError` when there is none or more than one."""
    base, suffix = _split(gguf_name)
    kind = _kind(base)
    if design.fused_gate_up and kind in _FUSED_KINDS:
        return _fused_name(gguf_name, base, kind, inverse, design, expected)
    found = set()
    for table_name in inverse.get(base, ()):
        candidate = table_name
        for old, new in design.renames:
            candidate = candidate.replace(old, new)
        placed = design.text_prefix + candidate[len("model.") :] if candidate.startswith("model.") else candidate
        tries = (placed + suffix, candidate + suffix)
        # A stacked expert tensor or `A_log` is a bare parameter in the Hugging Face model, with no `.weight`.
        tries += (placed, candidate)
        for name in tries:
            if name in expected:
                found.add(name)
                break
    if len(found) == 1:
        return found.pop()
    if not found:
        raise GGUFImportError(
            f"the GGUF tensor {gguf_name} has no place in the Hugging Face model, so the file "
            f"isn't the design it says it is"
        )
    raise GGUFImportError(f"the GGUF tensor {gguf_name} could be any of {sorted(found)}, so it isn't placed")


# ----------------------------------------------------------------------------- settings


def base_repo(reader):
    """The base model's Hub id, when the GGUF names one (`general.base_model.0.repo_url`), else None."""
    url = field(reader, "general.base_model.0.repo_url")
    if isinstance(url, str) and "huggingface.co/" in url:
        repo = url.split("huggingface.co/", 1)[1].strip("/")
        if repo.count("/") == 1:
            return repo
    org = field(reader, "general.base_model.0.organization")
    name = field(reader, "general.base_model.0.name")
    if isinstance(org, str) and isinstance(name, str) and org and name and " " not in org + name:
        return f"{org}/{name}"
    return None


def fetch_base_config(repo):
    """The base model's config.json from the Hub, as a dict. JSON only: no code is fetched or run."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo, "config.json")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


#: What a YaRN rope scaling records beside its factor, and the Hugging Face `rope_parameters` key each one is.
_YARN_EXTRAS = {
    "rope.scaling.yarn_beta_fast": "beta_fast",
    "rope.scaling.yarn_beta_slow": "beta_slow",
    "rope.scaling.yarn_log_multiplier": "mscale_all_dim",
    "rope.scaling.yarn_attn_factor": "attention_factor",
    "attention.temperature_scale": "llama_4_scaling_beta",
}


def _rope_scaling(reader, architecture):
    """The rope scaling settings the GGUF records, as Hugging Face spells them; {} for none or a kind not read back."""
    kind = field(reader, f"{architecture}.rope.scaling.type")
    factor = field(reader, f"{architecture}.rope.scaling.factor")
    if kind not in ("linear", "yarn") or factor is None:
        return {}
    out = {"rope_type": kind, "factor": float(factor)}
    original = field(reader, f"{architecture}.rope.scaling.original_context_length")
    if original is not None:
        out["original_max_position_embeddings"] = int(original)
    if kind == "yarn":
        for suffix, key in _YARN_EXTRAS.items():
            value = field(reader, f"{architecture}.{suffix}")
            if value is not None:
                out[key] = float(value)
        if "mscale_all_dim" in out:
            # llama.cpp keeps one number for the pair, so the other is the 1.0 such models are trained with.
            out.setdefault("mscale", 1.0)
    return out


def _rotary_fraction(text, reader, architecture):
    """The fraction of a head the rotary embedding turns: `rope.dimension_count` over the head size, or None."""
    turned = field(reader, f"{architecture}.rope.dimension_count")
    head = text.get("head_dim")
    if not head and text.get("hidden_size") and text.get("num_attention_heads"):
        head = int(text["hidden_size"]) // int(text["num_attention_heads"])
    if not turned or not head:
        return None
    return int(turned) / int(head)


def _settings(reader, architecture, design=None):
    """The Hugging Face settings the GGUF records, for the text model."""
    out = {}
    for key, name in {**_COMMON_SETTINGS, **_DESIGN_SETTINGS.get(architecture, {})}.items():
        value = field(reader, f"{architecture}.{key}")
        if value is not None:
            out[name] = value
    theta = field(reader, f"{architecture}.rope.freq_base")
    if theta is not None:
        out["rope_parameters"] = {"rope_theta": float(theta), "rope_type": "default"}
    scaling = _rope_scaling(reader, architecture)
    if scaling:
        out.setdefault("rope_parameters", {}).update(scaling)
    if design is not None and design.rotary:
        fraction = _rotary_fraction(out, reader, architecture)
        if fraction is not None:
            out.setdefault("rope_parameters", {})[design.rotary] = fraction
    pattern = field(reader, f"{architecture}.attention.sliding_window_pattern")
    if isinstance(pattern, list) and pattern:
        out["layer_types"] = ["sliding_attention" if bool(p) else "full_attention" for p in pattern]
    rope_pattern = field(reader, f"{architecture}.attention.rope_pattern")
    if isinstance(rope_pattern, list) and rope_pattern:
        out["no_rope_layers"] = [int(bool(p)) for p in rope_pattern]
    tensors = {t.name: t for t in reader.tensors}
    embed = tensors.get("token_embd.weight")
    if embed is not None:
        out["vocab_size"] = int(max(int(d) for d in embed.shape))
    out["tie_word_embeddings"] = "output.weight" not in tensors
    if "blk.0.attn_q.bias" in tensors and architecture == "llama":
        out["attention_bias"] = True
    for key, name in (
        ("tokenizer.ggml.bos_token_id", "bos_token_id"),
        ("tokenizer.ggml.eos_token_id", "eos_token_id"),
        ("tokenizer.ggml.padding_token_id", "pad_token_id"),
    ):
        value = field(reader, key)
        if value is not None:
            out[name] = int(value)
    return out


def _synthesised_settings(reader, design, architecture):
    """Settings llama.cpp stored as made-up tensors, read back from them (muse-glimmer's qk_scale_factor)."""
    if architecture != "muse-glimmer":
        return {}
    dequantize = _gguf().dequantize

    tensors = {t.name: t for t in reader.tensors}
    q = tensors.get("blk.0.attn_q_norm.weight")
    if q is None:
        raise GGUFImportError(
            "the GGUF has no blk.0.attn_q_norm.weight, which llama.cpp writes for every "
            "muse-glimmer model, so the file isn't one"
        )
    values = dequantize(q.data, q.tensor_type).reshape(-1)
    return {"qk_scale_factor": round(float(values.mean()), 6)}


def _variant(reader, architecture, design):
    """`design`, with the model type its `variants` pick for this file: the first metadata key the file records."""
    if design.unbiased and not any(t.name.endswith(".exp_probs_b.bias") for t in reader.tensors):
        return dataclasses.replace(design, model_type=design.unbiased)
    for suffix, model_type, *changes in design.variants:
        if field(reader, f"{architecture}.{suffix}") is not None:
            return dataclasses.replace(design, model_type=model_type, **(changes[0] if changes else {}))
    return design


#: Settings a config only needs when its tensors say so: the setting, and the tensor whose presence turns it on.
_PRESENCE = (
    ("attention_bias", ("blk.0.attn_q.bias", "blk.0.attn_qkv.bias")),
    ("mlp_bias", ("blk.0.ffn_up.bias",)),
    ("use_qk_norm", ("blk.0.attn_q_norm.weight",)),
)


def _presence_settings(reader, config_class, design):
    """Booleans the tensors answer: whether the model has attention or MLP biases, or normalises queries and keys.

    Only settings the config class has are set, so a design that has no such switch is never given one. The default
    each class carries is for one model of the family, so the file's own tensors decide.
    """
    try:
        probe = config_class()
        probe = probe.get_text_config() if design.text_config else probe
    except (TypeError, ValueError):
        return {}
    names = {t.name for t in reader.tensors}
    return {setting: any(t in names for t in tensors) for setting, tensors in _PRESENCE if hasattr(probe, setting)}


def build_config(reader, architecture, design, base=None):
    """`(config, notes)`: the transformers config for the rebuilt model.

    The GGUF's own settings win over the base model's config.json wherever both say something, because
    the weights are the GGUF's; each difference is noted.
    """
    import transformers

    notes = []
    design = _variant(reader, architecture, design)
    if design.original_config:
        base = _original_config(base, design, architecture)
    try:
        config_class = transformers.CONFIG_MAPPING[design.model_type]
    except KeyError as exc:
        raise GGUFImportError(f"this transformers has no {design.model_type} model; update transformers") from exc
    text = _settings(reader, architecture, design)
    if design.settings:
        header = {t.name: t for t in reader.tensors}
        try:
            design.settings(text, lambda suffix: field(reader, f"{architecture}.{suffix}"), header)
        except ValueError as exc:
            raise GGUFImportError(f"this {architecture} GGUF can't be rebuilt: {exc}") from exc
    text.update(_synthesised_settings(reader, design, architecture))
    text.update(_presence_settings(reader, config_class, design))
    if design.original_config:
        text = {"tie_word_embeddings": text["tie_word_embeddings"]}
    if base is not None:
        inner = base.get("text_config") or {}
        if not design.text_config and inner.get("model_type") == design.model_type:
            base = inner
        elif base.get("model_type") in design.alternates:
            design = dataclasses.replace(design, model_type=base["model_type"])
            config_class = transformers.CONFIG_MAPPING[design.model_type]
    if base is not None and base.get("model_type") != design.model_type:
        notes.append(
            f"the base model's config is for {base.get('model_type')!r}, not {design.model_type!r}, so it wasn't used"
        )
        base = None
    whole = json.loads(json.dumps(base)) if base else {"model_type": design.model_type}
    target = whole.setdefault(design.text_config, {}) if design.text_config else whole
    for key, value in text.items():
        if key in target and target[key] != value and key != "layer_types":
            notes.append(f"{key} is {value!r} in the GGUF and {target[key]!r} in the base config; the GGUF's is used")
        target[key] = value
    if design.text_config:
        whole["tie_word_embeddings"] = text["tie_word_embeddings"]
        target.setdefault("model_type", f"{design.model_type}_text")
    whole.pop("architectures", None)
    # `auto_map` names code in the model's repository, which transformers would offer to run.
    for part in (whole, target):
        part.pop("auto_map", None)
    whole.pop("quantization_config", None)
    try:
        config = config_class.from_dict(whole)
    except (TypeError, ValueError) as exc:
        raise GGUFImportError(
            f"the settings in the GGUF don't make a valid {design.model_type} config ({exc})"
        ) from exc
    return config, notes


def _original_config(base, design, architecture):
    """The original model's own config, with a text only one set under `text_config`, or a refusal without it."""
    if base and base.get("model_type") == design.original_config:
        return {"model_type": design.model_type, "text_config": base}
    if base and base.get("model_type") == design.model_type:
        return base
    raise GGUFImportError(
        f"this {architecture} GGUF leaves out settings the model needs, so it can only be unpacked with the original "
        f"model's config.json. Put that file in the same folder as the GGUF and try again."
    )


def meta_model(config):
    """The Hugging Face model for `config`, built on the meta device (no numbers, no memory)."""
    import torch
    import transformers

    errors = []
    for auto in (transformers.AutoModelForCausalLM, transformers.AutoModelForImageTextToText):
        try:
            with torch.device("meta"):
                return auto.from_config(config)
        except (ValueError, KeyError) as exc:
            errors.append(str(exc).splitlines()[0])
    raise GGUFImportError(f"the {config.model_type} design isn't a text model this can rebuild ({errors[-1]})")


def _expected(model):
    expected, seen = {}, set()
    for name, tensor in model.state_dict(keep_vars=True).items():
        # A tied weight is one tensor under two names; it is stored once, under its first.
        if id(tensor) in seen:
            continue
        seen.add(id(tensor))
        expected[name] = tuple(tensor.shape)
    return expected


# ----------------------------------------------------------------------------- the plan


def _unpackable(type_names):
    quants = _gguf().quants

    traits = getattr(quants, "_type_traits", None)
    if traits is None:
        return []
    known = {t.name for t in traits}
    return sorted(n for n in set(type_names) if n not in FULL_TYPES and n not in known)


def plan(path, *, base_config=None, fetch=fetch_base_config, local_config=None):
    """Read the GGUF's header and work out the Hugging Face model it becomes, without reading any numbers.

    `base_config` is a config dict to start from; when None, `local_config` (a config.json beside the
    GGUF) is tried, then the base model the GGUF names, read with `fetch`. A base config that can't be
    read is noted, never fatal: the GGUF's own settings make a whole config.
    """
    path = str(path)
    name = os.path.basename(path)
    reader = _reader(path)
    refusal = refusal_for_kind(name, kind_of(reader))
    if refusal:
        raise GGUFImportError(refusal)
    architecture = str(field(reader, "general.architecture", "") or "")
    design = DESIGNS.get(architecture.lower())
    if design is None:
        raise GGUFImportError(unsupported_reason(architecture))
    design = _variant(reader, architecture, design)
    types = [t.tensor_type.name for t in reader.tensors if _kind(_split(t.name)[0]) not in design.integers]
    missing = _unpackable(types)
    if missing and set(missing) <= INTEGER_TYPES:
        raise GGUFImportError(
            f"{name} keeps weights packed into tables of whole numbers, a custom layout that only the tool which made "
            f"the file can read. Use a GGUF of the same model at a standard quant type."
        )
    if missing:
        raise GGUFImportError(
            f"the gguf reader this tool carries can't unpack the {', '.join(missing)} quant type, so "
            f"this file can't be read. Use a GGUF of the same model at another quant type, or check for a newer "
            f"release of this tool."
        )
    notes = []
    parts = getattr(reader, "paths", None)
    if parts:
        notes.append(f"read across {len(parts)} parts, {os.path.basename(parts[0])} to {os.path.basename(parts[-1])}")
    repo = base_repo(reader)
    if base_config is None and local_config is not None and os.path.isfile(local_config):
        try:
            with open(local_config, encoding="utf-8") as fh:
                base_config = json.load(fh)
        except (OSError, ValueError) as exc:
            notes.append(f"the config.json beside the GGUF couldn't be read ({exc})")
    if base_config is None and repo and fetch is not None:
        try:
            base_config = fetch(repo)
        except Exception as exc:
            notes.append(
                f"the base model's config ({repo}) couldn't be read ({type(exc).__name__}: {exc}); the "
                f"GGUF's own settings were used"
            )
    config, more = build_config(reader, architecture, design, base_config)
    notes += more
    model = meta_model(config)
    expected = _expected(model)
    absent = unpackers.check_absent(design.absent)
    blocks = int(field(reader, f"{architecture}.block_count", 0) or 0)
    inverse = inverse_names(architecture, blocks)
    kept = int(config.get_text_config().num_hidden_layers) if design.drop_draft else blocks
    generated = _ple_buffers(reader, architecture, config, design)
    mapping, dropped = {}, []
    shared_layers = int(getattr(config.get_text_config(), "num_kv_shared_layers", 0) or 0)
    for tensor in reader.tensors:
        base, _suffix = _split(tensor.name)
        kind = _kind(base)
        folded = _suffix == ".scale" and kind in design.scaled
        if kind in design.synthesised or kind in DERIVED or _layer(tensor.name) >= kept or folded:
            dropped.append(tensor.name)
            continue
        try:
            mapping[tensor.name] = _place(tensor.name, inverse, design, config, expected)
        except GGUFImportError:
            if kind not in design.reused or _layer(tensor.name) < kept - shared_layers:
                raise
            dropped.append(tensor.name)
    targets = []
    for names in mapping.values():
        targets += list(names) if isinstance(names, tuple) else [names]
    twice = sorted({t for t in targets if targets.count(t) > 1})
    if twice:
        raise GGUFImportError(f"{twice[0]} is held twice in the GGUF, so the file isn't one model")
    _check_sizes(reader, mapping, design, expected)
    needed = {k for k in expected if not k.startswith(absent)}
    left = sorted(needed - {t.split("#")[0] for t in targets} - set(generated))
    if left:
        more_words = f" and {len(left) - 5} more" if len(left) > 5 else ""
        raise GGUFImportError("the GGUF doesn't hold every tensor the model needs: " + ", ".join(left[:5]) + more_words)
    counts = [_count(tensor.shape) for tensor in reader.tensors]
    # A fused or joined weight holds its first part until the rest arrive, so the joined tensor is the largest.
    largest = max([_count(expected[t.split("#")[0]]) for t in targets] + [0])
    squeezed = sorted({t for t in types if t not in FULL_TYPES})
    return Plan(
        path=path,
        format="gguf",
        quant=quant_type(reader),
        squeezed=squeezed,
        config=config,
        model_class=type(model).__name__,
        expected=expected,
        absent=absent,
        weights=sum(counts),
        largest=largest,
        notes=notes,
        base_model=repo,
        detail=Detail(
            architecture=architecture, design=design, mapping=mapping, dropped=sorted(dropped), generated=generated
        ),
    )


def _check_sizes(reader, mapping, design, expected):
    """Each GGUF tensor holds as many numbers as what it becomes, so a wrong file is refused before any is read."""
    for tensor in reader.tensors:
        names = mapping.get(tensor.name)
        if names is None:
            continue
        if isinstance(names, tuple):
            want = sum(_count(expected[n]) for n in names)
        elif "#" in names and not names.endswith(UP_HALF):
            continue
        else:
            gate_up = design.fused_gate_up and _kind(_split(tensor.name)[0]) in _FUSED_KINDS
            want = _count(expected[names.removesuffix(UP_HALF)])
            want = want // 2 if gate_up else want
        padded = design.padded_output and names == "lm_head.weight" and _count(tensor.shape) > want
        if _count(tensor.shape) != want and not padded:
            what = ", ".join(names) if isinstance(names, tuple) else names
            raise GGUFImportError(
                f"the GGUF tensor {tensor.name} holds {_count(tensor.shape)} numbers, and {what} needs {want}, so the "
                f"file isn't the design it says it is"
            )


def _layer(name):
    """The decoder layer a GGUF tensor name sits in, or -1 for a tensor outside the layers."""
    parts = name.split(".")
    return int(parts[1]) if parts[0] == "blk" and len(parts) > 2 and parts[1].isdigit() else -1


def _place(gguf_name, inverse, design, config, expected):
    """Where one GGUF tensor goes.

    A Hugging Face name, `name#part` for one part of a joined weight, or a tuple of names for a tensor llama.cpp
    concatenated.
    """
    base, _suffix = _split(gguf_name)
    kind, layer = _kind(base), _layer(gguf_name)
    under = f"{design.text_prefix}layers.{layer}."
    for ours, name in design.bare:
        whole = under + name if layer >= 0 else name
        if gguf_name == (f"blk.{layer}.{ours}" if layer >= 0 else ours) and whole in expected:
            return whole
    if kind == "loop_msg_query" and _MESSAGES in expected:
        return f"{_MESSAGES}#{layer}"
    for merged, names in design.splits:
        if kind == merged:
            found = tuple(under + name for name in names)
            if any(name not in expected for name in found):
                raise GGUFImportError(f"the GGUF tensor {gguf_name} has no place in the Hugging Face model")
            return found
    for part, name, place in design.joins:
        if kind == part and under + name in expected:
            return f"{under}{name}#{place}"
    if gguf_name == "per_layer_token_embd.weight":
        layers = getattr(config.get_text_config(), "ple_layer_ids", None) or []
        name = f"{design.text_prefix}layers.{(layers or [0])[0] - 1}.ple.ple_embedding.ngram_embedding.weight"
        if len(layers) == 1 and name in expected:
            return name
    return hf_name(gguf_name, inverse, design, expected)


def _ple_buffers(reader, architecture, config, design):
    """Qwen4's n-gram hash constants, which llama.cpp keeps in the header: Hugging Face name -> the numbers."""
    text = config.get_text_config()
    out = {}
    for layer in getattr(text, "ple_layer_ids", None) or []:
        for buffer, key in gguf_recipes.PLE_BUFFERS:
            value = field(reader, f"{architecture}.{key}")
            if value is None:
                raise GGUFImportError(f"the GGUF has no {architecture}.{key}, which its n-gram table needs")
            out[f"{design.text_prefix}layers.{layer - 1}.ple.ple_embedding.{buffer}"] = [int(v) for v in value]
    return out


def _count(shape):
    n = 1
    for d in shape:
        n *= int(d)
    return n


# ----------------------------------------------------------------------------- the numbers


def unpermute(tensor, heads):
    """Undo llama.cpp's rotary reorder of a query or key weight (or bias): interleaved back to rotate-half."""
    rows = tensor.shape[0]
    if heads <= 0 or rows % (heads * 2):
        raise GGUFImportError(f"a query or key tensor of {rows} rows can't be split into {heads} heads")
    rest = tuple(tensor.shape[1:])
    return tensor.reshape(heads, rows // heads // 2, 2, *rest).transpose(1, 2).reshape(rows, *rest)


def _heads(config):
    text = config.get_text_config()
    heads = int(text.num_attention_heads)
    return heads, int(getattr(text, "num_key_value_heads", None) or heads)


def _check_synthesised(kind, values, config):
    """Each made-up tensor must hold what its setting says, or the file isn't what it claims."""
    import torch

    text = config.get_text_config()
    want = float(getattr(text, "qk_scale_factor", 1.0)) if kind == "attn_q_norm" else 1.0
    if not torch.allclose(values.float(), torch.full_like(values.float(), want), rtol=1e-3, atol=1e-3):
        raise GGUFImportError(
            f"the GGUF's {kind} isn't the constant {want} llama.cpp writes, so it holds an edit this rebuild would lose"
        )


#: How many numbers are unpacked at once. A large tensor is unpacked a slice of rows at a time into its bf16 home,
#: so the 32 bit form of a 1.3 billion number embedding is never held whole.
CHUNK_NUMBERS = 32 * 1024 * 1024


def _unpack(item, dtype, shift=0.0):
    """One GGUF tensor as a `dtype` torch tensor, unpacked a slice of rows at a time; `shift` is taken off in 32 bit."""
    import numpy as np
    import torch

    gguf = _gguf()
    dequantize, quant_shape_from_byte_shape = gguf.dequantize, gguf.quants.quant_shape_from_byte_shape

    raw = item.data
    qtype = item.tensor_type
    if qtype.name in FULL_TYPES:
        shape = tuple(int(d) for d in raw.shape)
    else:
        shape = tuple(int(d) for d in quant_shape_from_byte_shape(raw.shape, qtype))
    cols = shape[-1] if shape else 1
    rows = raw.reshape(-1, raw.shape[-1]) if raw.ndim > 1 else raw.reshape(1, -1)
    out = torch.empty(shape, dtype=dtype)
    view = out.view(-1, cols)
    step = max(1, CHUNK_NUMBERS // max(cols, 1))
    for start in range(0, rows.shape[0], step):
        try:
            values = dequantize(rows[start : start + step], qtype)
        except NotImplementedError as exc:
            raise GGUFImportError(
                f"{item.name} is stored as {qtype.name}, which the gguf reader this tool carries can't unpack"
            ) from exc
        chunk = torch.from_numpy(np.array(values, dtype=np.float32, copy=True)).reshape(-1, cols)
        if shift:
            chunk -= shift
        view[start : start + chunk.shape[0]] = chunk.to(dtype)
    return out


def _whole_numbers(item):
    """A tensor of whole numbers, such as a routing table, as the 64 bit integers the model keeps."""
    import numpy as np
    import torch

    return torch.from_numpy(np.array(item.data, dtype=np.int64, copy=True))


def _squeeze_leading(tensor, want):
    """Drop the leading size 1 dimensions some GGUF writers pad a shape with, as in [1, 1, rows, cols]."""
    extra = tensor.dim() - len(want)
    if extra > 0 and all(d == 1 for d in tensor.shape[:extra]):
        return tensor.reshape(tensor.shape[extra:])
    return tensor


def _per_head_qkv(tensor, heads):
    """Put a fused query, key and value tensor back in the interleaved order Hugging Face keeps it in.

    llama.cpp's converter turns `[head, (q, k, v), size]` into all the queries, then all the keys, then all the
    values; this is the way back, for a weight or a bias.
    """
    rows = tensor.shape[0]
    if heads <= 0 or rows % (heads * 3):
        raise GGUFImportError(f"a fused query, key and value tensor of {rows} rows can't be split over {heads} heads")
    rest = tuple(tensor.shape[1:])
    return tensor.reshape(3, heads, rows // heads // 3, *rest).transpose(0, 1).reshape(rows, *rest)


def tensors(found, *, dtype=None, reader=None):
    """Yield `(hf_name, tensor)` for every weight, unpacked, undone and cast to `dtype` (bf16), one at a time."""
    import torch

    dtype = dtype or torch.bfloat16
    reader = reader or _reader(found.path)
    detail = found.detail
    design = detail.design
    heads, kv_heads = _heads(found.config) if design.permute_qk or design.qkv_per_head else (0, 0)
    halves = {}

    def finish(name, tensor, kind):
        if design.permute_qk and kind in ("attn_q", "attn_k"):
            tensor = unpermute(tensor, heads if kind == "attn_q" else kv_heads)
        if design.qkv_per_head and kind == "attn_qkv":
            tensor = _per_head_qkv(tensor, heads)
        if design.value_order:
            tensor = gguf_recipes.undo_value_order(name, tensor, found.config)
        want = found.expected[name]
        if tuple(tensor.shape) != want:
            raise GGUFImportError(f"{name} came out as {list(tensor.shape)}, and the model needs {list(want)}")
        return name, tensor

    kept, messages = set(detail.mapping), {}
    scales = {t.name: t for t in reader.tensors if t.name.endswith(".scale") and t.name not in kept}
    gates = {}
    for item in reader.tensors:
        base, _suffix = _split(item.name)
        kind = _kind(base)
        if kind in design.synthesised:
            _check_synthesised(kind, _unpack(item, torch.float32), found.config)
            continue
        if item.name not in kept:
            continue
        name = detail.mapping[item.name]
        if isinstance(name, tuple):
            whole = _unpack(item, dtype)
            rows = [found.expected[part][0] for part in name]
            if sum(rows) != whole.shape[0]:
                raise GGUFImportError(f"{item.name} has {whole.shape[0]} rows, and the model needs {sum(rows)}")
            for part, piece in zip(name, whole.split(rows), strict=True):
                yield finish(part, piece.contiguous(), kind)
            continue
        if name.startswith(_MESSAGES + "#"):
            messages[int(name.split("#")[1])] = _unpack(item, dtype)
            continue
        target = name.split("#")[0]
        if kind in design.integers:
            yield finish(target, _whole_numbers(item), kind)
            continue
        if any(kind in pair for pair in design.gated_norms):
            gates[item.name] = (name, _unpack(item, torch.float32))
            continue
        if kind in design.negexp:
            tensor = torch.log(-_unpack(item, torch.float32)).to(dtype)
        else:
            shift = sum(amount for suffix, amount in design.shift if target.endswith(suffix))
            if target.endswith(design.unshifted or ("\0",)):
                shift = 0.0
            tensor = _unpack(item, dtype, shift)
        tensor = _squeeze_leading(tensor, found.expected[target])
        scale = scales.get(f"{base}.scale") if kind in design.scaled else None
        if scale is not None:
            factors = _unpack(scale, torch.float32).reshape(-1, 1, 1)
            tensor = (tensor.float() * factors).to(dtype)
        if kind in design.swapped:
            tensor = tensor.transpose(1, 2).contiguous()
        if kind in design.flattened:
            tensor = tensor.reshape(found.expected[target])
        if target.endswith(design.transposed or ("\0",)):
            tensor = tensor.T.contiguous()
        if target.endswith(".sconv.static_weight"):
            tensor = tensor.T.flip(0).contiguous()
        if design.padded_output and target == "lm_head.weight":
            tensor = tensor[: found.expected[target][0]].contiguous()
        if design.fused_gate_up and kind in _FUSED_KINDS:
            place = 1 if name.endswith(UP_HALF) else 0
        elif "#" in name:
            place = int(name.split("#")[1])
        else:
            if _narrow(tensor.shape) == _narrow(found.expected[target]):
                tensor = tensor.reshape(found.expected[target])
            yield finish(target, tensor, kind)
            continue
        pair = halves.setdefault(target, {})
        pair[place] = tensor
        if len(pair) < (sum(target.endswith(whole) for _, whole, _ in design.joins) or 2):
            continue
        del halves[target]
        if target.endswith("in_proj_qkvz.weight"):
            joined = gguf_recipes.interleave_qkvz(pair[0], pair[1], found.config)
        elif target.endswith(".q_gate_proj.weight"):
            joined = gguf_recipes.interleave_gate(pair[0], pair[1], found.config)
        elif target.endswith(".kv_b_proj.weight"):
            joined = gguf_recipes.merge_mla_b(pair[0], pair[1])
        elif design.fused_gate_up and kind in _FUSED_KINDS:
            joined = torch.cat([pair[0], pair[1]], dim=1)
        else:
            joined = torch.cat([pair[i] for i in range(len(pair))], dim=0)
        yield finish(target, joined, kind)
    if halves:
        raise GGUFImportError(
            f"the GGUF holds only part of the weights that make up {', '.join(sorted(halves))}, so it isn't "
            f"one model"
        )
    for norm_kind, scale_kind in design.gated_norms:
        for full, (name, values) in gates.items():
            base, suffix = _split(full)
            if _kind(base) != norm_kind:
                continue
            gate_name, merged = gates[f"{base[: -len(norm_kind)]}{scale_kind}{suffix}"]
            try:
                norm, weight = gguf_recipes.split_residual_gate(values, merged)
            except ValueError as exc:
                raise GGUFImportError(f"{full} can't be unpacked: {exc}") from exc
            yield finish(name, norm.to(dtype), norm_kind)
            yield finish(gate_name, weight.to(dtype), scale_kind)
    if messages:
        stacked = gguf_recipes.stack_messages([messages[i] for i in sorted(messages)])
        yield finish(_MESSAGES, stacked, "")
    for name, values in detail.generated.items():
        yield finish(name, torch.tensor(values, dtype=torch.int64), "")


def _narrow(shape):
    return [int(d) for d in shape if int(d) != 1]


# ----------------------------------------------------------------------------- the folder


def _write_tokeniser(found, folder, beside):
    """Rebuild the tokeniser from the GGUF, else copy the one beside it. Returns None, or why neither worked."""
    try:
        from transformers import PreTrainedTokenizerFast
        from transformers.integrations.gguf import convert_gguf_tokenizer, get_gguf_tokenizer

        architecture, tokenizer_dict, extra = get_gguf_tokenizer(found.path)
        fast, more = convert_gguf_tokenizer(architecture, tokenizer_dict)
        tokeniser = PreTrainedTokenizerFast(tokenizer_object=fast, **{**extra, **more})
        tokeniser.save_pretrained(folder)
    except Exception as exc:  # a model without a tokeniser is still a model; said in the record
        why = f"{type(exc).__name__}: {str(exc)[:200]}"
    else:
        return None
    if beside and os.path.isfile(os.path.join(beside, "tokenizer.json")):
        for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja"):
            source = os.path.join(beside, name)
            if os.path.isfile(source):
                shutil.copyfile(source, os.path.join(folder, name))
        return None
    return f"its tokeniser couldn't be rebuilt from the GGUF ({why}), and none sits beside it"


def _chat_template(reader):
    value = field(reader, "tokenizer.chat_template")
    return value if isinstance(value, str) and value.strip() else None


def extras(found, folder, beside=None):
    """Write the tokeniser and chat template beside the weights. Returns None, or why the tokeniser couldn't be."""
    why = _write_tokeniser(found, folder, beside)
    template = _chat_template(_reader(found.path))
    if template and not os.path.isfile(os.path.join(folder, "chat_template.jinja")):
        with open(os.path.join(folder, "chat_template.jinja"), "w", encoding="utf-8") as fh:
            fh.write(template)
    return why


def gguf_files(folder):
    """The model GGUFs directly in `folder`, sorted, leaving out LoRA adapters and vision towers (mmproj)."""
    try:
        names = sorted(os.listdir(folder))
    except OSError:
        return []
    out = []
    for name in names:
        path = os.path.join(folder, name)
        if name.lower().endswith(".gguf") and os.path.isfile(path) and header_kind(path) == "model":
            out.append(name)
    return out


def header_kind(path):
    """The kind of one GGUF as `kind_of` gives it, from its header alone; `model` when the header can't say."""
    from . import gguf_io

    try:
        metadata = gguf_io.read_header(path)["metadata"]
    except (gguf_io.GGUFError, OSError, ValueError, KeyError):
        return "model"
    declared = str(metadata.get("general.type") or "model").lower()
    if declared == "adapter" or "adapter.type" in metadata:
        return "adapter"
    if declared in ("mmproj", "clip-vision") or metadata.get("general.architecture") == "clip":
        return "mmproj"
    return _other_kind(str(metadata.get("general.architecture") or ""))


def find(folder):
    """The GGUF in `folder` an unpack reads: the first model file by name, or None."""
    names = gguf_files(folder)
    return os.path.join(str(folder), names[0]) if names else None


def plan_folder(path, **options):
    """`plan`, reading a config.json beside the GGUF as the base config when one is there."""
    options.setdefault("local_config", os.path.join(os.path.dirname(str(path)), "config.json"))
    return plan(path, **options)


def convert(path, folder, *, found=None, beside=None, progress=None, memory=None, free=None, fetch=fetch_base_config):
    """Unpack the GGUF at `path` into a new bf16 folder. See `unpackers.unpack`."""
    return unpackers.unpack(
        UNPACKER, path, folder, found=found, beside=beside, progress=progress, memory=memory, free=free, fetch=fetch
    )


UNPACKER = unpackers.register(
    unpackers.Unpacker(name="gguf", find=find, plan=plan_folder, tensors=tensors, extras=extras)
)
