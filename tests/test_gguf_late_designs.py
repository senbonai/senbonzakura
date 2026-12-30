# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Round trips for the designs that arrived with transformers 5.27.

Each takes a tiny random model, writes it as llama.cpp's converter for that design does, unpacks the GGUF and
compares the weights and the output with the model it came from.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch
import transformers
from safetensors.torch import load_file
from test_gguf_designs import _llama_cpp_converter, _on_disk, _tiny_model

from senbonzakura import gguf_import as G
from senbonzakura import llamagguf

llamagguf.activate()

import gguf  # noqa: E402
from gguf.constants import LlamaFileType  # noqa: E402

IDS = torch.tensor([[1, 5, 7, 9, 11, 3, 2, 8, 4, 6, 10, 12]])
TEXT = dict(
    vocab_size=64,
    hidden_size=32,
    num_attention_heads=4,
    head_dim=8,
    max_position_embeddings=128,
    pad_token_id=0,
    bos_token_id=1,
    eos_token_id=2,
)


@pytest.fixture(scope="module", autouse=True)
def _the_converter_is_fetched():
    if llamagguf.vendored_path() is None:
        reason = "llama.cpp is not vendored here; fetch it with tools/packaging/vendor_llama.py --skip-binaries"
        if os.environ.get("CI"):
            pytest.fail(reason, pytrace=False)
        pytest.skip(reason)


def _bare_converter(name, config, **attributes):
    """The converter class with what its constructor would have worked out, and no model folder."""
    real = _llama_cpp_converter(name)
    cls = type("Tiny", (real,), {"model_arch": real.model_arch, "no_mtp": True, "mtp_only": False})
    me = object.__new__(cls)
    me.hparams = {**config.to_dict(), **attributes.pop("hparams", {})}
    me.block_count = config.num_hidden_layers
    me.tensor_map = gguf.get_tensor_name_map(cls.model_arch, me.block_count)
    me.is_mistral_format = False
    me.fuse_gate_up_exps, me.fuse_qkv, me.rope_parameters = False, False, {}
    me._experts_cache, me._merge_parts, me._fp8_e4m3_preserved, me._unfusable_gate_up_layers = {}, {}, set(), set()
    me.hadamard_folded_names = set()
    me.__dict__.update(attributes)
    return me


def _modified(me, source):
    """`modify_tensors` over every tensor of `source`, as `{gguf name: array}`."""
    me.model_tensors = {name: (lambda v=value: v) for name, value in source.items()}
    out = {}
    for name, value in source.items():
        kept = type(me).filter_tensors((name, lambda value=value: value))
        if kept is None:
            continue
        parts = kept[0].split(".")
        bid = next((int(p) for p in parts if p.isdigit()), None)
        data = value if value.dtype == torch.int64 else value.float().clone()
        for made, tensor in me.modify_tensors(data, kept[0], bid):
            out[made] = tensor.float().numpy()
    return out


def _write(path, arch, config, meta, tensors):
    w = gguf.GGUFWriter(str(path), arch)
    w.add_block_count(config.num_hidden_layers)
    w.add_context_length(config.max_position_embeddings)
    w.add_embedding_length(config.hidden_size)
    w.add_head_count(config.to_dict()["num_attention_heads"])
    w.add_pad_token_id(0)
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_file_type(LlamaFileType.ALL_F32)
    meta(w, config)
    for name, array in tensors.items():
        kind = np.int32 if array.dtype == np.int32 else np.float32
        w.add_tensor(name, np.ascontiguousarray(array, dtype=kind))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _round_trip(tmp_path, arch, config, meta, tensors, model, base=None):
    path = tmp_path / "tiny.gguf"
    _write(path, arch, config, meta, tensors)
    found = G.plan(str(path), base_config=base, fetch=None)
    out = tmp_path / "out"
    record = G.convert(str(path), str(out), found=found)
    loaded, info = transformers.AutoModelForCausalLM.from_pretrained(
        str(out), dtype=torch.float32, output_loading_info=True
    )
    assert not info["unexpected_keys"] and not info["missing_keys"], info
    weights = {}
    for shard in sorted(out.glob("model-*.safetensors")):
        weights.update(load_file(str(shard)))
    for key, value in model.state_dict().items():
        assert tuple(weights[key].shape) == tuple(value.shape), key
        assert torch.allclose(weights[key].float(), value.float(), rtol=1e-2, atol=1e-6), f"{key} did not come back"
    model.float()
    with torch.no_grad():
        ours, theirs = loaded(input_ids=IDS).logits.float(), model(input_ids=IDS).logits.float()
    assert torch.allclose(ours, theirs, atol=1e-3), (ours - theirs).abs().max().item()
    return found, record


# --------------------------------------------------------------------------- DeepSeek V4

_V4_KINDS = (
    "sliding_attention",
    "sliding_attention",
    "compressed_sparse_attention",
    "heavily_compressed_attention",
    "compressed_sparse_attention",
)


def _v4_config():
    return transformers.DeepseekV4Config(
        **TEXT,
        num_hidden_layers=len(_V4_KINDS),
        partial_rotary_factor=0.5,
        q_lora_rank=12,
        moe_intermediate_size=24,
        n_routed_experts=4,
        num_experts_per_tok=2,
        layer_types=list(_V4_KINDS),
        compress_rates={"compressed_sparse_attention": 4, "heavily_compressed_attention": 128},
        mlp_layer_types=["hash_moe", "hash_moe", "moe", "moe", "moe"],
        o_groups=2,
        o_lora_rank=8,
        index_n_heads=2,
        index_head_dim=8,
        index_topk=8,
        sliding_window=8,
        hc_mult=2,
    )


def _v4_meta(w, t):
    ratios = {"sliding_attention": 0, **t.compress_rates}
    w.add_head_count_kv(1)
    w.add_layer_norm_rms_eps(t.rms_norm_eps)
    w.add_key_length(t.head_dim)
    w.add_value_length(t.head_dim)
    w.add_rope_freq_base(float(t.rope_parameters["main"]["rope_theta"]))
    w.add_rope_dimension_count(t.qk_rope_head_dim)
    w.add_attention_compress_rope_freq_base(t.compress_rope_theta)
    w.add_attention_compress_ratios([ratios[kind] for kind in t.layer_types])
    w.add_hash_layer_count(t.mlp_layer_types.count("hash_moe"))
    w.add_q_lora_rank(t.q_lora_rank)
    w.add_attention_output_lora_rank(t.o_lora_rank)
    w.add_attention_output_group_count(t.o_groups)
    w.add_sliding_window(t.sliding_window)
    w.add_indexer_head_count(t.index_n_heads)
    w.add_indexer_key_length(t.index_head_dim)
    w.add_indexer_top_k(t.index_topk)
    w.add_hyper_connection_count(t.hc_mult)
    w.add_hyper_connection_sinkhorn_iterations(t.hc_sinkhorn_iters)
    w.add_hyper_connection_epsilon(t.hc_eps)
    w.add_expert_count(t.n_routed_experts)
    w.add_expert_used_count(t.num_experts_per_tok)
    w.add_expert_feed_forward_length(t.moe_intermediate_size)
    w.add_expert_shared_count(t.n_shared_experts)
    w.add_expert_weights_scale(t.routed_scaling_factor)
    w.add_expert_weights_norm(t.norm_topk_prob)
    w.add_swiglu_clamp_exp([t.swiglu_limit] * t.num_hidden_layers)


def _v4_tensors(model):
    config = model.config
    source = {}
    for name, value in _on_disk(model).items():
        # DeepSeek's own repos, which the converter reads, spell these without `model.`.
        short = name.removeprefix("model.").replace("embed_tokens.", "embed.").replace("hc_head.hc_", "hc_head_")
        short = short.replace(".attn.norm.", ".attn.kv_norm.")
        source[short] = value
    hashed = config.mlp_layer_types.count("hash_moe")
    out = _modified(_bare_converter("DeepseekV4ForCausalLM", config, hparams={"num_hash_layers": hashed}), source)
    # llama.cpp's converter writes these two itself, and only from packed FP8 experts, so they're stacked here.
    for i in range(config.num_hidden_layers):
        for proj, leaf in (("w1", "gate"), ("w2", "down"), ("w3", "up")):
            experts = [source[f"layers.{i}.ffn.experts.{e}.{proj}.weight"] for e in range(config.n_routed_experts)]
            out[f"blk.{i}.ffn_{leaf}_exps.weight"] = torch.stack(experts).float().numpy()
        table = source.get(f"layers.{i}.ffn.gate.tid2eid")
        if table is not None:
            out[f"blk.{i}.ffn_gate_tid2eid.weight"] = table.numpy().astype(np.int32)
    return out


def test_deepseek_v4_unpacks_to_the_model_it_came_from(tmp_path):
    model = _tiny_model(_v4_config())
    found, _record = _round_trip(tmp_path, "deepseek4", model.config, _v4_meta, _v4_tensors(model), model)
    assert found.config.layer_types == list(_V4_KINDS)
    assert found.config.mlp_layer_types == model.config.mlp_layer_types
    assert found.config.qk_rope_head_dim == model.config.qk_rope_head_dim


def test_deepseek_v4_with_an_unknown_compression_ratio_is_refused(tmp_path):
    model = _tiny_model(_v4_config())

    tensors = _v4_tensors(model)
    model.config.compress_rates["compressed_sparse_attention"] = 7
    path = tmp_path / "odd.gguf"
    _write(path, "deepseek4", model.config, _v4_meta, tensors)
    with pytest.raises(G.GGUFImportError, match="compression ratios"):
        G.plan(str(path), fetch=None)


# --------------------------------------------------------------------------- Ergo


def _ergo_config():
    return transformers.ErgoConfig(
        **{k: v for k, v in TEXT.items() if k != "head_dim"},
        num_hidden_layers=4,
        num_key_value_heads=2,
        first_dense_intermediate_size=48,
        moe_intermediate_size=24,
        shared_intermediate_size=40,
        num_experts=4,
        num_experts_per_tok=2,
        sliding_window=8,
        rope_parameters={"rope_type": "default", "rope_theta": 500000.0},
    )


def _ergo_meta(w, t):
    w.add_head_count_kv(t.num_key_value_heads)
    w.add_layer_norm_rms_eps(t.rms_norm_eps)
    w.add_key_length(t.hidden_size // t.num_attention_heads)
    w.add_rope_freq_base(500000.0)
    w.add_feed_forward_length(t.first_dense_intermediate_size)
    w.add_leading_dense_block_count(t.num_dense_blocks)
    w.add_expert_count(t.num_experts)
    w.add_expert_used_count(t.num_experts_per_tok)
    w.add_expert_feed_forward_length(t.moe_intermediate_size)
    w.add_expert_shared_feed_forward_length(t.shared_intermediate_size)
    w.add_expert_weights_scale(t.moe_routed_scaling_factor)
    w.add_sliding_window(t.sliding_window)
    w.add_int32("ergo.attention.global_period", t.global_attention_every_n_layers)


def _ergo_tensors(model):
    config = model.config
    me = _bare_converter("ErgoForCausalLM", config, _gate_parts={}, _is_mxfp4=False)
    return _modified(me, _on_disk(model))


def test_ergo_unpacks_to_the_model_it_came_from(tmp_path):
    model = _tiny_model(_ergo_config())
    found, _record = _round_trip(tmp_path, "ergo", model.config, _ergo_meta, _ergo_tensors(model), model)
    assert found.config.layer_types == model.config.layer_types


def test_ergo_under_the_published_files_own_spellings_unpacks_too(tmp_path):
    model = _tiny_model(_ergo_config())
    spelt = {
        "post_attention_norm": "post_attn_norm",
        "post_ffw_norm": "post_ffn_norm",
        "attn_resid_scale": "attn_residual",
        "ffn_resid_scale": "ffn_residual",
    }
    tensors = {}
    for name, value in _ergo_tensors(model).items():
        parts = name.split(".")
        if parts[0] == "blk":
            parts[2] = spelt.get(parts[2], parts[2])
        tensors[".".join(parts)] = value
    _round_trip(tmp_path, "ergo", model.config, _ergo_meta, tensors, model)


def test_an_ergo_residual_scale_no_gate_could_give_is_refused(tmp_path):
    model = _tiny_model(_ergo_config())
    tensors = _ergo_tensors(model)
    tensors["blk.0.attn_resid_scale.weight"] = np.full(model.config.hidden_size, 1.5, dtype=np.float32)
    path = tmp_path / "odd.gguf"
    _write(path, "ergo", model.config, _ergo_meta, tensors)
    found = G.plan(str(path), fetch=None)
    with pytest.raises(G.GGUFImportError, match="residual gate"):
        list(G.tensors(found))


# --------------------------------------------------------------------------- Hunyuan 4


def _hy_v4_config():
    return transformers.HYV4Config(
        **{k: v for k, v in TEXT.items() if k != "head_dim"},
        num_hidden_layers=4,
        intermediate_size=48,
        moe_intermediate_size=24,
        n_routed_experts=4,
        num_experts_per_tok=2,
        kv_lora_rank=12,
        q_lora_rank=20,
        qk_nope_head_dim=8,
        qk_rope_head_dim=4,
        v_head_dim=6,
        indexer_types=["full", "shared", "full", "shared"],
        index_head_dim=8,
        index_n_heads=2,
        index_topk=8,
        hc_mult=2,
    )


def _hy_v4_meta(w, t):
    w.add_head_count_kv(1)
    w.add_layer_norm_rms_eps(t.rms_norm_eps)
    w.add_feed_forward_length(t.intermediate_size)
    w.add_rope_freq_base(float(t.rope_parameters["rope_theta"]))
    w.add_rope_dimension_count(t.qk_rope_head_dim)
    w.add_q_lora_rank(t.q_lora_rank)
    w.add_kv_lora_rank(t.kv_lora_rank)
    w.add_key_length(t.kv_lora_rank + t.qk_rope_head_dim)
    w.add_value_length(t.kv_lora_rank)
    w.add_key_length_mla(t.qk_nope_head_dim + t.qk_rope_head_dim)
    w.add_value_length_mla(t.v_head_dim)
    w.add_leading_dense_block_count(t.mlp_layer_types.count("dense"))
    w.add_expert_count(t.n_routed_experts)
    w.add_expert_used_count(t.num_experts_per_tok)
    w.add_expert_feed_forward_length(t.moe_intermediate_size)
    w.add_expert_shared_count(t.n_shared_experts)
    w.add_expert_weights_scale(t.routed_scaling_factor)
    w.add_expert_weights_norm(t.norm_topk_prob)
    w.add_swiglu_clamp_exp([t.swiglu_limit] * t.num_hidden_layers)
    w.add_hyper_connection_count(t.hc_mult)
    w.add_hyper_connection_epsilon(t.hc_eps)
    w.add_hyper_connection_magnitude(t.hc_magnitude)
    w.add_indexer_head_count(t.index_n_heads)
    w.add_indexer_key_length(t.index_head_dim)
    w.add_indexer_top_k(t.index_topk)
    w.add_indexer_types([kind == "full" for kind in t.indexer_types])


#: The names the publisher's own checkpoint uses, which the converter reads, where `save_pretrained` differs.
_HY_V4_PUBLISHED = (
    ("hc_pre.hc_attn_layer.", "hc_attn_layer.hc_pre."),
    ("hc_pre.hc_mlp_layer.", "hc_mlp_layer.hc_pre."),
    ("hc_pre.hc_head.", "hc_head."),
    ("mlp.linear_gate.", "mlp.gate_proj."),
    ("shared_experts.linear_gate.", "shared_experts.gate_proj."),
)


def _hy_v4_tensors(model):
    source = {}
    for name, value in _on_disk(model).items():
        spelt = name
        for saved, published in _HY_V4_PUBLISHED:
            spelt = spelt.replace(saved, published)
        source[spelt] = value
    return _modified(_bare_converter("HYV4ForCausalLM", model.config), source)


def test_hunyuan_4_unpacks_to_the_model_it_came_from(tmp_path):
    model = _tiny_model(_hy_v4_config())
    found, _record = _round_trip(tmp_path, "hy_v4", model.config, _hy_v4_meta, _hy_v4_tensors(model), model)
    assert found.config.indexer_types == model.config.indexer_types
    assert found.config.mlp_layer_types == model.config.mlp_layer_types


# --------------------------------------------------------------------------- Step


def _step_config():
    text = dict(
        TEXT,
        num_hidden_layers=4,
        num_key_value_heads=2,
        intermediate_size=48,
        moe_intermediate_size=24,
        n_routed_experts=4,
        num_experts_per_tok=2,
        share_expert_dim=24,
        num_sliding_attention_heads=8,
        sliding_window=8,
        layer_types=["full_attention", "sliding_attention", "full_attention", "sliding_attention"],
        mlp_layer_types=["dense", "sparse", "sparse", "sparse"],
    )
    vision = dict(
        hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, image_size=28, patch_size=14
    )
    return transformers.Step3p7Config(text_config=text, vision_config=vision)


def _step_file(path, model, config):
    text = config.text_config
    converter = _bare_converter("Step3p7ForConditionalGeneration", text)
    type(converter)._n_main_layers = text.num_hidden_layers
    tensors = _modified(
        converter, {k: v for k, v in _on_disk(model).items() if ".vision" not in k and "multi_modal" not in k}
    )

    def meta(w, t):
        w.add_layer_norm_rms_eps(t.rms_norm_eps)

    _write(path, "step35", text, meta, tensors)


def test_step_unpacks_with_the_original_config(tmp_path):
    config = _step_config()
    model = _tiny_model(config, 0, transformers.AutoModelForImageTextToText)
    path = tmp_path / "tiny.gguf"
    _step_file(path, model, config)
    out = tmp_path / "out"
    G.convert(str(path), str(out), found=G.plan(str(path), base_config=config.to_dict(), fetch=None))
    weights = {}
    for shard in sorted(out.glob("model-*.safetensors")):
        weights.update(load_file(str(shard)))
    text = {k: v for k, v in model.state_dict().items() if "language_model" in k or k.startswith("lm_head")}
    assert set(weights) == set(text)
    for key, value in text.items():
        assert torch.allclose(weights[key].float(), value.float(), rtol=1e-2, atol=1e-6), f"{key} did not come back"
    loaded = transformers.AutoModelForImageTextToText.from_pretrained(str(out), dtype=torch.float32)
    model.float()
    with torch.no_grad():
        ours, theirs = loaded(input_ids=IDS).logits.float(), model(input_ids=IDS).logits.float()
    assert torch.allclose(ours, theirs, atol=1e-3), (ours - theirs).abs().max().item()


def test_a_base_configs_pointer_to_its_own_code_is_never_followed(tmp_path):
    config = _step_config()
    model = _tiny_model(config, 0, transformers.AutoModelForImageTextToText)
    path = tmp_path / "tiny.gguf"
    _step_file(path, model, config)
    code = {"AutoConfig": "configuration_x.XConfig", "AutoModelForCausalLM": "modeling_x.XForCausalLM"}
    text_only = {**config.text_config.to_dict(), "model_type": "step3p5", "auto_map": code}
    for base in (text_only, {**config.to_dict(), "auto_map": code}):
        written = G.plan(str(path), base_config=base, fetch=None).config.to_dict()
        assert "auto_map" not in written and "auto_map" not in written["text_config"]


def test_step_takes_a_text_only_original_config_and_refuses_to_guess_without_one(tmp_path):
    config = _step_config()
    model = _tiny_model(config, 0, transformers.AutoModelForImageTextToText)
    path = tmp_path / "tiny.gguf"
    _step_file(path, model, config)
    text_only = {**config.text_config.to_dict(), "model_type": "step3p5"}
    assert G.plan(str(path), base_config=text_only, fetch=None).config.text_config.num_hidden_layers == 4
    for base in (None, {"model_type": "llama"}):
        with pytest.raises(G.GGUFImportError, match=r"original model's config\.json"):
            G.plan(str(path), base_config=base, fetch=None)
