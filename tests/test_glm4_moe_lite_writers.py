# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""GLM-4.7-Flash's writers, declared, counted and carried, through both the streamed bake and the resident walker.

WHAT THIS FILE PINS

GLM-4.7-Flash (`glm4_moe_lite`) has a dense first layer and then mixture-of-experts layers, and every
MoE layer carries a shared expert beside the routed experts. Its config declares one multi-token
prediction (MTP) block stored at the index just past the decoder. The dense layer holds two residual
writers and each MoE layer holds three, so one slot count per layer cannot describe it. The
declaration therefore has a leading dense count with its own slot count, and both paths read it.

The MTP block is a draft head for speculative decoding. transformers' GLM modelling has no module
for it, so the resident model never loads it, and a resident save would drop it. Policy A is that
the edit never touches it and that its tensors are carried into the output unchanged.

Every test here builds a tiny checkpoint from a config on the CPU. No download, no GPU.
"""
import dataclasses

import pytest
import torch
from safetensors.torch import load_file, save_file
from test_smoke_architectures import _bake, _build

from senbonzakura import streambake, streaming, writers

transformers = pytest.importorskip("transformers")

HIDDEN = 32
LAYERS = 3
EXPERTS = 4
GLM_DECODER = "model.layers"
MTP_INDEX = LAYERS
MTP_PREFIX = f"model.layers.{MTP_INDEX}."


def _glm_config():
    return transformers.Glm4MoeLiteConfig(
        hidden_size=HIDDEN, intermediate_size=48, moe_intermediate_size=16, num_hidden_layers=LAYERS,
        n_routed_experts=EXPERTS, num_experts_per_tok=2, n_shared_experts=1, n_group=1, topk_group=1,
        num_attention_heads=4, num_key_value_heads=4, q_lora_rank=16, kv_lora_rank=8, qk_nope_head_dim=4,
        qk_rope_head_dim=4, v_head_dim=8, vocab_size=128, max_position_embeddings=64, num_nextn_predict_layers=1)


def _add_mtp(folder):
    """Append an MTP block at index LAYERS: a copy of the last MoE layer plus its prediction-head projections."""
    path = folder / "model.safetensors"
    tensors = load_file(str(path))
    source = f"model.layers.{LAYERS - 1}."
    for name in [n for n in tensors if n.startswith(source)]:
        tensors[MTP_PREFIX + name[len(source):]] = tensors[name].clone()
    tensors[MTP_PREFIX + "eh_proj.weight"] = torch.randn(HIDDEN, 2 * HIDDEN, generator=torch.Generator().manual_seed(7))
    tensors[MTP_PREFIX + "enorm.weight"] = torch.ones(HIDDEN)
    tensors[MTP_PREFIX + "hnorm.weight"] = torch.ones(HIDDEN)
    tensors[MTP_PREFIX + "shared_head.head.weight"] = torch.zeros(128, HIDDEN)
    save_file(tensors, str(path), metadata={"format": "pt"})
    return folder


def _glm(tmp_path, name="src"):
    torch.manual_seed(0)
    folder = tmp_path / name
    folder.mkdir(parents=True, exist_ok=True)
    transformers.Glm4MoeLiteForCausalLM(_glm_config()).save_pretrained(folder, safe_serialization=True)
    return _add_mtp(folder)


def _family(root):
    return writers.family_for_config(streaming.top_config(root))


def _directions(positions, hidden=HIDDEN, seed=5):
    import numpy as np

    rng = np.random.default_rng(seed)
    dirs = rng.standard_normal((positions, 1, hidden)).astype(np.float32)
    return dirs / np.linalg.norm(dirs, axis=-1, keepdims=True)


def _shard_bytes(folder):
    return {p.name: p.read_bytes() for p in folder.iterdir() if p.is_file()}


def _expected_writers():
    names = [f"{GLM_DECODER}.0.self_attn.o_proj.weight", f"{GLM_DECODER}.0.mlp.down_proj.weight"]
    for i in range(1, LAYERS):
        names.append(f"{GLM_DECODER}.{i}.self_attn.o_proj.weight")
        names.append(f"{GLM_DECODER}.{i}.mlp.shared_experts.down_proj.weight")
        names += [f"{GLM_DECODER}.{i}.mlp.experts.{e}.down_proj.weight" for e in range(EXPERTS)]
    return sorted(names)


# ── the declaration and the schema ─────────────────────────────────────────────────────────────────


def test_the_glm_declaration_names_its_decoder_dense_layer_moe_slots_and_head_policy():
    layout = writers.FAMILY_LAYOUTS["glm4_moe_lite"]
    assert layout.model_type == "glm4_moe_lite"
    assert layout.decoder_prefixes == (GLM_DECODER,)
    assert layout.expert_class == "Glm4MoeLiteExperts"
    assert layout.expert_down == writers.OUTPUT_MAJOR
    assert layout.dense_layers == 1
    assert layout.dense_writer_slots == 2
    assert layout.writer_slots_per_layer == 3
    assert layout.head_policy == "skip"
    assert layout.bias_writers == ()


def test_the_declared_dense_layer_count_matches_the_config_default():
    cfg = transformers.Glm4MoeLiteConfig()
    dense = sum(1 for kind in cfg.mlp_layer_types if kind == "dense")
    assert dense == writers.FAMILY_LAYOUTS["glm4_moe_lite"].dense_layers


def test_expected_writer_slots_are_two_in_the_dense_layer_and_three_in_each_moe_layer():
    layout = writers.FAMILY_LAYOUTS["glm4_moe_lite"]
    assert [writers.expected_writer_slots(layout, i) for i in range(4)] == [2, 3, 3, 3]
    assert writers.expected_writer_slots(layout, 46) == 3


def test_a_dense_count_without_its_slot_count_is_a_declaration_error():
    base = dict(model_type="x", expert_class=None, decoder_prefixes=("model.layers",), writer_slots_per_layer=3)
    with pytest.raises(ValueError, match="dense_writer_slots"):
        writers.FamilyLayout(**base, dense_layers=1)
    with pytest.raises(ValueError, match="dense_layers"):
        writers.FamilyLayout(**base, dense_layers=-1, dense_writer_slots=2)
    with pytest.raises(ValueError, match="head_policy"):
        writers.FamilyLayout(**base, head_policy="edit")


@pytest.mark.parametrize("name", sorted(k for k in writers.FAMILY_LAYOUTS if k != "glm4_moe_lite"))
def test_an_existing_family_expects_one_slot_count_at_every_layer(name):
    layout = writers.FAMILY_LAYOUTS[name]
    assert (layout.dense_layers, layout.dense_writer_slots, layout.head_policy) == (0, None, None)
    assert {writers.expected_writer_slots(layout, i) for i in range(64)} == {layout.writer_slots_per_layer}


# ── the streamed path on the tiny checkpoint ───────────────────────────────────────────────────────


def test_the_streamed_plan_is_the_dense_then_moe_writers_with_per_expert_folding(tmp_path):
    root = _glm(tmp_path)
    index = streaming.index_layers(root, decoder_prefixes=(GLM_DECODER,))
    family = _family(root)
    assert sorted(streambake.plan_edits(index, family=family)) == _expected_writers()


def test_check_writer_slots_holds_two_then_three_per_layer(tmp_path):
    root = _glm(tmp_path)
    index = streaming.index_layers(root, decoder_prefixes=(GLM_DECODER,))
    family = _family(root)
    plan = streambake.plan_edits(index, family=family)
    assert streambake.check_writer_slots(index, plan, family) == 2 + 3 * (LAYERS - 1)


def test_no_router_latent_attention_or_norm_is_planned(tmp_path):
    root = _glm(tmp_path)
    index = streaming.index_layers(root, decoder_prefixes=(GLM_DECODER,))
    plan = streambake.plan_edits(index, family=_family(root))
    for banned in ("mlp.gate.", "q_a_proj", "q_b_proj", "kv_a_proj", "kv_b_proj", "layernorm", "gate_proj", "up_proj"):
        assert not [n for n in plan if banned in n], f"{banned} was planned"


def test_the_mtp_block_is_a_head_outside_the_count_and_not_planned_by_default(tmp_path):
    root = _glm(tmp_path)
    index = streaming.index_layers(root, decoder_prefixes=(GLM_DECODER,))
    assert index.count == LAYERS
    assert index.head, "the MTP block was not read as a prediction head"
    assert all(name.startswith(MTP_PREFIX) for name in index.head)
    plan = streambake.plan_edits(index, family=_family(root))
    assert not [n for n in plan if n.startswith(MTP_PREFIX)]


def test_an_edit_of_the_head_is_refused_under_the_skip_declaration(tmp_path):
    root = _glm(tmp_path)
    index = streaming.index_layers(root, decoder_prefixes=(GLM_DECODER,))
    with pytest.raises(streambake.StreamBakeError, match="declares its prediction head 'skip'"):
        streambake.plan_edits(index, prediction_head="edit", family=_family(root))


def test_a_family_without_a_head_policy_refuses_a_writer_under_the_mtp_index(tmp_path, monkeypatch):
    root = _glm(tmp_path)
    index = streaming.index_layers(root, decoder_prefixes=(GLM_DECODER,))
    undeclared = dataclasses.replace(writers.FAMILY_LAYOUTS["glm4_moe_lite"], head_policy=None)
    with pytest.raises(streambake.StreamBakeError, match="no declared head policy"):
        streambake.plan_edits(index, family=undeclared)


def test_a_streamed_bake_edits_every_declared_writer_and_no_mtp_byte(tmp_path):
    root = _glm(tmp_path)
    out = tmp_path / "out"
    streambake.prepare_output(root, out, log=lambda _m: None)
    before = load_file(str(out / "model.safetensors"))
    streambake.bake(out, _directions(positions=LAYERS + 1), K=1, log=lambda _m: None)
    after = load_file(str(out / "model.safetensors"))
    moved = [n for n in _expected_writers() if not torch.equal(before[n], after[n])]
    assert moved == _expected_writers(), "a declared writer was left untouched"
    mtp = [n for n in before if n.startswith(MTP_PREFIX)]
    assert mtp, "the fixture has no MTP tensors"
    changed = [n for n in mtp if not torch.equal(before[n], after[n])]
    assert changed == [], f"the streamed bake edited the MTP block: {changed}"


def test_an_extra_writer_refuses_the_streamed_bake_and_writes_nothing(tmp_path):
    root = _glm(tmp_path)
    tensors = load_file(str(root / "model.safetensors"))
    tensors[f"{GLM_DECODER}.1.mlp.extra_proj.down_proj.weight"] = torch.zeros(HIDDEN, 16)
    save_file(tensors, str(root / "model.safetensors"), metadata={"format": "pt"})
    out = tmp_path / "out"
    streambake.prepare_output(root, out, log=lambda _m: None)
    before = _shard_bytes(out)
    with pytest.raises(streambake.StreamBakeError, match="layer 1 holds 4"):
        streambake.bake(out, _directions(positions=LAYERS + 1), K=1, log=lambda _m: None)
    assert _shard_bytes(out) == before


def test_a_writer_the_planner_misses_refuses_the_streamed_bake_and_writes_nothing(tmp_path, monkeypatch):
    root = _glm(tmp_path)
    out = tmp_path / "out"
    streambake.prepare_output(root, out, log=lambda _m: None)
    real = writers.is_writer_tensor
    monkeypatch.setattr(writers, "is_writer_tensor",
                        lambda name, *a, **k: False if "shared_experts" in name else real(name, *a, **k))
    before = _shard_bytes(out)
    with pytest.raises(streambake.StreamBakeError, match="did not plan"):
        streambake.bake(out, _directions(positions=LAYERS + 1), K=1, log=lambda _m: None)
    assert _shard_bytes(out) == before


def test_a_declared_dense_slot_count_that_disagrees_refuses_the_streamed_bake(tmp_path, monkeypatch):
    root = _glm(tmp_path)
    out = tmp_path / "out"
    streambake.prepare_output(root, out, log=lambda _m: None)
    monkeypatch.setitem(writers.FAMILY_LAYOUTS, "glm4_moe_lite",
                        dataclasses.replace(writers.FAMILY_LAYOUTS["glm4_moe_lite"], dense_writer_slots=3))
    before = _shard_bytes(out)
    with pytest.raises(streambake.StreamBakeError, match="layer 0 holds 2"):
        streambake.bake(out, _directions(positions=LAYERS + 1), K=1, log=lambda _m: None)
    assert _shard_bytes(out) == before


# ── carrying the MTP block into a resident save ────────────────────────────────────────────────────


def test_the_staged_head_copies_the_head_unchanged_and_indexes_it(tmp_path):
    src = _glm(tmp_path)
    out = tmp_path / "saved"
    transformers.Glm4MoeLiteForCausalLM(_glm_config()).save_pretrained(out, safe_serialization=True)
    carried = streambake.stage_prediction_head(src, out, log=lambda _m: None)
    assert streambake.index_prediction_head(out, log=lambda _m: None) == carried
    assert carried == len([n for n in load_file(str(src / "model.safetensors")) if n.startswith(MTP_PREFIX)])
    source = load_file(str(src / "model.safetensors"))
    shard = load_file(str(out / "model-mtp.safetensors"))
    assert sorted(shard) == sorted(n for n in source if n.startswith(MTP_PREFIX))
    assert all(torch.equal(shard[n], source[n]) for n in shard)
    import json

    index = json.loads((out / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert all(index["weight_map"][n] == "model-mtp.safetensors" for n in shard)


def test_the_staged_head_refuses_a_source_whose_config_declares_an_mtp_block_it_does_not_hold(tmp_path):
    src = _glm(tmp_path, name="bare")
    tensors = load_file(str(src / "model.safetensors"))
    save_file({n: t for n, t in tensors.items() if not n.startswith(MTP_PREFIX)},
              str(src / "model.safetensors"), metadata={"format": "pt"})
    out = tmp_path / "saved"
    transformers.Glm4MoeLiteForCausalLM(_glm_config()).save_pretrained(out, safe_serialization=True)
    with pytest.raises(streambake.StreamBakeError, match="declares 1 prediction"):
        streambake.stage_prediction_head(src, out, log=lambda _m: None)


# ── the resident walker on the tiny checkpoint ─────────────────────────────────────────────────────


def test_the_resident_walk_holds_two_on_the_dense_layer_and_three_on_each_moe_layer(base_args):
    torch.manual_seed(0)
    model = transformers.Glm4MoeLiteForCausalLM(_glm_config())
    names = {"dense_o": "model.layers.0.self_attn.o_proj.weight",
             "dense_down": "model.layers.0.mlp.down_proj.weight",
             "moe_o": "model.layers.1.self_attn.o_proj.weight",
             "experts": "model.layers.1.mlp.experts.down_proj",
             "shared": "model.layers.1.mlp.shared_experts.down_proj.weight"}
    params = dict(model.named_parameters())
    before = {k: params[v].detach().clone() for k, v in names.items()}
    frozen = {k: params[k].detach().clone() for k in ("model.layers.1.mlp.gate.weight",
                                                       "model.layers.1.self_attn.q_b_proj.weight")}
    abl = _build(model, base_args)
    abl.snapshot_weights()
    _bake(abl)
    params = dict(model.named_parameters())
    for key, name in names.items():
        assert not torch.equal(before[key], params[name].detach()), f"the resident bake left {key} untouched"
    for name, value in frozen.items():
        assert torch.equal(value, params[name].detach()), f"{name} is not a writer and was edited"


def test_a_resident_missing_shared_expert_refuses_and_edits_nothing(base_args):
    torch.manual_seed(0)
    model = transformers.Glm4MoeLiteForCausalLM(_glm_config())
    del model.model.layers[1].mlp.shared_experts
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    def attempt():
        abl = _build(model, base_args)
        _bake(abl)

    with pytest.raises(ValueError, match="layer 1 holds 2"):
        attempt()
    assert all(torch.equal(before[n], p.detach()) for n, p in model.named_parameters())


def test_a_resident_dense_slot_disagreement_refuses_and_edits_nothing(base_args, monkeypatch):
    monkeypatch.setitem(writers.FAMILY_LAYOUTS, "glm4_moe_lite",
                        dataclasses.replace(writers.FAMILY_LAYOUTS["glm4_moe_lite"], dense_writer_slots=3))
    torch.manual_seed(0)
    model = transformers.Glm4MoeLiteForCausalLM(_glm_config())
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    def attempt():
        abl = _build(model, base_args)
        _bake(abl)

    with pytest.raises(ValueError, match="layer 0 holds 2"):
        attempt()
    assert all(torch.equal(before[n], p.detach()) for n, p in model.named_parameters())
