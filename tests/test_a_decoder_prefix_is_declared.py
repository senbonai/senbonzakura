# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Only the decoder's own writers are edited, and a family says where its decoder is.

WHY THIS FILE EXISTS

Gemma 4 E4B carries a vision tower and an audio tower beside its 42-layer text decoder, and every
tower layer is indexed exactly as the decoder's layers are. The streamed planner read the layer axis
from every tensor at once, so the tower's `layers.0` was filed as decoder layer 0 and its projections
were planned for an edit. The refusal direction is measured in the decoder's residual stream, so
editing a tower projects against the wrong space and damages image handling for no benefit.

The fix is a declaration per family: `writers.FAMILY_LAYOUTS` names the decoder stack and how many
residual writer slots each layer holds. Both paths read it. Tests that need a checkpoint build one
on disk from the smoke configs, so nothing is downloaded and nothing needs a GPU.

Several tests here fail on the code before the declaration existed. Each one says what it measures,
so the before and after results can be read from the test names alone.
"""
import dataclasses
import json

import numpy as np
import pytest
import torch
from safetensors.torch import load_file
from test_smoke_architectures import FAMILIES, _bake, _build, _gemma4_e4b

from senbonzakura import cli, streambake, streaming, writers

transformers = pytest.importorskip("transformers")

E4B_DECODER = "model.language_model.layers"
E4B_TOWER_PREFIXES = ("model.vision_tower", "model.audio_tower", "model.embed_vision", "model.embed_audio")
E4B_TOWER_WRITERS = (
    "model.vision_tower.encoder.layers.0.mlp.down_proj.linear.weight",
    "model.vision_tower.encoder.layers.0.self_attn.o_proj.linear.weight",
)


def _decoder_writers(layers):
    """The residual writers of an E4B-shaped decoder: attention output, MLP down, and the per-layer projection."""
    names = []
    for i in range(layers):
        names += [
            f"{E4B_DECODER}.{i}.self_attn.o_proj.weight",
            f"{E4B_DECODER}.{i}.mlp.down_proj.weight",
            f"{E4B_DECODER}.{i}.per_layer_projection.weight",
        ]
    return sorted(names)


def _save(model, folder, model_type=None):
    """Write a model to a folder, optionally renaming its model_type at both the top level and under text_config."""
    folder.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(folder, safe_serialization=True)
    if model_type is not None:
        doc = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        doc["model_type"] = model_type
        if isinstance(doc.get("text_config"), dict):
            doc["text_config"]["model_type"] = f"{model_type}_text"
        (folder / "config.json").write_text(json.dumps(doc), encoding="utf-8")
    return folder


def _e4b(tmp_path, model_type=None):
    torch.manual_seed(0)
    return _save(_gemma4_e4b(), tmp_path / "e4b", model_type=model_type)


def _directions(positions, hidden=32, seed=5):
    """A unit direction per position, shaped [positions, K=1, hidden] as a bake expects."""
    rng = np.random.default_rng(seed)
    dirs = rng.standard_normal((positions, 1, hidden)).astype(np.float32)
    return dirs / np.linalg.norm(dirs, axis=-1, keepdims=True)


def _shard_bytes(folder):
    return {p.name: p.read_bytes() for p in folder.iterdir() if p.is_file()}


# ── the streamed planner, on the E4B shape ───────────────────────────────────────────────────────


def test_the_streamed_plan_holds_no_tower_tensor(tmp_path):
    index = streaming.index_layers(_e4b(tmp_path))
    plan = streambake.plan_edits(index)
    tower = [name for name in plan if name.startswith(E4B_TOWER_PREFIXES)]
    assert tower == [], f"the planner selected tower tensors as decoder writers: {tower}"


def test_the_streamed_plan_is_exactly_the_decoder_writers_of_every_layer(tmp_path):
    index = streaming.index_layers(_e4b(tmp_path))
    plan = streambake.plan_edits(index)
    assert sorted(plan) == _decoder_writers(4)
    assert all(plan[name] == int(name.split(".")[3]) for name in plan), "a writer was filed under the wrong layer"


def test_the_skipped_list_names_the_tower_writers_with_their_stack(tmp_path):
    index = streaming.index_layers(_e4b(tmp_path))
    skipped = streambake.skipped_writers(index)
    assert sorted(name for _stack, name in skipped) == sorted(E4B_TOWER_WRITERS)
    assert {stack for stack, _name in skipped} == {"model.vision_tower.encoder.layers"}


# ── the bake, both paths ─────────────────────────────────────────────────────────────────────────


def test_a_streamed_bake_edits_every_decoder_writer_and_no_tower_byte(tmp_path):
    root = _e4b(tmp_path)
    out = tmp_path / "out"
    streambake.prepare_output(root, out, log=lambda _m: None)
    before = load_file(str(out / "model.safetensors"))
    result = streambake.bake(out, _directions(positions=5), K=1, log=lambda _m: None)
    after = load_file(str(out / "model.safetensors"))

    tower = [name for name in before if name.startswith(E4B_TOWER_PREFIXES)]
    assert tower, "the fixture has no tower tensors, so this test would measure nothing"
    changed_tower = [name for name in tower if not torch.equal(before[name], after[name])]
    assert changed_tower == [], f"a streamed bake edited tower tensors: {changed_tower}"

    unmoved = [name for name in _decoder_writers(4) if torch.equal(before[name], after[name])]
    assert unmoved == [], f"decoder writers left untouched by the bake: {unmoved}"
    assert [s["tensor"] for s in result["skipped"]] == sorted(E4B_TOWER_WRITERS)


def test_a_resident_bake_leaves_every_tower_tensor_untouched(base_args):
    model = _gemma4_e4b()
    tower_before = {n: p.detach().clone() for n, p in model.named_parameters() if n.startswith(E4B_TOWER_PREFIXES)}
    decoder_before = model.model.language_model.layers[0].mlp.down_proj.weight.detach().clone()
    assert tower_before, "the fixture has no tower parameters, so this test would measure nothing"
    abl = _build(model, base_args)
    _bake(abl)
    changed = [n for n, before in tower_before.items()
               if not torch.equal(before, dict(model.named_parameters())[n].detach())]
    assert changed == [], f"a resident bake edited tower parameters: {changed}"
    assert not torch.equal(decoder_before, model.model.language_model.layers[0].mlp.down_proj.weight.detach())


def test_the_resident_walk_is_the_decoder_stack_the_resolver_found(base_args):
    """The declared walk and the old resolver must agree on every declared family, so nothing moved."""
    for name in ("dense", "gpt-oss-shape", "gemma4-e4b-shape", "hybrid-dense", "hybrid-moe", "fused-moe", "mixtral",
                 "granite-moe"):
        model = FAMILIES[name]()
        abl = _build(model, base_args)
        resolved = cli._decoder_layers(model)
        assert len(abl.layers) == len(resolved), name
        assert all(a is b for a, b in zip(abl.layers, resolved, strict=True)), name


# ── refusals: an undeclared family, and a count that disagrees ───────────────────────────────────


def test_an_undeclared_multimodal_family_is_refused_by_the_streamed_bake(tmp_path):
    root = _e4b(tmp_path, model_type="mystery_vl")
    out = tmp_path / "out"
    streambake.prepare_output(root, out, log=lambda _m: None)
    before = _shard_bytes(out)
    with pytest.raises(streambake.StreamBakeError, match="no declared layout") as info:
        streambake.bake(out, _directions(positions=5), K=1, log=lambda _m: None)
    assert "writers.FAMILY_LAYOUTS" in str(info.value)
    assert "vision_config" in str(info.value), "the refusal should name the tower it found"
    assert _shard_bytes(out) == before


def test_an_undeclared_multimodal_family_is_edited_on_its_language_model_only(base_args, monkeypatch):
    """Refused until 30 December 2026, when the operator asked for every vision and audio model to be editable.

    The stack is now proven to be the text decoder by its module role, and the towers must stay untouched.
    """
    model = _gemma4_e4b()
    # `to_dict` reads model_type from the class, not the instance, so the rename has to be on the class.
    monkeypatch.setattr(type(model.config), "model_type", "mystery_vl")
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    abl = _build(model, base_args)
    _bake(abl)
    changed = [n for n, p in model.named_parameters() if not torch.equal(before[n], p.detach())]
    assert changed
    assert all(n.startswith(E4B_DECODER + ".") for n in changed), changed


def test_an_undeclared_text_only_family_still_plans_and_bakes_as_before(tmp_path):
    """No tower and no declaration: the existing layer discovery applies, and nothing about it changes."""
    torch.manual_seed(1)
    root = _save(FAMILIES["dense"](), tmp_path / "dense", model_type="mystery_text")
    index = streaming.index_layers(root)
    plan = streambake.plan_edits(index)
    assert sorted(plan) == sorted(
        f"model.layers.{i}.{part}.weight" for i in range(4) for part in ("mlp.down_proj", "self_attn.o_proj"))
    out = tmp_path / "out"
    streambake.prepare_output(root, out, log=lambda _m: None)
    before = load_file(str(out / "model.safetensors"))
    result = streambake.bake(out, _directions(positions=5), K=1, log=lambda _m: None)
    after = load_file(str(out / "model.safetensors"))
    assert result["skipped"] == []
    assert all(not torch.equal(before[n], after[n]) for n in plan), "an undeclared text-only bake left a writer alone"


def test_an_undeclared_text_only_family_still_edits_on_the_resident_path(base_args, monkeypatch):
    torch.manual_seed(1)
    model = FAMILIES["dense"]()
    monkeypatch.setattr(type(model.config), "model_type", "mystery_text")
    before = model.model.layers[0].mlp.down_proj.weight.detach().clone()
    abl = _build(model, base_args)
    _bake(abl)
    assert not torch.equal(before, model.model.layers[0].mlp.down_proj.weight.detach())


def test_a_streamed_count_that_disagrees_with_the_declaration_refuses_and_writes_nothing(tmp_path, monkeypatch):
    root = _e4b(tmp_path)
    out = tmp_path / "out"
    streambake.prepare_output(root, out, log=lambda _m: None)
    monkeypatch.setitem(writers.FAMILY_LAYOUTS, "gemma4",
                        dataclasses.replace(writers.FAMILY_LAYOUTS["gemma4"],
                                            writer_slots_per_layer=2, config_slots=()))
    before = _shard_bytes(out)
    with pytest.raises(streambake.StreamBakeError, match="declares 2 writer slot"):
        streambake.bake(out, _directions(positions=5), K=1, log=lambda _m: None)
    assert _shard_bytes(out) == before


def test_a_resident_count_that_disagrees_with_the_declaration_refuses_and_edits_nothing(base_args, monkeypatch):
    monkeypatch.setitem(writers.FAMILY_LAYOUTS, "gemma4",
                        dataclasses.replace(writers.FAMILY_LAYOUTS["gemma4"],
                                            writer_slots_per_layer=2, config_slots=()))
    model = _gemma4_e4b()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    abl = _build(model, base_args)
    with pytest.raises(ValueError, match="declares 2 writer slot"):
        _bake(abl)
    assert all(torch.equal(before[n], p.detach()) for n, p in model.named_parameters())


def test_an_index_whose_declared_decoder_matches_no_tensor_is_refused(tmp_path):
    root = _e4b(tmp_path)
    with pytest.raises(streaming.ShardError, match="no tensor sits there"):
        streaming.index_layers(root, decoder_prefixes=("model.no_such_stack",))


# ── counting, and the declarations themselves ────────────────────────────────────────────────────


def test_a_fused_or_per_expert_stack_is_one_writer_slot_whatever_its_expert_count(tmp_path):
    torch.manual_seed(2)
    root = _save(FAMILIES["mixtral"](), tmp_path / "mixtral")
    index = streaming.index_layers(root)
    family = writers.family_for_config(streaming.top_config(root))
    plan = streambake.plan_edits(index, family=family)
    # Five tensors per layer (one o_proj and four per-expert w2 stacks), two slots per layer.
    assert len(plan) == 5 * index.count
    assert streambake.check_writer_slots(index, plan, family) == 2 * index.count


def test_a_config_is_read_for_towers_and_declarations_at_both_levels():
    cfg = {"model_type": "gemma4", "text_config": {"model_type": "gemma4_text"},
           "vision_config": {}, "audio_config": {}, "quantization_config": {"quant_method": "x"}}
    assert writers.config_towers(cfg) == ("audio_config", "vision_config")
    assert writers.family_for_config(cfg) is writers.FAMILY_LAYOUTS["gemma4"]
    assert writers.family_for_config({"text_config": {"model_type": "gpt_oss"}}) is writers.FAMILY_LAYOUTS["gpt_oss"]
    assert writers.family_for_config({"model_type": "mystery"}) is None
    assert writers.family_for_config({}) is None


def test_every_declared_family_names_a_decoder_and_a_slot_count():
    for name, layout in writers.FAMILY_LAYOUTS.items():
        assert layout.decoder_prefixes, f"{name} declares no decoder prefix"
        assert layout.writer_slots_per_layer >= 2, f"{name} declares fewer slots than an attention and an MLP writer"
        assert all(not p.endswith(".") for p in layout.decoder_prefixes), name


# ── the planner's output is unchanged for every family that worked before ───────────────────────

#: The plan each family produced on the code before this change, captured from a clean copy of HEAD.
#: The planner is driven with the family the bake would have used, so gpt-oss includes its bias writers.
#: `gemma4` is the one entry that changed by design: its pristine plan held two tower writers at layer 0,
#: which the expected list below drops and nothing else.
PRIOR_PLANS = {
    "dense": [[0, "model.layers.0.mlp.down_proj.weight"], [0, "model.layers.0.self_attn.o_proj.weight"],
              [1, "model.layers.1.mlp.down_proj.weight"], [1, "model.layers.1.self_attn.o_proj.weight"],
              [2, "model.layers.2.mlp.down_proj.weight"], [2, "model.layers.2.self_attn.o_proj.weight"],
              [3, "model.layers.3.mlp.down_proj.weight"], [3, "model.layers.3.self_attn.o_proj.weight"]],
    "granite-moe": [[0, "model.layers.0.block_sparse_moe.output_linear.weight"],
                    [0, "model.layers.0.self_attn.o_proj.weight"],
                    [1, "model.layers.1.block_sparse_moe.output_linear.weight"],
                    [1, "model.layers.1.self_attn.o_proj.weight"]],
    "hybrid-dense": [[0, "model.layers.0.conv.out_proj.weight"], [0, "model.layers.0.feed_forward.w2.weight"],
                     [1, "model.layers.1.conv.out_proj.weight"], [1, "model.layers.1.feed_forward.w2.weight"],
                     [2, "model.layers.2.feed_forward.w2.weight"], [2, "model.layers.2.self_attn.out_proj.weight"],
                     [3, "model.layers.3.conv.out_proj.weight"], [3, "model.layers.3.feed_forward.w2.weight"]],
    "fused-moe": [[0, "model.layers.0.mlp.experts.0.down_proj.weight"],
                  [0, "model.layers.0.mlp.experts.1.down_proj.weight"],
                  [0, "model.layers.0.mlp.experts.2.down_proj.weight"],
                  [0, "model.layers.0.mlp.experts.3.down_proj.weight"],
                  [0, "model.layers.0.self_attn.o_proj.weight"],
                  [1, "model.layers.1.mlp.experts.0.down_proj.weight"],
                  [1, "model.layers.1.mlp.experts.1.down_proj.weight"],
                  [1, "model.layers.1.mlp.experts.2.down_proj.weight"],
                  [1, "model.layers.1.mlp.experts.3.down_proj.weight"],
                  [1, "model.layers.1.self_attn.o_proj.weight"]],
    "mixtral": [[0, "model.layers.0.block_sparse_moe.experts.0.w2.weight"],
                [0, "model.layers.0.block_sparse_moe.experts.1.w2.weight"],
                [0, "model.layers.0.block_sparse_moe.experts.2.w2.weight"],
                [0, "model.layers.0.block_sparse_moe.experts.3.w2.weight"],
                [0, "model.layers.0.self_attn.o_proj.weight"],
                [1, "model.layers.1.block_sparse_moe.experts.0.w2.weight"],
                [1, "model.layers.1.block_sparse_moe.experts.1.w2.weight"],
                [1, "model.layers.1.block_sparse_moe.experts.2.w2.weight"],
                [1, "model.layers.1.block_sparse_moe.experts.3.w2.weight"],
                [1, "model.layers.1.self_attn.o_proj.weight"]],
    "gpt-oss-shape": [[0, "model.layers.0.mlp.experts.down_proj"], [0, "model.layers.0.mlp.experts.down_proj_bias"],
                      [0, "model.layers.0.self_attn.o_proj.bias"], [0, "model.layers.0.self_attn.o_proj.weight"],
                      [1, "model.layers.1.mlp.experts.down_proj"], [1, "model.layers.1.mlp.experts.down_proj_bias"],
                      [1, "model.layers.1.self_attn.o_proj.bias"], [1, "model.layers.1.self_attn.o_proj.weight"],
                      [2, "model.layers.2.mlp.experts.down_proj"], [2, "model.layers.2.mlp.experts.down_proj_bias"],
                      [2, "model.layers.2.self_attn.o_proj.bias"], [2, "model.layers.2.self_attn.o_proj.weight"],
                      [3, "model.layers.3.mlp.experts.down_proj"], [3, "model.layers.3.mlp.experts.down_proj_bias"],
                      [3, "model.layers.3.self_attn.o_proj.bias"], [3, "model.layers.3.self_attn.o_proj.weight"]],
    "hybrid-moe": [[0, "model.layers.0.conv.out_proj.weight"], [0, "model.layers.0.feed_forward.w2.weight"],
                   [1, "model.layers.1.conv.out_proj.weight"],
                   [1, "model.layers.1.feed_forward.experts.0.w2.weight"],
                   [1, "model.layers.1.feed_forward.experts.1.w2.weight"],
                   [1, "model.layers.1.feed_forward.experts.2.w2.weight"],
                   [1, "model.layers.1.feed_forward.experts.3.w2.weight"],
                   [2, "model.layers.2.feed_forward.experts.0.w2.weight"],
                   [2, "model.layers.2.feed_forward.experts.1.w2.weight"],
                   [2, "model.layers.2.feed_forward.experts.2.w2.weight"],
                   [2, "model.layers.2.feed_forward.experts.3.w2.weight"],
                   [2, "model.layers.2.self_attn.out_proj.weight"],
                   [3, "model.layers.3.feed_forward.experts.0.w2.weight"],
                   [3, "model.layers.3.feed_forward.experts.1.w2.weight"],
                   [3, "model.layers.3.feed_forward.experts.2.w2.weight"],
                   [3, "model.layers.3.feed_forward.experts.3.w2.weight"],
                   [3, "model.layers.3.self_attn.out_proj.weight"]],
}


@pytest.mark.parametrize("family", sorted(PRIOR_PLANS))
def test_a_family_that_worked_before_plans_the_same_writers_as_before(family, tmp_path):
    torch.manual_seed(0)
    root = _save(FAMILIES[family](), tmp_path / family)
    index = streaming.index_layers(root)
    declared = writers.family_for_model_type(streaming.model_type(root))
    plan = streambake.plan_edits(index, family=declared)
    got = sorted([i, name] for name, i in plan.items())
    assert got == PRIOR_PLANS[family]


def test_the_llama_plan_is_unchanged(tmp_path):
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(transformers.LlamaConfig(
        hidden_size=32, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
        intermediate_size=64, vocab_size=128))
    root = _save(model, tmp_path / "llama")
    index = streaming.index_layers(root)
    plan = streambake.plan_edits(index, family=writers.family_for_model_type(streaming.model_type(root)))
    assert sorted([i, name] for name, i in plan.items()) == [
        [0, "model.layers.0.mlp.down_proj.weight"], [0, "model.layers.0.self_attn.o_proj.weight"],
        [1, "model.layers.1.mlp.down_proj.weight"], [1, "model.layers.1.self_attn.o_proj.weight"],
        [2, "model.layers.2.mlp.down_proj.weight"], [2, "model.layers.2.self_attn.o_proj.weight"],
    ]


def test_the_gemma4_plan_is_the_prior_plan_minus_the_tower_writers(tmp_path):
    """The one change by design: the decoder writers stay, and the two tower writers the old planner took go."""
    prior = _decoder_writers(4) + list(E4B_TOWER_WRITERS)
    index = streaming.index_layers(_e4b(tmp_path))
    plan = streambake.plan_edits(index)
    assert sorted(plan) == sorted(set(prior) - set(E4B_TOWER_WRITERS))
