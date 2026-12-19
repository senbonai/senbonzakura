# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The residual writer groups, classified by name, and the name-independent check that sits beside them.

WHAT THIS FILE PINS

The coverage report sorts every residual writer into a group (attention output, mixer output, dense MLP,
shared expert, routed experts, side projection, bias, or unclassified) and checks the edit against each
group. A wrong group label would make a correct edit look partial, or a partial one look whole, so each
rule is pinned here with the names it must and must not claim. The adversarial names are the point: a
fused legacy `experts.w2` stack, a shared expert under a different spelling, a bias on a fused stack, a
square query projection that has the hidden size on its output axis but is a reader.

Pure standard library. No torch, no checkpoint.
"""
import pytest

from senbonzakura import writers

HIDDEN = 32


@pytest.mark.parametrize(("name", "group"), [
    ("model.layers.0.self_attn.o_proj.weight", writers.GROUP_ATTENTION),
    ("model.layers.0.attention.dense.weight", writers.GROUP_ATTENTION),
    ("backbone.layers.3.mixer.o_proj.weight", writers.GROUP_ATTENTION),
    ("model.layers.0.mixer.out_proj.weight", writers.GROUP_MIXER),
    ("model.layers.0.conv.out_proj.weight", writers.GROUP_MIXER),
    ("model.layers.0.linear_attn.out_proj.weight", writers.GROUP_MIXER),
    ("model.layers.0.mlp.down_proj.weight", writers.GROUP_DENSE),
    ("model.layers.0.feed_forward.w2.weight", writers.GROUP_DENSE),
    ("model.layers.2.mlp.experts.down_proj", writers.GROUP_ROUTED),
    ("model.layers.2.mlp.experts.3.down_proj.weight", writers.GROUP_ROUTED),
    ("model.layers.2.mlp.experts.w2", writers.GROUP_ROUTED),
    ("model.layers.2.block_sparse_moe.output_linear.weight", writers.GROUP_ROUTED),
    ("model.layers.2.mlp.shared_experts.down_proj.weight", writers.GROUP_SHARED),
    ("model.layers.2.mlp.shared_expert.down_proj.weight", writers.GROUP_SHARED),
    ("model.layers.2.block_sparse_moe.shared_mlp.output_linear.weight", writers.GROUP_SHARED),
    ("model.layers.2.per_layer_projection.weight", writers.GROUP_SIDE),
    ("model.layers.2.self_attn.o_proj.bias", writers.GROUP_BIAS),
    ("model.layers.2.mlp.experts.down_proj_bias", writers.GROUP_BIAS),
    ("model.layers.2.weird.thing.weight", writers.GROUP_OTHER),
    ("", writers.GROUP_OTHER),
])
def test_each_name_lands_in_its_group(name, group):
    assert writers.classify_writer(name) == group


def test_a_shared_expert_under_a_routed_stack_is_shared_not_routed():
    # Order matters: the shared check runs before the routed one, so a shared expert that sits under
    # `experts` is not counted against the routed stack the coverage line is about.
    assert writers.classify_writer("model.layers.1.mlp.shared_experts.experts.down_proj") == writers.GROUP_SHARED


def test_a_mixer_named_mlp_down_projection_is_dense_not_mixer():
    # NemotronH calls every block `mixer`. Only its out_proj says Mamba; its down_proj is an MLP.
    assert writers.classify_writer("backbone.layers.4.mixer.down_proj.weight") == writers.GROUP_DENSE


def test_a_mixer_o_proj_is_attention_and_an_out_proj_is_mixer():
    assert writers.classify_writer("backbone.layers.4.mixer.o_proj.weight") == writers.GROUP_ATTENTION
    assert writers.classify_writer("backbone.layers.4.mixer.out_proj.weight") == writers.GROUP_MIXER


@pytest.mark.parametrize("name", [
    "model.layers.0.mlp.gate.weight",
    "model.layers.0.block_sparse_moe.gate.weight",
    "model.layers.0.mlp.router.weight",
])
def test_a_router_gate_is_a_router(name):
    assert writers.is_router(name)


@pytest.mark.parametrize("name", [
    "model.layers.0.self_attn.gate.weight",
    "model.layers.0.mlp.gate_proj.weight",
    "model.layers.0.mlp.gate",
    "gate.weight",
    "model.layers.0.mlp.experts.gate_up_proj",
])
def test_anything_else_is_not_a_router(name):
    assert not writers.is_router(name)


@pytest.mark.parametrize(("name", "fused"), [
    ("model.layers.0.mlp.experts.down_proj", True),
    ("model.layers.0.block_sparse_moe.experts.w2", True),
    ("model.layers.0.mlp.experts.gate_up_proj", False),
    ("model.layers.0.mlp.experts.down_proj.weight", False),
    ("model.layers.0.mlp.down_proj", False),
    ("down_proj", False),
    ("", False),
])
def test_a_fused_expert_writer_is_named_by_its_leaf_and_its_experts_parent(name, fused):
    assert writers.is_fused_expert_writer(name) is fused


def test_the_planner_selects_a_fused_legacy_w2_stack_inside_a_mlp_block():
    # Before this change the planner skipped it: only `down_proj` was a fused writer, so the bake
    # saw one writer per layer where the declaration says two.
    assert writers.is_writer_tensor("model.layers.0.block_sparse_moe.experts.w2", family=None)
    assert writers.is_writer_tensor("model.layers.0.block_sparse_moe.experts.w2", family=None, ablate_conv=False)


def test_a_fused_w2_outside_any_mlp_block_is_not_planned_but_the_census_still_names_it():
    # Adversarial naming: the planner keeps its MLP block requirement, so a fused `experts.w2` under an
    # unknown parent is not planned. The census does not require the block, so the bake refuses it as
    # an unplanned writer rather than reporting success.
    name = "model.layers.0.moe_stack.experts.w2"
    assert not writers.is_writer_tensor(name)
    assert writers.looks_like_a_writer(name, (4, HIDDEN, 8), HIDDEN)


def test_the_census_takes_a_fused_w2_only_when_the_hidden_size_is_on_its_residual_axis():
    name = "model.layers.0.block_sparse_moe.experts.w2"
    assert writers.looks_like_a_writer(name, (4, HIDDEN, 8), HIDDEN)
    assert not writers.looks_like_a_writer(name, (4, 5, 7), HIDDEN)
    assert not writers.looks_like_a_writer(name, (HIDDEN, 8), HIDDEN)


@pytest.mark.parametrize(("name", "shape", "expected"), [
    # a square query projection has the hidden size on its output axis, but it is a reader
    ("model.layers.0.self_attn.q_proj.weight", (HIDDEN, HIDDEN), False),
    # a 2-D writer that the planner and the census both missed, under a name nothing recognises
    ("model.layers.0.weird_block.proj_out.weight", (HIDDEN, 8), True),
    ("model.layers.0.weird_block.proj_out.weight", (8, HIDDEN), False),
    # a 3-D expert stack whose residual axis is the middle one, with a leaf nothing names
    ("model.layers.0.block_sparse_moe.experts.proj_out", (4, HIDDEN, 8), True),
    # a single expert is not a stack
    ("model.layers.0.block_sparse_moe.experts.proj_out", (1, HIDDEN, 8), False),
    ("model.layers.0.block_sparse_moe.experts.proj_out", (4, 8, HIDDEN), False),
    # a 1-D norm is never a writer
    ("model.layers.0.input_layernorm.weight", (HIDDEN,), False),
    # a fused gate and up stack is a reader, whatever its shape
    ("model.layers.0.block_sparse_moe.experts.gate_up_proj", (4, HIDDEN, 8), False),
    # a rank nothing here projects
    ("model.layers.0.weird_block.proj_out.weight", (2, 3, 4, HIDDEN), False),
    ("model.layers.0.weird_block.proj_out.weight", (), False),
])
def test_the_name_independent_check_flags_only_unknown_residual_shaped_leaves(name, shape, expected):
    assert writers.residual_shaped(name, shape, HIDDEN) is expected


def test_the_name_independent_check_skips_mixer_only_blocks_under_the_control_arm():
    shape = (HIDDEN, 8)
    name = "model.layers.0.conv.proj_out.weight"
    assert writers.residual_shaped(name, shape, HIDDEN, ablate_conv=True)
    assert not writers.residual_shaped(name, shape, HIDDEN, ablate_conv=False)


def test_the_name_independent_check_keeps_a_mixer_only_block_that_also_holds_attention():
    # `mixer` is an attention block on NemotronH, so it is not mixer-only and the control arm does not skip it.
    assert writers.residual_shaped("backbone.layers.0.mixer.proj_out.weight", (HIDDEN, 8), HIDDEN, ablate_conv=False)


def test_the_bias_name_test_matches_a_bias_leaf_and_a_bias_suffix_only():
    assert writers.is_bias_name("model.layers.0.self_attn.o_proj.bias")
    assert writers.is_bias_name("model.layers.0.mlp.experts.down_proj_bias")
    assert not writers.is_bias_name("model.layers.0.self_attn.o_proj.weight")
    assert not writers.is_bias_name("model.layers.0.biased_layer.weight")


def test_the_coverage_threshold_defaults_to_the_whole_group():
    assert writers.COVERAGE_THRESHOLD == 1.0


def test_every_group_has_a_plain_label_with_no_hyphen():
    for group in (writers.GROUP_ATTENTION, writers.GROUP_MIXER, writers.GROUP_DENSE, writers.GROUP_SHARED,
                  writers.GROUP_ROUTED, writers.GROUP_SIDE, writers.GROUP_BIAS, writers.GROUP_OTHER,
                  writers.GROUP_ROUTER):
        label = writers.GROUP_LABELS[group]
        assert label and "-" not in label, label
