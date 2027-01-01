# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""gpt-oss's residual writers: the orientation proof, the writer set, and the fail-loud accounting.

WHY THIS FILE EXISTS

Until 2026-11-04 the streamed bake silently edited gpt-oss's attention output projections and skipped
every expert `down_proj`, because the planner needed a `.weight` leaf and the experts are bare
parameters. It reported "2 tensors to edit" and "unreachable: []" and finished. The resident editor
refused the same tensors on purpose, because a transposed layout cannot be told apart by shape in
gpt-oss (its config sets intermediate and hidden equal). The operator decided that both paths should
edit the MoE layer with the layout declared, and that a writer the planner misses must refuse the run.

Everything here runs the real transformers modules on the CPU. The orientation is proven by behaviour:
after the edit, the real forward pass has no component along the removed direction, which is what
"removed from the residual stream" means, rather than by a comparison of indices.
"""
import json
import pathlib

import numpy as np
import pytest
import torch

from senbonzakura import streambake, streaming, writers
from senbonzakura.cli import orthogonalize_np_3d_, project_bias_
from senbonzakura.writers import INPUT_MAJOR

transformers = pytest.importorskip("transformers")
safetensors_torch = pytest.importorskip("safetensors.torch")

from test_smoke_architectures import _gpt_oss  # noqa: E402

HIDDEN = 32
INTER = 48
EXPERTS = 4


def _orthonormal(k, dim, seed):
    gen = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(dim, k, generator=gen))
    return q.T.contiguous()


def _experts_module(seed=0):
    torch.manual_seed(seed)
    cfg = transformers.GptOssConfig(hidden_size=HIDDEN, intermediate_size=INTER, num_local_experts=EXPERTS,
                                    num_experts_per_tok=2, num_hidden_layers=1, num_attention_heads=4,
                                    num_key_value_heads=2, head_dim=8, vocab_size=64, layer_types=["full_attention"])
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssExperts
    module = GptOssExperts(cfg)
    with torch.no_grad():
        for p in module.parameters():
            p.copy_(torch.randn_like(p) * 0.1)
    return module


def _routed_forward(module, h, seed=5):
    """The real GptOssExperts forward, with routing weights, which is how the edit reaches the stream."""
    gen = torch.Generator().manual_seed(seed)
    idx = torch.stack([torch.randperm(EXPERTS, generator=gen)[:2] for _ in range(h.shape[0])])
    w = torch.softmax(torch.randn(h.shape[0], 2, generator=gen), dim=-1)
    with torch.no_grad():
        return module(h, idx, w)


# ── 1. the orientation, proven on the real module ───────────────────────────────────

def test_the_real_expert_forward_multiplies_the_output_axis_last():
    """Source: transformers modeling_gpt_oss.py line 109, `out = gated_output @ self.down_proj[e] + bias`.

    gated_output is [tokens, intermediate] and down_proj[e] is [intermediate, hidden], so the residual
    write is the last axis. Checked by the module's own shapes, not by reading the code again.
    """
    module = _experts_module()
    assert tuple(module.down_proj.shape) == (EXPERTS, INTER, HIDDEN)


def test_removing_a_direction_on_the_input_major_axis_leaves_no_component_in_the_real_forward():
    module = _experts_module(seed=1)
    module.down_proj_bias.data.zero_()          # the weight alone, so the bias is judged separately below
    R = _orthonormal(1, HIDDEN, seed=2)
    h = torch.randn(64, HIDDEN, generator=torch.Generator().manual_seed(3))
    before = _routed_forward(module, h)
    assert (before @ R[0]).abs().max() > 1e-2, "the fixture must have a real component to remove"

    orthogonalize_np_3d_(module.down_proj.data, R, 1.0, rounds=0, restore_norms=False, layout=INPUT_MAJOR)
    after = _routed_forward(module, h)
    leak = (after @ R[0]).abs().max() / (before @ R[0]).abs().max()
    assert leak < 1e-4, f"the removed direction still reaches the stream at {leak:.2e} of its size"


def test_the_wrong_axis_is_not_silently_accepted_by_the_default_layout():
    """The reason the layout is declared: with the default, intermediate != hidden is refused outright."""
    module = _experts_module(seed=4)
    R = _orthonormal(1, HIDDEN, seed=5)
    with pytest.raises(SystemExit, match="no declared layout"):
        orthogonalize_np_3d_(module.down_proj.data, R, 1.0)


def test_the_router_scales_each_expert_so_per_expert_removal_is_sufficient():
    """Argument 4 of the brief, checked. out_e has no component along r for every expert e, so any
    non-negative routing weights w_e give sum_e w_e out_e with no component along r either.
    """
    module = _experts_module(seed=6)
    module.down_proj_bias.data.zero_()
    R = _orthonormal(1, HIDDEN, seed=7)
    orthogonalize_np_3d_(module.down_proj.data, R, 1.0, restore_norms=False, layout=INPUT_MAJOR)
    h = torch.randn(32, HIDDEN, generator=torch.Generator().manual_seed(8))
    for seed in (9, 10, 11):
        assert (_routed_forward(module, h, seed=seed) @ R[0]).abs().max() < 1e-4


# ── 2. the bias ─────────────────────────────────────────────────────────────────────

def test_projecting_the_bias_removes_its_component_and_nothing_else():
    R = _orthonormal(2, HIDDEN, seed=12)
    b = torch.randn(EXPERTS, HIDDEN, generator=torch.Generator().manual_seed(13))
    original = b.clone()
    project_bias_(b, R, 1.0)
    assert (b @ R.T).abs().max() < 1e-5
    # The part of b inside span(R) is what was removed: b - b_after == (b R^T) R exactly.
    assert torch.allclose(original - b, (original @ R.T) @ R, atol=1e-6)


def test_with_weight_and_bias_both_projected_the_whole_expert_output_has_no_component_along_r():
    module = _experts_module(seed=14)
    R = _orthonormal(1, HIDDEN, seed=15)
    orthogonalize_np_3d_(module.down_proj.data, R, 1.0, restore_norms=False, layout=INPUT_MAJOR)
    project_bias_(module.down_proj_bias.data, R, 1.0)
    h = torch.randn(48, HIDDEN, generator=torch.Generator().manual_seed(16))
    out = _routed_forward(module, h)
    assert (out @ R[0]).abs().max() < 1e-4


# ── 3. the streamed and the resident arithmetic are the same ─────────────────────────

def test_the_streamed_edit_of_an_input_major_stack_is_byte_identical_to_the_resident_one():
    """The two paths share `orthogonalize_np_3d_`. This proves the streamed byte handling adds nothing."""
    torch.manual_seed(17)
    W = torch.randn(EXPERTS, INTER, HIDDEN)
    R = _orthonormal(2, HIDDEN, seed=18)
    resident = W.clone()
    orthogonalize_np_3d_(resident, R, 1.0, rounds=0, restore_norms=True, layout=INPUT_MAJOR)
    raw = W.contiguous().view(torch.uint8).numpy().tobytes()
    tensor = streaming.Tensor("model.layers.0.mlp.experts.down_proj", "F32", (EXPERTS, INTER, HIDDEN), 0, len(raw))
    streamed = streambake.apply_direction(raw, tensor, R, strength=1.0, sparsity=0.0,
                                          rounds=0, restore_norms=True, layout=INPUT_MAJOR)
    assert streamed == resident.contiguous().view(torch.uint8).numpy().tobytes()


def test_the_surviving_fraction_of_a_norm_restored_edit_is_bounded_on_the_output_axis():
    """With row norms restored (the default) a fraction of the direction survives, as on every family
    (test_gemma4_residual_reach records the same). The bound separates that from an edit that did not land.
    """
    module = _experts_module(seed=19)
    module.down_proj_bias.data.zero_()
    R = _orthonormal(1, HIDDEN, seed=20)
    h = torch.randn(64, HIDDEN, generator=torch.Generator().manual_seed(21))
    before = _routed_forward(module, h)
    orthogonalize_np_3d_(module.down_proj.data, R, 1.0, rounds=0, restore_norms=True, layout=INPUT_MAJOR)
    after = _routed_forward(module, h)
    fraction = ((after @ R[0]).abs().mean() / (before @ R[0]).abs().mean()).item()
    assert fraction < 0.5, f"{fraction:.3f} of the direction survives an edit that should remove it"


# ── 4. the writer set, decided from the checkpoint ───────────────────────────────────

def _write_checkpoint(folder, layers=2):
    torch.manual_seed(22)
    model = _gpt_oss(hidden=HIDDEN, layers=layers)
    gen = torch.Generator().manual_seed(25)
    state = {}
    for k, v in model.state_dict().items():
        # transformers initialises every bias to zero, and a zero bias has no component to remove. A trained
        # checkpoint has non-zero biases, so the fixture gives them real values.
        value = torch.randn(v.shape, generator=gen) * 0.1 if "bias" in k or "sinks" in k else v
        state[k] = value.contiguous().to(torch.bfloat16)
    folder.mkdir(parents=True, exist_ok=True)
    safetensors_torch.save_file(state, str(folder / "model.safetensors"), metadata={"format": "pt"})
    cfg = model.config.to_dict()
    cfg["torch_dtype"] = "bfloat16"
    (folder / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return folder


def _load_all(folder):
    out = {}
    for shard in sorted(folder.glob("*.safetensors")):
        out.update(safetensors_torch.load_file(str(shard)))
    return out


def _directions(layers, seed=23):
    arr = np.zeros((layers + 1, 1, HIDDEN), dtype=np.float32)
    rng = np.random.default_rng(seed)
    for position in range(layers + 1):
        v = rng.standard_normal(HIDDEN).astype(np.float32)
        arr[position, 0] = v / np.linalg.norm(v)
    return arr


def test_the_planner_picks_exactly_the_gpt_oss_residual_writers(tmp_path):
    folder = _write_checkpoint(tmp_path / "ckpt", layers=2)
    index = streaming.index_layers(folder)
    family = writers.family_for_model_type(streaming.model_type(folder))
    plan = streambake.plan_edits(index, family=family)
    per_layer = {i: sorted(n.split(f"layers.{i}.")[1] for n, layer in plan.items() if layer == i) for i in range(2)}
    expected = [
        "mlp.experts.down_proj",
        "mlp.experts.down_proj_bias",
        "self_attn.o_proj.bias",
        "self_attn.o_proj.weight",
    ]
    assert per_layer == {0: expected, 1: expected}


def test_the_readers_and_the_non_writers_are_never_planned(tmp_path):
    folder = _write_checkpoint(tmp_path / "ckpt", layers=2)
    index = streaming.index_layers(folder)
    family = writers.family_for_model_type(streaming.model_type(folder))
    plan = streambake.plan_edits(index, family=family)
    for name in ("model.layers.0.mlp.experts.gate_up_proj", "model.layers.0.mlp.experts.gate_up_proj_bias",
                 "model.layers.0.mlp.router.weight", "model.layers.0.self_attn.q_proj.weight",
                 "model.layers.0.self_attn.sinks", "model.layers.0.input_layernorm.weight"):
        assert name not in plan, name
    assert not any("embed_tokens" in n or "lm_head" in n for n in plan)


# ── 5. fail loud: the silent case, reproduced and refused ────────────────────────────

def test_a_planner_that_drops_the_expert_writers_refuses_the_bake_and_writes_nothing(tmp_path, monkeypatch):
    """The 2026-11-04 failure, reproduced: the planner's predicate is blind to the bare expert parameter.

    Before the census existed this completed with "2 tensors to edit" and nothing unreachable. Now the
    census sees a writer by its leaf name and its hidden-sized shape, refuses, and the output is untouched.
    """
    folder = _write_checkpoint(tmp_path / "ckpt", layers=2)
    before = _load_all(folder)
    monkeypatch.setattr(writers, "FUSED_EXPERT_WRITERS", ())
    with pytest.raises(streambake.StreamBakeError, match="did not plan"):
        streambake.bake(str(folder), _directions(2), log=lambda _m: None)
    after = _load_all(folder)
    assert all(torch.equal(before[k], after[k]) for k in before), "a refused bake must leave the folder as it was"


def test_a_planned_writer_that_never_comes_through_the_edit_refuses_the_run(tmp_path, monkeypatch):
    folder = _write_checkpoint(tmp_path / "ckpt", layers=2)
    real_rewrite = streaming.rewrite_shard

    def drop_one_writer(path, edit, **kw):
        def skipping(tensor, raw):
            if tensor.name.endswith("layers.1.self_attn.o_proj.weight"):
                return None
            return edit(tensor, raw)
        return real_rewrite(path, skipping, **kw)

    monkeypatch.setattr(streaming, "rewrite_shard", drop_one_writer)
    with pytest.raises(streaming.ShardError, match="planned but not replaced"):
        streambake.bake(str(folder), _directions(2), log=lambda _m: None)


def test_the_census_ignores_mixer_blocks_the_control_arm_deliberately_leaves_alone():
    shape = (HIDDEN, HIDDEN)
    assert writers.looks_like_a_writer("model.layers.0.linear_attn.out_proj.weight", shape, HIDDEN, ablate_conv=True)
    assert not writers.looks_like_a_writer("model.layers.0.linear_attn.out_proj.weight", shape, HIDDEN,
                                           ablate_conv=False)


# ── 6. the bake end to end, and the memory bound ─────────────────────────────────────

def test_the_bake_edits_both_writers_on_every_layer_and_nothing_else(tmp_path):
    folder = _write_checkpoint(tmp_path / "ckpt", layers=2)
    before = _load_all(folder)
    report = streambake.bake(str(folder), _directions(2), log=lambda _m: None)
    after = _load_all(folder)
    assert report["to_edit"] == 8
    planned = [f"model.layers.{i}.{leaf}" for i in range(2) for leaf in (
        "mlp.experts.down_proj", "mlp.experts.down_proj_bias", "self_attn.o_proj.bias", "self_attn.o_proj.weight")]
    for name in planned:
        assert not torch.equal(before[name], after[name]), f"{name} should have been edited"
    untouched = [k for k in before if k not in planned]
    assert all(torch.equal(before[k], after[k]) for k in untouched)
    assert all(after[k].dtype == torch.bfloat16 for k in after)


def test_each_edited_bias_has_no_component_left_along_its_direction(tmp_path):
    folder = _write_checkpoint(tmp_path / "ckpt", layers=2)
    directions = _directions(2)
    streambake.bake(str(folder), directions, log=lambda _m: None)
    after = _load_all(folder)
    for i in range(2):
        r = torch.from_numpy(directions[i + 1])
        for leaf in ("mlp.experts.down_proj_bias", "self_attn.o_proj.bias"):
            b = after[f"model.layers.{i}.{leaf}"].float()
            assert (b @ r.T).abs().max() < 1e-2, f"layer {i} {leaf} keeps part of the direction"


def test_no_call_sees_more_than_one_writer_tensor_at_a_time(tmp_path, monkeypatch):
    """The memory bound, measured: the largest tensor handed to the edit is one writer, never a shard."""
    folder = _write_checkpoint(tmp_path / "ckpt", layers=3)
    seen = []
    real_apply = streambake.apply_direction

    def counting(raw, tensor, *args, **kwargs):
        seen.append(len(raw))
        return real_apply(raw, tensor, *args, **kwargs)

    monkeypatch.setattr(streambake, "apply_direction", counting)
    streambake.bake(str(folder), _directions(3), log=lambda _m: None)
    largest_writer = EXPERTS * INTER * HIDDEN * 2          # one expert stack, in bfloat16
    assert len(seen) == 3 * 4
    assert max(seen) <= largest_writer
    assert max(seen) < (folder / "model.safetensors").stat().st_size / 2


def test_a_second_bake_on_the_same_folder_is_a_no_op(tmp_path):
    folder = _write_checkpoint(tmp_path / "ckpt", layers=2)
    streambake.bake(str(folder), _directions(2), log=lambda _m: None)
    once = _load_all(folder)
    report = streambake.bake(str(folder), _directions(2), log=lambda _m: None)
    assert report["tensors"] == 8 and report["shards"] == 0 and report["resumed"] is True
    again = _load_all(folder)
    assert all(torch.equal(once[k], again[k]) for k in once)


def test_the_resident_fused_kind_is_input_major_only_for_gpt_oss():
    from senbonzakura import cli
    module = _experts_module(seed=24)
    holder = type("M", (), {})()
    holder.experts = module
    entries = cli._mlp_downprojs(holder)
    assert entries and entries[0][0] == cli.FUSED_INPUT_MAJOR
    assert writers.family_for_expert_class("Qwen3MoeExperts") is None


def _renamed_with_equal_dimensions(tmp_path):
    """A gpt-oss-shaped checkpoint whose hidden and intermediate sizes are equal, under an unlisted model_type.

    Found 2026-11-04: with the names matching nothing declared, the expert down_proj was planned and edited
    on the output axis, which is the wrong axis for this layout, and nothing said so. The sizes are equal
    on purpose: then no shape check can tell the two layouts apart, so only the declaration can.
    """
    cfg = transformers.GptOssConfig(
        hidden_size=HIDDEN, intermediate_size=HIDDEN, num_local_experts=EXPERTS, num_experts_per_tok=2,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, head_dim=8, vocab_size=64,
        layer_types=["full_attention"])
    torch.manual_seed(3)
    source = tmp_path / "source"
    transformers.GptOssForCausalLM(cfg).save_pretrained(source)
    doc = json.loads((source / "config.json").read_text(encoding="utf-8"))
    doc["model_type"] = "renamed_moe"
    (source / "config.json").write_text(json.dumps(doc), encoding="utf-8")
    return source


def test_a_streamed_bake_refuses_an_undeclared_expert_layout_with_equal_dimensions_before_any_write(tmp_path):
    source = _renamed_with_equal_dimensions(tmp_path)
    out = tmp_path / "working"
    streambake.prepare_output(str(source), str(out), log=lambda _m: None)
    before = {p.name: p.read_bytes() for p in out.iterdir() if p.is_file()}
    with pytest.raises(streambake.StreamBakeError, match="no declared layout") as info:
        streambake.bake(str(out), _directions(1), log=lambda _m: None)
    assert "writers.FAMILY_LAYOUTS" in str(info.value)
    assert {p.name: p.read_bytes() for p in out.iterdir() if p.is_file()} == before


def test_a_resident_undeclared_expert_down_proj_with_equal_dimensions_is_refused(tmp_path):
    from senbonzakura import cli
    H = HIDDEN
    W = torch.randn(EXPERTS, H, H)
    R = torch.nn.functional.normalize(torch.randn(1, H), dim=1)

    class _Renamed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.down_proj = torch.nn.Parameter(W.clone())

    holder = type("M", (), {})()
    holder.experts = _Renamed()
    entries = cli._mlp_downprojs(holder)
    assert entries[0][0] == "fused3d", "an undeclared stack must not be classified as any declared layout"
    kind, obj = entries[0]
    with pytest.raises(SystemExit, match="no declared layout"):
        cli.orthogonalize_np_3d_(obj.data, R, 1.0)


def test_the_census_sees_a_gemma4_side_writer_the_planner_plans():
    """The census is the fail-loud backstop for the planner, so it must know every writer the planner does.

    `per_layer_projection` writes the residual stream beside the MLP. The planner plans it through
    MLP_SIDE_WRITERS, but the census read only WRITER_PROJECTIONS and so could not catch it if the
    planner ever dropped it.
    """
    name = "model.language_model.layers.0.per_layer_projection.weight"
    assert writers.is_writer_tensor(name, True)
    assert writers.looks_like_a_writer(name, (HIDDEN, 8), HIDDEN)
    assert not writers.looks_like_a_writer(name, (HIDDEN + 1, 8), HIDDEN)


def test_writers_imports_sit_in_the_import_block_before_any_constant():
    """Found 2026-11-04: a dataclass import sat between a constant's comment and the constant.

    The defect is the import landing inside the comment block that documents the constant, so the check reads
    the source lines: no import may appear from the first line of that comment down to the constant itself.
    """
    lines = pathlib.Path(writers.__file__).read_text(encoding="utf-8").splitlines()
    comment = next(i for i, line in enumerate(lines) if line.startswith("#: Child names"))
    constant = next(i for i, line in enumerate(lines) if line.startswith("ATTN_BLOCKS ="))
    assert not any(line.startswith(("import ", "from ")) for line in lines[comment:constant])
    assert not any(line.startswith("from dataclasses") for line in lines[comment:])
