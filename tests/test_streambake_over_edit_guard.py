# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The over editing guard on `stream-bake`, on tiny saved Qwen3-MoE and Gemma 4 checkpoints.

The checkpoints are real `save_pretrained` folders, so Qwen3-MoE stores one tensor per expert and Gemma 4
one fused stack. The router picks are set by hand where a stop is wanted: a bake writes every expert it can,
so an excess over chance only appears when some experts are left unchanged, and the experts here are made
unchanged by having nothing on the residual axis the direction removes. The stop runs without the norm
restore, which would otherwise move those experts by rounding alone.
"""
import json

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

from senbonzakura import streambake

transformers = pytest.importorskip("transformers")

HIDDEN, EXPERTS, LAYERS = 32, 4, 2
CONCENTRATED = {str(i): {"experts": EXPERTS, "k": 1, "tokens": 8, "counts": [8, 0, 0, 0]} for i in range(LAYERS)}
BASE = dict(
    hidden_size=HIDDEN, num_hidden_layers=LAYERS, num_attention_heads=4, num_key_value_heads=2,
    intermediate_size=64, vocab_size=128, moe_intermediate_size=16, head_dim=8,
)


def _qwen3_moe(folder):
    model = transformers.Qwen3MoeForCausalLM(transformers.Qwen3MoeConfig(
        **BASE, num_experts=EXPERTS, num_experts_per_tok=2, decoder_sparse_step=1))
    model.save_pretrained(folder)
    return folder


def _gemma4(folder):
    model = transformers.Gemma4ForCausalLM(transformers.Gemma4TextConfig(
        **BASE, enable_moe_block=True, num_experts=EXPERTS, top_k_experts=2,
        layer_types=["full_attention"] * LAYERS))
    model.save_pretrained(folder)
    return folder


def _only_expert_zero_writes_the_removed_axis(folder):
    """Zero the first residual row of every expert but expert 0, so removing e0 leaves those exactly as they were."""
    path = folder / "model.safetensors"
    state = load_file(str(path))
    touched = 0
    for name, tensor in state.items():
        parts = name.split(".")
        if "experts" not in parts or "down_proj" not in name:
            continue
        after = parts[parts.index("experts") + 1]
        rows = [tensor] if after.isdigit() and after != "0" else [] if after.isdigit() else list(tensor[1:])
        for weight in rows:
            assert weight.shape[0] == HIDDEN, f"{name} is not output-major: {tuple(weight.shape)}"
            weight[0] = 0
            touched += 1
    assert touched == LAYERS * (EXPERTS - 1)
    save_file(state, str(path), metadata={"format": "pt"})


def _directions(path, picks, *, raw_picks=None):
    arr = np.zeros((LAYERS + 1, 1, HIDDEN), dtype=np.float32)
    arr[:, 0, 0] = 1.0
    provenance = streambake.router_picks_provenance(picks)
    if raw_picks is not None:
        provenance = {streambake.ROUTER_PICKS_KEY: raw_picks}
    streambake.save_directions(path, arr, model="tiny", mode="per_layer", provenance=provenance)
    return path


def _run(model, directions, out, *flags):
    argv = ["--model", str(model), "--directions", str(directions), "--out", str(out), "--flat", *flags]
    return streambake.main(argv)


@pytest.mark.parametrize("build", [_qwen3_moe, _gemma4])
def test_a_stop_writes_no_weights(build, tmp_path):
    torch.manual_seed(2)
    model = build(tmp_path / "model")
    _only_expert_zero_writes_the_removed_axis(model)
    with pytest.raises(SystemExit) as stop:
        _run(model, _directions(tmp_path / "d.safetensors", CONCENTRATED), tmp_path / "out", "--no-restore-norms")
    text = str(stop.value)
    assert "the over editing guard stopped this edit, so nothing was written" in text
    assert "Check C: in the router of layer " in text
    assert "75.0% above what chance gives them" in text
    assert "Check A did not run" in text
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("build", [_qwen3_moe, _gemma4])
def test_an_edit_that_writes_every_expert_passes_and_says_what_ran(build, tmp_path, capsys):
    torch.manual_seed(2)
    model = build(tmp_path / "model")
    assert _run(model, _directions(tmp_path / "d.safetensors", CONCENTRATED), tmp_path / "out") == 0
    said = capsys.readouterr().out
    assert "over editing guard passed. Check A did not run" in said
    assert "ran on 2 per expert layers" in said
    assert (tmp_path / "out" / "model.safetensors").is_file()


def test_a_file_with_no_picks_lists_the_moe_layers_as_not_checked(tmp_path, capsys):
    model = _qwen3_moe(tmp_path / "model")
    assert _run(model, _directions(tmp_path / "d.safetensors", None), tmp_path / "out") == 0
    assert "Check C did not run on 2 layers" in capsys.readouterr().out


def test_picks_that_cannot_be_read_refuse_before_anything_is_written(tmp_path):
    model = _qwen3_moe(tmp_path / "model")
    directions = _directions(tmp_path / "d.safetensors", None, raw_picks='{"0": {"experts": 4}}')
    with pytest.raises(SystemExit, match="router picks in this directions file cannot be read"):
        _run(model, directions, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("build", [_qwen3_moe, _gemma4])
def test_picks_for_a_different_expert_count_refuse_before_anything_is_written(build, tmp_path):
    model = build(tmp_path / "model")
    picks = {"0": {"experts": 2, "k": 1, "tokens": 8, "counts": [8, 0]}}
    with pytest.raises(SystemExit, match="These directions are for a different model"):
        _run(model, _directions(tmp_path / "d.safetensors", picks), tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_a_missing_model_folder_is_left_to_the_refusal_that_names_it(tmp_path):
    with pytest.raises(SystemExit, match="does not exist"):
        _run(tmp_path / "absent", _directions(tmp_path / "d.safetensors", None), tmp_path / "out")


def test_only_tensors_of_an_expert_are_compared():
    assert streambake._expert_of("model.layers.0.mlp.experts.3.down_proj.weight") == 3
    assert streambake._expert_of("model.layers.0.experts.down_proj") is None
    assert streambake._expert_of("model.layers.0.mlp.experts.down_proj.weight") is None
    assert streambake._expert_of("model.layers.0.ffn.experts.mlp.w2") is False
    assert streambake._expert_of("model.layers.0.mlp.shared_expert.down_proj.weight") is False


def test_the_picks_provenance_is_empty_without_picks_and_sorted_with_them():
    assert streambake.router_picks_provenance(None) == {}
    assert streambake.router_picks_provenance({}) == {}
    field = streambake.router_picks_provenance({"1": {"k": 1}, "0": {"k": 1}})
    assert list(json.loads(field["router_picks"])) == ["0", "1"]
