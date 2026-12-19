# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The streamed bake's writer coverage on a real checkpoint: a fused legacy `experts.w2` MoE, and an unnamed stack.

WHAT THIS FILE PINS

1. A Mixtral checkpoint whose expert down projection is stored as one fused legacy tensor named `experts.w2`
   (not `experts.down_proj`). The planner now selects it, so the bake edits it and the coverage report counts
   it under routed expert stacks. Before the fix the planner skipped it, and a declared family was refused by
   the slot check because the declaration says two writers per layer.
2. An expert stack under a name nothing recognises, with the hidden size on its residual axis. In an undeclared
   family it is warned about and left alone. In a declared family the bake is refused by name and writes nothing.

Every test builds a tiny checkpoint on the CPU from transformers' Mixtral. No download, no GPU. The tensor names
are read from the model rather than assumed, so a transformers release that moves the MoE block is caught here
as a fixture failure, not as a wrong result.
"""
import json

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file
from test_smoke_architectures import _mixtral

from senbonzakura import streambake, writers

HIDDEN = 32
LAYERS = 2


def _state():
    """Mixtral's own state dict, with each expert down projection renamed to the legacy fused `experts.w2`.

    Returns the state, the config, and the renamed names in layer order. The names are taken from the model, so
    the router and the MoE block are found by the same prefix the expert stack sits under.
    """
    torch.manual_seed(11)
    model = _mixtral(hidden=HIDDEN, layers=LAYERS)
    state = {}
    renamed = []
    for name, value in model.state_dict().items():
        key = name
        if name.endswith(".experts.down_proj"):
            key = name[: -len("down_proj")] + "w2"
            renamed.append(key)
        state[key] = value.detach().clone().to(torch.bfloat16).contiguous()
    assert len(renamed) == LAYERS, (
        f"the fixture found {len(renamed)} expert down projections to rename, not {LAYERS}; "
        f"the transformers Mixtral layout has moved")
    return state, model.config.to_dict(), renamed


def _router(w2_name):
    return w2_name.replace(".experts.w2", ".gate.weight")


def _folder(tmp_path, state, config):
    folder = tmp_path / "mixtral-w2"
    folder.mkdir()
    config = dict(config, torch_dtype="bfloat16")
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    save_file(state, str(folder / "model.safetensors"), metadata={"format": "pt"})
    return folder


def _directions(seed=5):
    arr = np.zeros((LAYERS + 1, 1, HIDDEN), dtype=np.float32)
    rng = np.random.default_rng(seed)
    for position in range(LAYERS + 1):
        v = rng.standard_normal(HIDDEN).astype(np.float32)
        arr[position, 0] = v / np.linalg.norm(v)
    return arr


def _tensors(folder):
    return load_file(str(folder / "model.safetensors"))


def test_a_fused_legacy_w2_stack_is_planned_edited_and_counted_as_routed(tmp_path):
    state, config, w2s = _state()
    folder = _folder(tmp_path, state, config)
    before = _tensors(folder)
    lines = []

    report = streambake.bake(str(folder), _directions(), log=lines.append)

    groups = report["coverage"]["groups"]
    assert groups[writers.GROUP_ROUTED]["present"] == LAYERS
    assert groups[writers.GROUP_ROUTED]["edited"] == LAYERS
    assert groups[writers.GROUP_ATTENTION]["present"] == LAYERS
    assert groups[writers.GROUP_ATTENTION]["edited"] == LAYERS
    assert report["coverage"]["unclassified"] == 0
    assert report["coverage"]["routers"] == LAYERS

    after = _tensors(folder)
    for w2, gate in ((w, _router(w)) for w in w2s):
        assert not torch.equal(after[w2], before[w2]), f"the fused expert stack {w2} was not edited"
        assert torch.equal(after[gate], before[gate]), "the router is a reader and must not be edited"
    assert any("residual writers by group" in line for line in lines)
    assert any("routed expert stack: 2 of 2 tensor(s)" in line for line in lines)


def _stray(w2s):
    return w2s[0].replace(".experts.w2", ".experts.proj_out")


def test_an_unnamed_stack_in_an_undeclared_family_is_warned_about_and_left_alone(tmp_path):
    state, config, w2s = _state()
    stray = _stray(w2s)
    state[stray] = state[w2s[0]].clone()
    config = dict(config, model_type="mixtral_undeclared_for_this_test")
    folder = _folder(tmp_path, state, config)
    before = _tensors(folder)
    lines = []

    report = streambake.bake(str(folder), _directions(), log=lines.append)

    assert report["coverage"]["unclassified"] == 1
    assert report["coverage"]["unclassified_examples"] == [f"layer 0 {stray}"]
    assert any("WARNING: 1 tensor(s)" in line and stray in line for line in lines)
    assert torch.equal(_tensors(folder)[stray], before[stray]), "an unrecognised stack must not be edited"


def test_an_unnamed_stack_in_a_declared_family_refuses_the_bake_and_writes_nothing(tmp_path):
    state, config, w2s = _state()
    stray = _stray(w2s)
    state[stray] = state[w2s[0]].clone()
    folder = _folder(tmp_path, state, config)
    before = _tensors(folder)
    files_before = {p.name: p.read_bytes() for p in folder.iterdir()}

    with pytest.raises(streambake.StreamBakeError, match=r"layer 0 " + stray.replace(".", r"\.")):
        streambake.bake(str(folder), _directions(), log=lambda _m: None)

    assert {p.name: p.read_bytes() for p in folder.iterdir()} == files_before, "a refused bake must write nothing"
    assert torch.equal(_tensors(folder)[stray], before[stray])


@pytest.mark.parametrize("threshold", [0.5, 1.0])
def test_a_fully_edited_checkpoint_passes_at_any_threshold_up_to_the_whole_group(tmp_path, threshold, monkeypatch):
    state, config, _w2s = _state()
    folder = _folder(tmp_path, state, config)
    monkeypatch.setattr(writers, "COVERAGE_THRESHOLD", threshold)
    report = streambake.bake(str(folder), _directions(), log=lambda _m: None)
    assert report["coverage"]["groups"][writers.GROUP_ROUTED]["edited"] == LAYERS
