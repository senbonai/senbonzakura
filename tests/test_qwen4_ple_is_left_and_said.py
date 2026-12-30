# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Qwen4's per layer embedding path is left alone, and every record of the edit says so.

Operator ruling Q-1543: the edit is allowed, and the result states plainly that the path is unedited.
"""
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from senbonzakura import cli, marker, streambake, writers

H = 8


class Qwen4MoeTextPLELayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.value_proj = torch.nn.Linear(4, H, bias=False)


class _Attn(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.o_proj = torch.nn.Linear(H, H, bias=False)


class _Mlp(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.down_proj = torch.nn.Linear(16, H, bias=False)


class _Layer(torch.nn.Module):
    def __init__(self, ple):
        super().__init__()
        self.self_attn, self.mlp = _Attn(), _Mlp()
        self.ple = ple


def _layers():
    return [_Layer(None), _Layer(Qwen4MoeTextPLELayer())]


def test_the_ple_path_is_allowed_through_and_named():
    layers = _layers()
    assert cli.refuse_unrecognised_writers(layers, H, log=lambda *_: None) == {}
    assert cli.unedited_paths(layers) == {1: ["ple (Qwen4MoeTextPLELayer)"]}
    note = writers.unedited_note({1: []})
    assert "PLE" in note
    assert "layer(s) 1 is not edited" in note
    assert writers.unedited_note({}) is None


def test_a_different_module_called_ple_is_still_refused():
    other = torch.nn.Module()
    other.value_proj = torch.nn.Linear(4, H, bias=False)
    with pytest.raises(ValueError, match="ple"):
        cli.refuse_unrecognised_writers([_Layer(other)], H, log=lambda *_: None)


def test_the_marker_says_the_model_is_partly_edited_and_why():
    f = marker.fields(version="1", partial_layers={}, unedited_path_layers={1: []})
    assert f["partial"] == "true"
    assert f["unedited_layers"] == "1"
    assert "PLE" in f["warning"]
    both = marker.fields(version="1", partial_layers={0: []}, unedited_path_layers={1: []})
    assert both["unedited_layers"] == "0,1"
    assert "control" in both["warning"]
    assert "PLE" in both["warning"]


def test_the_streamed_result_finds_the_layers_holding_the_path():
    index = SimpleNamespace(layers=[{"model.layers.0.mlp.down_proj.weight": 0},
                                    {"model.layers.1.ple.value_proj.weight": 0}])
    assert streambake._unedited_layers(index) == {1}


def test_the_record_carries_the_note():
    from test_abliteration_record import _build, _run

    rec = _build(run=_run(unedited_paths={1: ["ple (Qwen4MoeTextPLELayer)"]}))
    assert rec["unedited_paths"] == {"1": ["ple (Qwen4MoeTextPLELayer)"]}
    assert "PLE" in rec["unedited_note"]
    assert json.dumps(rec["unedited_note"])
    assert _build()["unedited_note"] is None


def test_loading_a_model_with_the_path_warns_in_the_log(base_args, tiny_model, tiny_tok):
    tiny_model.model.layers[1].ple = Qwen4MoeTextPLELayer()
    lines = []
    run = cli.Abliterator(base_args, lines.append, model=tiny_model, tok=tiny_tok)
    assert list(run.unedited_paths) == [1]
    assert any("WARNING" in line and "PLE" in line for line in lines)


def test_a_streamed_bake_of_a_model_with_the_path_says_so_and_leaves_it(tmp_path):
    from test_streambake_coverage import _directions, _folder, _state

    state, config, _ = _state()
    ple = "model.layers.1.ple.value_proj.weight"
    state[ple] = torch.ones(16, 4, dtype=torch.bfloat16)
    folder = _folder(tmp_path, state, dict(config, model_type="mixtral_undeclared_for_this_test"))
    lines = []

    report = streambake.bake(str(folder), _directions(), log=lines.append)

    assert "layer(s) 1 is not edited" in report["unedited_note"]
    assert any("WARNING" in line and "PLE" in line for line in lines)
    assert torch.equal(load_file(str(folder / "model.safetensors"))[ple], state[ple])
    again = streambake.bake(str(folder), _directions(), log=lines.append)
    assert again["resumed"]
    assert again["unedited_note"] == report["unedited_note"]
