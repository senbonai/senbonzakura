# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The inspection tool's guard must pass with the convolution path and refuse without it.

The control arm is only a deliberate choice if both directions are reported, so this drives the
tool's main() with a fake model and records what the guard was asked. The heavy imports (torch,
transformers, the engine's model modules) are replaced for the duration of each test, so this
runs without weights, a GPU or a model download.
"""
from __future__ import annotations

import importlib.util
import pathlib
import sys
import types
from types import SimpleNamespace

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "dev" / "inspect_model.py"


class _Writer:
    shape = (4, 4)


class _Layer:
    def __init__(self, conv):
        self.conv = conv


def _fake_engine_cli(calls):
    cli = types.ModuleType("senbonzakura.cli")
    cli._decoder_layers = lambda model: model.layers
    cli._conv_outproj = lambda layer: object() if layer.conv else None
    cli.layer_attn_writers = lambda layer: [_Writer()]
    cli.layer_downproj = lambda layer: [("dense", object())]

    def refuse_unrecognised_writers(layers, hidden, ablate_conv):
        calls.append(ablate_conv)
        convs = sum(1 for layer in layers if layer.conv)
        if ablate_conv is False and convs:
            raise ValueError(f"{convs} of {len(layers)} layers carry a convolution writer")

    cli.refuse_unrecognised_writers = refuse_unrecognised_writers
    return cli


def _run(monkeypatch, tmp_path, layers, layer_types, decode=None, attn=None, downproj=None):
    calls = []
    cli = _fake_engine_cli(calls)
    if decode is not None:
        cli._decoder_layers = decode
    if attn is not None:
        cli.layer_attn_writers = attn
    if downproj is not None:
        cli.layer_downproj = downproj
    package = types.ModuleType("senbonzakura")
    package.cli = cli
    safeweights = types.ModuleType("senbonzakura.safeweights")
    safeweights.load_pretrained_model = lambda cls, path, **kw: SimpleNamespace(layers=layers)
    torch = types.ModuleType("torch")
    torch.bfloat16 = "bf16"
    transformers = types.ModuleType("transformers")
    transformers.AutoConfig = SimpleNamespace(from_pretrained=lambda path, **kw: SimpleNamespace(
        model_type="fake", hidden_size=4, num_hidden_layers=len(layers), layer_types=layer_types))
    transformers.AutoModelForCausalLM = object
    for name, module in {"torch": torch, "transformers": transformers,
                         "senbonzakura": package, "senbonzakura.cli": cli,
                         "senbonzakura.safeweights": safeweights}.items():
        monkeypatch.setitem(sys.modules, name, module)

    spec = importlib.util.spec_from_file_location("inspect_model_under_test", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    code = module.main([str(tmp_path)])
    return code, calls


def test_a_convolution_model_passes_with_the_path_and_is_refused_without_it(
        monkeypatch, tmp_path, capsys):
    layers = [_Layer(conv=True), _Layer(conv=False)]
    code, calls = _run(monkeypatch, tmp_path, layers, ["conv", "full_attention"])
    out = capsys.readouterr().out
    assert code == 0
    assert calls == [True, False], "the guard was not run in both directions"
    assert "passes with the convolution path included" in out
    assert "refuses without it, naming 1 layer(s)" in out


def test_a_model_without_convolutions_says_there_was_nothing_to_refuse(
        monkeypatch, tmp_path, capsys):
    layers = [_Layer(conv=False), _Layer(conv=False)]
    code, calls = _run(monkeypatch, tmp_path, layers, ["full_attention", "full_attention"])
    out = capsys.readouterr().out
    assert code == 0 and calls == [True, False]
    assert "nothing to refuse without it" in out


def test_a_walker_that_misses_a_layer_fails_loud(monkeypatch, tmp_path, capsys):
    code, calls = _run(monkeypatch, tmp_path, [_Layer(conv=False)], ["full_attention"],
                       decode=lambda model: [])
    assert code == 1 and calls == [], "the guard ran on a walk that had already failed"
    assert "walker found 0 decoder layers" in capsys.readouterr().err


def test_a_layer_with_two_attention_writers_fails_loud(monkeypatch, tmp_path, capsys):
    code, _calls = _run(monkeypatch, tmp_path, [_Layer(conv=False)], ["full_attention"],
                        attn=lambda layer: [_Writer(), _Writer()])
    assert code == 1
    assert "yields 2 attention-position writers, expected 1" in capsys.readouterr().err


def test_a_writer_of_the_wrong_shape_fails_loud(monkeypatch, tmp_path, capsys):
    class _Skewed:
        shape = (4, 3)

    code, _calls = _run(monkeypatch, tmp_path, [_Layer(conv=False)], ["full_attention"],
                        attn=lambda layer: [_Skewed()])
    assert code == 1 and "writer is (4, 3), expected (4, 4)" in capsys.readouterr().err


def test_a_layer_with_no_residual_writing_projection_fails_loud(monkeypatch, tmp_path, capsys):
    code, _calls = _run(monkeypatch, tmp_path, [_Layer(conv=False)], ["full_attention"],
                        downproj=lambda layer: [])
    assert code == 1
    assert "has no residual-writing down-projection" in capsys.readouterr().err


def test_a_convolution_count_that_disagrees_with_the_config_fails_loud(
        monkeypatch, tmp_path, capsys):
    layers = [_Layer(conv=True), _Layer(conv=True)]
    code, _calls = _run(monkeypatch, tmp_path, layers, ["conv", "full_attention"])
    assert code == 1
    assert "found 2 convolution writers, the config declares 1" in capsys.readouterr().err


def test_a_config_without_layer_types_skips_the_cross_check(monkeypatch, tmp_path, capsys):
    code, _calls = _run(monkeypatch, tmp_path, [_Layer(conv=False)], [])
    out = capsys.readouterr().out
    assert code == 0
    assert "matches the config exactly" not in out and "bake reach" in out
