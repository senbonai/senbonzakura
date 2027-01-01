# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The `--layer N` flag: it parses as a whole number, it is refused when it is out of range for the
model, and when it is given the bake edits that one layer and leaves every other layer bit-identical.
"""

import pytest
import torch

from senbonzakura import cli
from senbonzakura import parser as parser_mod


def _per_layer_weights(abl):
    """Each layer's edit targets, grouped by layer index, so a test can say which layers moved."""
    groups = []
    for layer in abl.layers:
        ws = [cli._attn_outproj(layer)]
        for kind, obj in cli.layer_downproj(layer):
            ws += obj if kind == "list" else [obj]
        groups.append([w.detach().clone() for w in ws])
    return groups


def _changed_layers(before, after):
    return [
        idx
        for idx, (b, a) in enumerate(zip(before, after, strict=True))
        if any(not torch.equal(x, y) for x, y in zip(b, a, strict=True))
    ]


def _constructed(base_args, tiny_model, tiny_tok, layer):
    base_args.layer = layer
    abl = cli.Abliterator(base_args, lambda m: None, model=tiny_model, tok=tiny_tok)
    K, H = abl.KMAX, abl.H
    dm = torch.zeros(abl.NL + 1, K, H)
    for li in range(abl.NL + 1):
        q, _ = torch.linalg.qr(torch.randn(H, K))
        dm[li] = q.T[:K]
    abl.dirs_multi = dm.to(torch.bfloat16)
    return abl


def test_the_flag_is_a_whole_number_and_defaults_to_none():
    assert parser_mod.build_parser().parse_args(["--model", "m", "--out", "o"]).layer is None
    parsed = parser_mod.build_parser().parse_args(["--model", "m", "--out", "o", "--layer", "2"])
    assert parsed.layer == 2


@pytest.mark.parametrize("value", ["-1", "1.5", "two"])
def test_the_flag_refuses_a_negative_fraction_or_a_word(value, capsys):
    with pytest.raises(SystemExit):
        parser_mod.build_parser().parse_args(["--model", "m", "--out", "o", "--layer", value])
    assert "--layer" in capsys.readouterr().err


def test_a_layer_outside_the_model_is_refused_with_its_layer_count(base_args, tiny_model, tiny_tok):
    with pytest.raises(SystemExit, match=r"--layer 4 is out of range: this model has 4 layers, numbered 0 to 3"):
        _constructed(base_args, tiny_model, tiny_tok, 4)


def test_the_search_window_collapses_onto_the_one_layer(base_args, tiny_model, tiny_tok):
    abl = _constructed(base_args, tiny_model, tiny_tok, 2)
    assert (abl.lo, abl.hi, abl.only_layer) == (2, 2, 2)


def test_without_the_flag_the_window_is_the_fractional_band(base_args, tiny_model, tiny_tok):
    base_args.layer = None
    abl = cli.Abliterator(base_args, lambda m: None, model=tiny_model, tok=tiny_tok)
    assert abl.only_layer is None
    assert (abl.lo, abl.hi) == (int(abl.NL * base_args.layer_lo), int(abl.NL * base_args.layer_hi))


def test_a_bake_with_the_flag_moves_only_that_layer(base_args, tiny_model, tiny_tok):
    abl = _constructed(base_args, tiny_model, tiny_tok, 1)
    abl.snapshot_weights()
    before = _per_layer_weights(abl)
    abl.bake_pc(2, 1.0, 0.3, 2, 2, 0.8, 0.3, 2, K=2, mode="per_layer")
    moved = _changed_layers(before, _per_layer_weights(abl))
    abl.restore_weights()
    assert moved == [1], f"only layer 1 may change, but these layers changed: {moved}"


def test_a_bake_without_the_flag_reaches_more_than_one_layer(base_args, tiny_model, tiny_tok):
    abl = _constructed(base_args, tiny_model, tiny_tok, None)
    abl.snapshot_weights()
    before = _per_layer_weights(abl)
    abl.bake_pc(2, 1.0, 0.3, 2, 2, 0.8, 0.3, 2, K=2, mode="per_layer")
    moved = _changed_layers(before, _per_layer_weights(abl))
    abl.restore_weights()
    assert len(moved) > 1
