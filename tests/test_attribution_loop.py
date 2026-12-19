# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Looped (weight shared, re executed) blocks: detection, per execution ablation, the edit note,
the mHC refusal, and the cost that follows executions rather than layers.

The synthetic model here is plain PyTorch and runs no remote code. One block (index 2) is re
executed, so it runs twice per token, exactly the shape SenseNova Loop declares, without the mHC
two stream mixing that makes that model's residual stream ambiguous.
"""
import pytest
import torch
from test_attribution_hf import StubTok
from torch import nn

from senbonzakura import attribution as A
from senbonzakura import attribution_hf as H
from senbonzakura import attribution_run as R

W = 8


class _Add(nn.Module):
    def forward(self, hidden_states):
        out = hidden_states.clone()
        out[..., 0] += 1.0
        return out


class _Pass(nn.Module):
    """Writes a different amount on each visit, so pass 0 and pass 1 are distinguishable."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, hidden_states):
        out = hidden_states.clone()
        out[..., 0] += float(self.calls + 1)
        self.calls += 1
        return out


class LoopModel(nn.Module):
    """Layers 0, 1, 2, 2 (re executed), 3: four physical blocks, five executions."""

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([_Add(), _Add(), _Pass(), _Add()])
        self.config = {"loop_settings": {"start": 2, "end": 3, "counts": [2]}}
        self.register_parameter("anchor", nn.Parameter(torch.zeros(1)))

    def forward(self, input_ids=None):
        h = torch.zeros(1, 1, W) if input_ids is None else torch.zeros(1, input_ids.shape[-1], W)
        h = self.layers[0](h)
        h = self.layers[1](h)
        h = self.layers[2](h)   # pass 0
        h = self.layers[2](h)   # pass 1
        return self.layers[3](h)


def _run(layers):
    h = torch.zeros(1, 1, W)
    h = layers[0](h)
    h = layers[1](h)
    h = layers[2](h)
    h = layers[2](h)
    return layers[3](h)


# ---------------------------------------------------------------------------------- detection

def test_detection_counts_forward_calls_and_records_the_execution_order():
    model = LoopModel()
    order, counts, looped = H.detect_executions(model, model.layers)
    assert order == (0, 1, 2, 2, 3)
    assert counts == (1, 1, 2, 1)
    assert looped is True


def test_detection_sees_a_plain_model_as_running_each_block_once():
    plain = nn.ModuleList([_Add(), _Add()])
    holder = nn.Module()
    holder.layers = plain
    holder.register_parameter("anchor", nn.Parameter(torch.zeros(1)))

    def forward(self, input_ids=None):
        h = torch.zeros(1, 2, W)
        h = self.layers[0](h)
        return self.layers[1](h)
    holder.forward = forward.__get__(holder)
    order, counts, looped = H.detect_executions(holder, holder.layers)
    assert order == (0, 1) and counts == (1, 1) and looped is False


def test_loop_settings_are_read_from_a_config_or_a_dict():
    assert H.loop_settings({"loop_settings": {"start": 4, "end": 28, "counts": [2]}}) == (4, 28, (2,))
    assert H.loop_settings({}) is None
    assert H.loop_settings({"loop_settings": {"start": 4}}) is None


def test_the_execution_plan_matches_the_sensenova_loop_shape():
    plan = H.execution_plan(4, 28, (2,), 32)
    assert len(plan) == 56
    assert plan[:4] == (0, 1, 2, 3)
    assert plan[4:28] == tuple(range(4, 28))        # first visit
    assert plan[28:52] == tuple(range(4, 28))       # second visit
    assert plan[52:] == (28, 29, 30, 31)


def test_the_execution_count_counts_executions_not_layers():
    assert H.execution_count(32, (4, 28, (2,))) == 56
    assert H.execution_count(32, None) == 32


# ------------------------------------------------------------------------- per execution ablation

def _axis0():
    d = torch.zeros(W)
    d[0] = 1.0
    return d


def test_ablating_a_looped_layer_on_one_pass_only_removes_that_pass():
    model = LoopModel()
    d = _axis0()
    with A.ablating(model.layers, d, [2], passes={2: {0}}):
        out = _run(model.layers)
    # Block 2 pass 0 wrote +1 (removed), pass 1 wrote +2 (kept): 1+1+0+2+1 = 5.
    assert float(out[0, 0, 0]) == pytest.approx(5.0)


def test_ablating_the_other_pass_removes_the_other_write():
    model = LoopModel()
    d = _axis0()
    with A.ablating(model.layers, d, [2], passes={2: {1}}):
        out = _run(model.layers)
    # Block 2 pass 0 wrote +1 (kept), pass 1 wrote +2 (removed): 1+1+1+0+1 = 4.
    assert float(out[0, 0, 0]) == pytest.approx(4.0)


def test_ablating_without_passes_removes_every_pass_like_a_weight_edit():
    model = LoopModel()
    d = _axis0()
    with A.ablating(model.layers, d, [2]):
        out = _run(model.layers)
    # Both passes removed: 1+1+0+0+1 = 3.
    assert float(out[0, 0, 0]) == pytest.approx(3.0)


def test_a_non_looped_block_is_unchanged_by_naming_its_only_pass():
    # A block that runs once behaves identically whether every pass is named or the default is used.
    layers = nn.ModuleList([_Add()])
    d = _axis0()
    plain = []
    named = []
    with A.ablating(layers, d, [0]):
        plain.append(layers[0](torch.zeros(1, 1, W))[0, 0, 0].item())
    with A.ablating(layers, d, [0], passes={0: {0}}):
        named.append(layers[0](torch.zeros(1, 1, W))[0, 0, 0].item())
    assert plain == named == [0.0]


# ----------------------------------------------------------------------- the edit note and refusal

def test_the_loop_record_names_the_looped_layers_and_the_note():
    model = type("M", (), {"config": {"loop_settings": {"start": 4, "end": 28, "counts": [2]}}})()
    record = R._loop_record(model, 32)
    assert record["start"] == 4 and record["end"] == 28 and record["executions"] == 56
    assert record["execution_order"][:4] == [0, 1, 2, 3]
    assert "acts on every pass" in record["note"]


def test_a_looped_model_with_an_mhc_two_stream_section_is_no_longer_refused():
    class MHCLoop(LoopModel):
        def __init__(self):
            super().__init__()
            self.config = {"loop_settings": {"start": 2, "end": 3, "counts": [2]},
                           "mhc": {"start": 2, "end": 3, "streams": 2}}

    # The stream axis is not present in this model's hooked outputs (it is a single stream
    # loop), but the config alone must not make the measure refuse any more.
    H.HFSubject(MHCLoop(), StubTok(), log=lambda *_: None)


def test_a_plain_looped_model_is_not_refused():
    H.HFSubject(LoopModel(), StubTok(), log=lambda *_: None)
