# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""A layout probe that cannot run is a refusal, never an answer of "not multi stream"."""
from __future__ import annotations

import pytest
import torch
from test_attribution_hf import StubTok
from torch import nn

import senbonzakura.attribution as A
import senbonzakura.attribution_hf as H

W = 8


class Plain(nn.Module):
    """A model whose blocks are ordinary: one tensor in, one tensor out, no stream axis."""

    def __init__(self, blocks):
        super().__init__()
        self.layers = nn.ModuleList(blocks)
        self.register_parameter("anchor", nn.Parameter(torch.zeros(1)))

    @property
    def device(self):
        return self.anchor.device

    def forward(self, input_ids=None):
        h = torch.zeros(1, 2, W)
        for layer in self.layers:
            h = layer(h)
        return h


class Identity(nn.Module):
    def forward(self, h):
        return h


class Unreadable(nn.Module):
    """A block that writes something the probe cannot read as a residual."""

    def forward(self, h):
        return {"hidden": h}


class Broken(nn.Module):
    """A block whose forward fails however it is called."""

    def forward(self, h):
        raise RuntimeError("a fault inside the block")


class Refuses(Plain):
    """A model whose forward fails outright, with or without input ids."""

    def forward(self, input_ids=None):
        raise RuntimeError("the model cannot run")


def test_a_healthy_plain_model_reads_as_single_stream():
    subject = H.HFSubject(Plain([Identity(), Identity()]), StubTok(), batch=2, log=lambda *_: None)
    assert subject.multi_stream is False
    assert subject.stream_count == 1


def test_a_probe_whose_model_cannot_run_raises_by_name_and_does_not_read_as_single_stream():
    model = Refuses([Identity()])
    with pytest.raises(A.AttributionError, match="stream probe could not run"):
        H.detect_streams(model, model.layers)


def test_a_block_whose_output_cannot_be_read_is_refused_by_name_not_counted_as_single_stream():
    model = Plain([Identity(), Unreadable()])
    with pytest.raises(A.AttributionError, match="block 1's output could not be read by the stream probe"):
        H.detect_streams(model, model.layers)


def test_the_flattened_probe_refuses_the_same_way():
    model = Plain([Unreadable()])
    with pytest.raises(A.AttributionError, match="block 0's output could not be read by the flattened stream probe"):
        H.detect_flattened(model, model.layers, W)


def test_a_probe_that_cannot_run_is_raised_on_every_read_of_the_layout_not_once():
    model = Plain([Identity(), Broken()])
    subject = H.HFSubject(model, StubTok(), batch=2, log=lambda *_: None)
    for _ in range(2):
        with pytest.raises(A.AttributionError, match="could not run this model's forward pass"):
            _ = subject.multi_stream


def test_the_execution_count_probe_names_itself_when_it_cannot_run():
    model = Refuses([Identity()])
    with pytest.raises(A.AttributionError, match="execution count probe could not run"):
        H.detect_executions(model, model.layers)
