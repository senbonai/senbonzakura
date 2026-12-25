# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""CUDA graphs run only when no hook is attached to the model (decision Q-811), and the run record says why.

These tests need no card: the decision reads the hook tables of a module, and the batching config is built from
transformers' own class. The GPU test that the replies match with graphs on and off is in test_cuda_graph_parity.py.
"""
from __future__ import annotations

import pytest
import torch

from senbonzakura import greedy as G


@pytest.fixture(autouse=True)
def _release_runs_graphs(monkeypatch):
    """The hook rule is tested with the release switch on. The switch itself is tested below."""
    monkeypatch.setattr(G, "CUDA_GRAPHS_RELEASE_OK", True)


def _model():
    return torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2))


def test_with_the_release_switch_off_graphs_are_off_whatever_the_hooks(monkeypatch):
    monkeypatch.setattr(G, "CUDA_GRAPHS_RELEASE_OK", False)
    assert G.cuda_graph_decision(_model()) == (False, "CUDA graphs fail on this transformers release")
    model = _model()
    model[0].register_forward_hook(lambda *_: None)
    assert G.cuda_graph_decision(model) == (False, "CUDA graphs fail on this transformers release")


def test_a_model_with_no_hooks_may_capture_graphs():
    on, why = G.cuda_graph_decision(_model())
    assert on is True
    assert "no hooks are attached" in why


def test_a_forward_hook_turns_graphs_off_and_names_the_module():
    model = _model()
    handle = model[1].register_forward_hook(lambda *_: None)
    on, why = G.cuda_graph_decision(model)
    assert on is False
    assert "1 hook(s) are attached to 1 module(s), the first being 1" in why and "CUDA graphs are off" in why
    handle.remove()
    assert G.cuda_graph_decision(model)[0] is True


@pytest.mark.parametrize("attach", [
    lambda m: m[0].register_forward_pre_hook(lambda *_: None),
    lambda m: m[0].register_forward_hook(lambda *_: None, with_kwargs=True),
    lambda m: m[0].register_forward_pre_hook(lambda *_, **__: None, with_kwargs=True),
    lambda m: m[0].register_full_backward_hook(lambda *_: None),
    lambda m: m[0].register_full_backward_pre_hook(lambda *_: None),
])
def test_every_kind_of_hook_turns_graphs_off(attach):
    model = _model()
    attach(model)
    assert G.cuda_graph_decision(model)[0] is False


def test_hooks_on_several_modules_are_counted_together_and_the_model_itself_is_named():
    model = _model()
    model.register_forward_hook(lambda *_: None)
    model[0].register_forward_hook(lambda *_: None)
    model[0].register_forward_hook(lambda *_: None)
    on, why = G.cuda_graph_decision(model)
    assert on is False
    assert "3 hook(s) are attached to 2 module(s), the first being the model itself" in why


def test_the_batching_config_carries_the_decision_and_async_stays_off():
    assert G._batching_config(0.25, None, True).use_cuda_graph is True
    assert G._batching_config(0.25, None, False).use_cuda_graph is False
    assert G._batching_config(0.25).use_cuda_graph is False
    config = G._batching_config(0.25, 4096, True)
    assert config.use_async_batching is False and config.auto_switch_to_flash is False
    assert config.max_batch_tokens == 4096


def test_the_record_of_a_continuous_run_says_whether_graphs_were_on_and_why():
    engine = G.Engine(G.ENGINE_CONTINUOUS, None)
    assert engine.record()["cuda_graphs"] is False
    assert "has started yet" in engine.record()["why_cuda_graphs"]
    engine.cuda_graphs, engine.why_cuda_graphs = True, "no hooks are attached to the model"
    record = engine.record()
    assert record["cuda_graphs"] is True and record["why_cuda_graphs"] == "no hooks are attached to the model"


def test_the_record_of_a_padded_run_says_there_are_no_graphs():
    record = G.Engine(G.ENGINE_PADDED, "it was asked for (--generation padded)").record()
    assert record["cuda_graphs"] is False
    assert record["why_cuda_graphs"].startswith("padded batches run without continuous batching")
