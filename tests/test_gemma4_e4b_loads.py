# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""A Gemma 4 E4B shaped checkpoint loads through the real loader, and nothing is left on `meta`.

The checkpoint is built on disk from a shrunk E4B config, so the real `from_pretrained` runs on it and
nothing is downloaded. The meta check is the load-time form of the open 2026-10-06 defect: a tensor
left on the `meta` device surfaces as a forward-pass failure, and here it is refused by name at load.
"""
from __future__ import annotations

import pytest
import torch
from test_smoke_architectures import _gemma4_e4b

from senbonzakura import cli, loadreport, modelload

transformers = pytest.importorskip("transformers")


@pytest.fixture
def checkpoint(tmp_path):
    torch.manual_seed(0)
    model = _gemma4_e4b()
    out = tmp_path / "gemma4-e4b-shape"
    model.save_pretrained(out, safe_serialization=True)
    return str(out)


def test_a_model_with_a_tensor_on_meta_is_refused_by_name():
    with torch.device("meta"):
        model = torch.nn.Sequential(torch.nn.Linear(2, 2))
    said = loadreport.meta_refusal("org/m", model)
    assert said is not None
    assert "2 tensors on the meta device" in said
    assert "0.weight" in said and "0.bias" in said


def test_a_model_with_real_tensors_is_not_refused():
    assert loadreport.meta_refusal("org/m", torch.nn.Linear(2, 2)) is None
    assert loadreport.meta_tensors(torch.nn.Linear(2, 2)) == []


def test_a_gemma4_e4b_shape_loads_with_nothing_on_meta(checkpoint, monkeypatch):
    monkeypatch.setattr(modelload, "load_tokenizer", lambda *a, **k: object())
    monkeypatch.setattr(modelload, "_refuse_without_the_checker", lambda: None)
    model, _ = cli.load_model_and_tokenizer(checkpoint, device="cpu", log=lambda m: None)
    assert loadreport.meta_tensors(model) == []
    assert len(model.model.language_model.layers) == 4
    assert all(p.device.type == "cpu" for p in model.parameters())
