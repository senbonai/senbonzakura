# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The meta-device refusal must accept an accelerate offload and still refuse a real gap.

accelerate's CPU and disk offload leave the module's parameters on `meta` and keep the values in the
module's hook weights map. The forward pass resolves them from there, so the model is sound. These
tests build that state with the real `cpu_offload` and `dispatch_model`, and check the refusal lets
it through. A meta tensor that no hook can supply is still refused.
"""
import torch
from torch import nn

from senbonzakura import loadreport


class _TwoLayers(nn.Module):
    def __init__(self):
        super().__init__()
        self.l0 = nn.Linear(8, 8)
        self.l1 = nn.Linear(8, 8)

    def forward(self, x):
        return self.l1(self.l0(x))


def test_a_real_cpu_offload_is_not_refused_and_still_runs():
    from accelerate import cpu_offload
    model = _TwoLayers()
    cpu_offload(model, execution_device="cpu")
    assert loadreport.meta_tensors(model) == []
    assert loadreport.meta_refusal("org/two-layers", model) is None
    assert model(torch.randn(2, 8)).shape == (2, 8)


def test_a_real_disk_offload_is_not_refused(tmp_path):
    from accelerate import dispatch_model
    from conftest import TinyModel
    model = TinyModel(H=8, NL=4, V=16)
    device_map = {f"model.layers.{i}": ("disk" if i == 0 else "cpu") for i in range(4)}
    device_map["lm_head"] = "cpu"
    dispatched = dispatch_model(model, device_map=device_map,
                                offload_dir=str(tmp_path / "offload"), main_device="cpu")
    assert dispatched.model.layers[0].self_attn.o_proj.weight.is_meta
    assert loadreport.meta_refusal("org/disk", dispatched) is None


def test_a_meta_tensor_with_no_hook_is_still_refused():
    model = _TwoLayers()
    model.l1.weight = nn.Parameter(torch.empty(8, 8, device="meta"), requires_grad=False)
    assert loadreport.meta_tensors(model) == ["l1.weight"]
    said = loadreport.meta_refusal("org/gap", model)
    assert said is not None and "on meta: l1.weight" in said


def test_a_hook_whose_map_lacks_the_name_does_not_excuse_the_tensor():
    from accelerate import cpu_offload
    model = _TwoLayers()
    cpu_offload(model, execution_device="cpu")
    model.l1._hf_hook.weights_map.dataset.pop("l1.weight")
    assert loadreport.meta_tensors(model) == ["l1.weight"]
    assert "on meta: l1.weight" in loadreport.meta_refusal("org/gap", model)


def test_the_loadreport_docstring_carries_no_dated_internal_reference():
    """Found 2026-11-04: the module and the meta refusal named dated internal items in a public docstring."""
    import re
    assert not re.search(r"\b20\d\d-\d\d-\d\d\b", loadreport.__doc__ or "")
    assert not re.search(r"\b20\d\d-\d\d-\d\d\b", loadreport.meta_refusal.__doc__ or "")
