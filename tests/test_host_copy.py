# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""`host_copy`, the pristine snapshot's copy of one weight.

The snapshot used to clone on the weight's own device and then move the clone. The change under test
makes one transfer instead. These tests pin that the two give the same tensor: the same values, dtype,
shape, strides and device, and a copy that does not share storage with the source. The card path cannot
run on a machine without a card, so that case is skipped there and says so.
"""
import pytest
import torch

from senbonzakura.cli import host_copy


def _reference(W):
    """The form this function replaced, kept here as the thing the new form must equal."""
    return W.detach().clone().to("cpu")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16, torch.int64])
def test_host_copy_matches_the_clone_then_move_form(dtype):
    torch.manual_seed(0)
    W = (torch.randn(6, 5) * 8).to(dtype)
    got, want = host_copy(W), _reference(W)
    assert got.dtype == want.dtype == dtype
    assert got.device == want.device == torch.device("cpu")
    assert got.shape == want.shape
    assert got.stride() == want.stride()
    assert torch.equal(got, want)


def test_host_copy_keeps_the_layout_of_a_transposed_weight():
    torch.manual_seed(1)
    W = torch.randn(4, 7).t()  # non-contiguous: the layout must survive the copy
    got, want = host_copy(W), _reference(W)
    assert got.stride() == want.stride()
    assert torch.equal(got, want)


def test_host_copy_detaches_from_the_autograd_graph():
    W = torch.nn.Parameter(torch.ones(3, 3))
    got = host_copy(W)
    assert got.requires_grad is False
    assert got.grad_fn is None
    assert torch.equal(got, torch.ones(3, 3))


def test_host_copy_does_not_share_storage_with_its_source():
    W = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    got = host_copy(W)
    assert got.data_ptr() != W.data_ptr()
    W.zero_()  # an alias would see this; a copy must not
    assert torch.equal(got, torch.arange(12, dtype=torch.float32).reshape(3, 4))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device on this machine")
def test_host_copy_moves_a_card_weight_to_the_host_with_identical_values():
    W = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
    got = host_copy(W)
    assert got.device.type == "cpu"
    assert got.dtype == torch.bfloat16
    assert torch.equal(got, W.cpu())
