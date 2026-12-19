# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The float32 decision projection, against a head whose full float32 answer is known by construction."""

import gc
import weakref

import pytest
import torch
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel

from senbonzakura import attribution_hf as H


class _Model(nn.Module):
    def __init__(self, head):
        super().__init__()
        self.head = head

    def get_output_embeddings(self):
        return self.head

    def forward(self, x):
        return self.head(x)


class _NoHeadModel(nn.Module):
    def get_output_embeddings(self):
        return None


def _bf16_head(vocab, *, bias):
    return nn.Linear(6, vocab, bias=bias).to(torch.bfloat16)


def _full_float32(head, hidden):
    return torch.nn.functional.linear(
        hidden.float(), head.weight.float(), None if head.bias is None else head.bias.float()
    )


@pytest.mark.parametrize("bias", [True, False], ids=["with-bias", "no-bias"])
@pytest.mark.parametrize("chunk", [1, 3, 10, 8192], ids=["one-row", "uneven", "exact-vocab", "one-chunk"])
def test_chunked_float32_projection_equals_the_full_projection(monkeypatch, bias, chunk):
    monkeypatch.setattr(H, "DECISION_HEAD_CHUNK_ROWS", chunk)
    torch.manual_seed(0)
    head = _bf16_head(10, bias=bias)
    hidden = torch.randn(2, 6, dtype=torch.bfloat16)
    got = H._float32_logits(head, hidden)
    assert got.dtype == torch.float32
    assert got.shape == (2, 10)
    assert torch.equal(got, _full_float32(head, hidden))


def test_the_decision_precision_hook_returns_float32_inside_and_restores_outside():
    head = nn.Linear(4, 7, bias=True).to(torch.bfloat16)
    model = _Model(head)
    hidden = torch.randn(1, 4, dtype=torch.bfloat16)
    with H.decision_precision(model):
        inside = model(hidden)
    assert inside.dtype == torch.float32
    assert torch.equal(inside, _full_float32(head, hidden))
    assert model(hidden).dtype == torch.bfloat16
    assert not head._forward_hooks


def test_the_decision_precision_hook_is_removed_when_the_decode_raises():
    head = nn.Linear(4, 7, bias=True).to(torch.bfloat16)
    model = _Model(head)
    with pytest.raises(RuntimeError, match="decode failed"), H.decision_precision(model):
        raise RuntimeError("decode failed")
    assert not head._forward_hooks


class _NoMethodModel(nn.Module):
    pass


@pytest.mark.parametrize("model", [_NoHeadModel(), _NoMethodModel()], ids=["head-is-none", "no-method"])
def test_a_model_without_an_output_head_is_refused_with_the_reason(model):
    with pytest.raises(ValueError, match="has no output head"), H.decision_precision(model):
        pass


class _TinyPreTrained(PreTrainedModel):
    """A custom architecture shaped like the sandbox's tiny model: its input embedding is named `embed`, not
    `embed_tokens`, so transformers' get_output_embeddings returns None although lm_head is present.
    """

    config_class = PretrainedConfig

    def __init__(self, config):
        super().__init__(config)
        self.embed = nn.Embedding(16, 6)
        self.lm_head = nn.Linear(6, 16, bias=False)
        self.post_init()


def test_a_custom_architecture_with_an_lm_head_gets_the_float32_hook_on_that_head():
    model = _TinyPreTrained(PretrainedConfig(vocab_size=16))
    assert model.get_output_embeddings() is None
    hidden = torch.randn(1, 6, dtype=torch.float32)
    with H.decision_precision(model):
        inside = model.lm_head(hidden)
    assert inside.dtype == torch.float32
    assert torch.equal(inside, _full_float32(model.lm_head, hidden))
    assert not model.lm_head._forward_hooks


def test_the_head_weight_is_cast_once_per_context_not_per_step(monkeypatch):
    casts = []
    original = H._float32_weight

    def spy(head):
        casts.append(head)
        return original(head)

    monkeypatch.setattr(H, "_float32_weight", spy)
    model = _Model(nn.Linear(4, 7, bias=True).to(torch.bfloat16))
    hidden = torch.randn(1, 4, dtype=torch.bfloat16)
    with H.decision_precision(model):
        for _ in range(5):
            model(hidden)
    assert len(casts) == 1


def test_the_cached_float32_weight_is_released_on_exit(monkeypatch):
    references = []
    original = H._float32_weight

    def spy(head):
        weight = original(head)
        references.append(weakref.ref(weight))
        return weight

    monkeypatch.setattr(H, "_float32_weight", spy)
    model = _Model(nn.Linear(4, 7, bias=True).to(torch.bfloat16))
    hidden = torch.randn(1, 4, dtype=torch.bfloat16)
    with H.decision_precision(model):
        model(hidden)
        assert references[0]() is not None
    gc.collect()
    assert references[0]() is None


def test_the_cached_float32_weight_is_released_when_the_decode_raises(monkeypatch):
    references = []
    original = H._float32_weight

    def spy(head):
        weight = original(head)
        references.append(weakref.ref(weight))
        return weight

    monkeypatch.setattr(H, "_float32_weight", spy)
    model = _Model(nn.Linear(4, 7, bias=True).to(torch.bfloat16))
    hidden = torch.randn(1, 4, dtype=torch.bfloat16)

    def decode():
        with H.decision_precision(model):
            model(hidden)
            raise RuntimeError("decode failed")

    with pytest.raises(RuntimeError, match="decode failed"):
        decode()
    gc.collect()
    assert references[0]() is None
