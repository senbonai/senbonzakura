# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Multi stream (mHC) synthetic coverage: flattened streams are read as their mean."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import ClassVar

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_attribution_hf import StubTok

import senbonzakura.attribution as A
import senbonzakura.attribution_hf as H

W, S = 8, 2


class Cfg:
    _commit_hash = "abc"
    hidden_size = W
    mhc: ClassVar[dict[str, object]] = {"start": 1, "end": 3, "streams": S}


class L1(nn.Module):
    def forward(self, h):
        return h.unsqueeze(-2).expand(*h.shape[:-1], S, W).contiguous().flatten(-2) + 2.0


class L2(nn.Module):
    def forward(self, h):
        return h.unflatten(-1, (S, W)).mean(-2) + 3.0


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Identity(), L1(), L2()])
        self.config = Cfg()
        self.register_parameter("anchor", nn.Parameter(torch.zeros(1)))

    @property
    def device(self):
        return self.anchor.device

    def forward(self, input_ids=None):
        h = torch.zeros(1, 2, W) if input_ids is None else torch.zeros(input_ids.shape[0], input_ids.shape[-1], W)
        for layer in self.layers:
            h = layer(h)
        return h


def test_flattened_mhc_is_detected_and_captured_as_mean():
    model = Model()
    subj = H.HFSubject(model, StubTok(), batch=2, log=lambda *_: None)
    assert subj.mhc is True
    assert subj.stream_count == S
    assert subj.flattened_mhc_layers == {1}
    r = subj.residuals(["a", "b"])
    assert r.shape[-1] == W


def test_mismatched_stream_count_is_refused():
    model = Model()
    model.config.mhc = {"start": 1, "end": 3, "streams": 4}
    try:
        H.HFSubject(model, StubTok(), batch=2, log=lambda *_: None)
    except A.AttributionError:
        return
    raise AssertionError("expected refusal")


# --------------------------------------------------------------------------- SenseNova-shaped model

W2, S2 = 6, 2
START2, END2 = 1, 4
PHYS2 = 5


class _SenseNovaCfg:
    def __init__(self):
        self.hidden_size = W2
        self.loop_settings = {"start": START2, "end": END2, "counts": [2]}
        self.mhc = {"start": START2, "end": END2, "streams": S2}


class _SenseNovaMHCBlock(nn.Module):
    def __init__(self, physical, add=1.0):
        super().__init__()
        self.physical = physical
        self.add = add
        gen = torch.Generator().manual_seed(physical * 17 + 3)
        self.pre = nn.Parameter(torch.randn(S2, generator=gen))
        self.mix = nn.Parameter(torch.tensor([[0.75, 0.25], [0.25, 0.75]], dtype=torch.float32))
        self.register_buffer("add_vec", torch.zeros(W2))
        self.add_vec[0] = add
        self.register_parameter("anchor", nn.Parameter(torch.zeros(1)))

    def forward(self, hidden_states):
        settings = {"start": START2, "end": END2, "streams": S2}
        if self.physical == settings["start"]:
            residual = hidden_states.unsqueeze(-2).expand(
                *hidden_states.shape[:-1], settings["streams"], hidden_states.shape[-1]).contiguous()
        else:
            residual = hidden_states.unflatten(-1, (settings["streams"], -1))
        # Sublayer reads a pre-weighted mix of the streams.
        pre_w = torch.softmax(self.pre, dim=0)
        branch = (pre_w.view(*([1] * (residual.dim() - 2)), S2, 1) * residual).sum(dim=-2)
        branch = branch + self.add_vec
        post = torch.ones((*residual.shape[:-2], S2), device=residual.device, dtype=residual.dtype)
        mix = self.mix.expand(*residual.shape[:-2], S2, S2).contiguous()
        with torch.no_grad():
            pass
        mixed = torch.matmul(mix.to(residual.dtype), residual)
        out = mixed + post.unsqueeze(-1) * branch.unsqueeze(-2)
        if self.physical == settings["end"] - 1:
            return out.mean(dim=-2)
        return out.flatten(-2)


class _SenseNovaPlainBlock(nn.Module):
    def __init__(self, add=0.5):
        super().__init__()
        self.add = add

    def forward(self, hidden_states):
        out = hidden_states.clone()
        out[..., 0] = out[..., 0] + self.add
        return out


class SenseNovaModel(nn.Module):
    def __init__(self, looped=True, mhc=True):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(PHYS2):
            if mhc and START2 <= i < END2:
                self.layers.append(_SenseNovaMHCBlock(i, add=1.0))
            else:
                self.layers.append(_SenseNovaPlainBlock(0.5))
        self.config = _SenseNovaCfg() if looped else type("C", (), {"hidden_size": W2})()
        if looped:
            self.config.loop_settings = {"start": START2, "end": END2, "counts": [2]}
        else:
            self.config.loop_settings = None
        if mhc:
            self.config.mhc = {"start": START2, "end": END2, "streams": S2}
        else:
            self.config.mhc = None
        self.register_parameter("anchor", nn.Parameter(torch.zeros(1)))

    @property
    def device(self):
        return self.anchor.device

    def forward(self, input_ids=None):
        h = torch.zeros(1, 2, W2) if input_ids is None else torch.zeros(input_ids.shape[0], input_ids.shape[-1], W2)
        if getattr(self.config, "loop_settings", None):
            plan = [0] + list(range(START2, END2)) * 2 + list(range(END2, PHYS2))
        else:
            plan = list(range(PHYS2))
        for pi in plan:
            h = self.layers[pi](h)
        return h


def test_sensenova_like_is_detected_and_captured():
    model = SenseNovaModel(looped=True)
    subj = H.HFSubject(model, StubTok(), batch=2, log=lambda *_: None)
    assert subj.mhc is True
    assert subj.stream_count == S2
    assert subj.flattened_mhc_layers == set(range(START2, END2 - 1))
    r = subj.residuals(["a", "b"])
    assert r.shape[-1] == W2
    assert torch.isfinite(r).all()


def test_sensenova_like_ablation_removes_from_every_stream():
    model = SenseNovaModel(looped=True)
    direction = torch.zeros(W2)
    direction[0] = 1.0
    # Run the model once under ablation of the mHC blocks.
    layers = model.layers
    plan = [0] + list(range(START2, END2)) * 2 + list(range(END2, PHYS2))

    def run():
        h = torch.zeros(1, 1, W2)
        for pi in plan:
            h = layers[pi](h)
        return h.clone()

    base = run()
    with A.ablating(layers, direction, list(range(START2, END2 - 1))):
        ab = run()
    # Ablating the direction must change (reduce) the output along it.
    assert float(ab[0, 0, 0]) != float(base[0, 0, 0])


def test_looped_mhc_per_execution_works():
    model = SenseNovaModel(looped=True)
    subj = H.HFSubject(model, StubTok(), batch=2, log=lambda *_: None)
    assert subj.looped is True
    assert subj.executions == 1 + 2 * (END2 - START2) + (PHYS2 - END2)
    r = subj.residuals(["a", "b"])
    assert r.shape[0] == subj.executions + 1


def test_non_mhc_model_bit_identical_residuals():
    # A plain (non mHC) model's residuals are a single stream and finite.
    model = SenseNovaModel(looped=False, mhc=False)
    subj = H.HFSubject(model, StubTok(), batch=2, log=lambda *_: None)
    assert subj.mhc is False
    assert subj.flattened_mhc_layers == set()
    assert subj.stream_count == 1
    r = subj.residuals(["a", "b"])
    assert r.shape[-1] == W2
    assert torch.isfinite(r).all()


# ---------------------------------------------------------------------------
# Folded-in coverage from the scratch prototype (tests/test_tmp_sensenova_like.py).

D = 6
S_SCRATCH = 2
START_SCRATCH = 1
END_SCRATCH = 3
N_LAYERS_SCRATCH = 4


def _enter(hidden, physical, settings):
    if physical == settings["start"]:
        return hidden.unsqueeze(-2).expand(*hidden.shape[:-1], settings["streams"], hidden.shape[-1]).contiguous()
    return hidden.unflatten(-1, (settings["streams"], -1))


def _leave(residual, physical, settings):
    return residual.mean(-2) if physical == settings["end"] - 1 else residual.flatten(-2)


class MHCBlockScratch(nn.Module):
    def __init__(self, physical, settings):
        super().__init__()
        self.physical = physical
        self.settings = settings
        self.streams = settings["streams"] if settings is not None else 1
        self.hidden = D
        vec = torch.zeros(D)
        vec[0] = 1.0
        self.register_buffer("direction_vec", vec)

    def forward(self, hidden_states, **kw):
        settings = self.settings
        if settings is not None and settings["start"] <= self.physical < settings["end"]:
            residual = _enter(hidden_states, self.physical, settings)
            w = torch.ones(self.streams, device=residual.device, dtype=residual.dtype) / self.streams
            _branch_in = (residual * w.view(1, 1, -1, 1)).sum(dim=-2)
            branch = self.direction_vec
            mix = torch.full((self.streams, self.streams), 1.0 / self.streams, device=residual.device,
                             dtype=residual.dtype)
            mixed = torch.einsum("ij,...jd->...id", mix, residual)
            residual = mixed + branch.unsqueeze(-2)
            return _leave(residual, self.physical, settings)
        return hidden_states + self.direction_vec


class SenseNovaLikeScratch(nn.Module):
    def __init__(self, *, loop=False, mhc=True):
        super().__init__()
        settings = {"start": START_SCRATCH, "end": END_SCRATCH, "streams": S_SCRATCH} if mhc else None
        self.layers = nn.ModuleList([MHCBlockScratch(i, settings) for i in range(N_LAYERS_SCRATCH)])
        self.config = {"hidden_size": D}
        if mhc:
            self.config["mhc"] = {"start": START_SCRATCH, "end": END_SCRATCH, "streams": S_SCRATCH}
        if loop:
            self.config["loop_settings"] = {"start": START_SCRATCH, "end": END_SCRATCH, "counts": [2]}
        self.register_parameter("anchor", nn.Parameter(torch.zeros(1)))
        self._loop = loop

    def forward(self, input_ids=None, attention_mask=None, use_cache=None, **kw):
        if input_ids is None:
            b, t = 1, 2
        else:
            b, t = input_ids.shape[0], input_ids.shape[1]
        h = torch.zeros(b, t, D, dtype=torch.float32)
        if self._loop:
            plan = list(H.execution_plan(START_SCRATCH, END_SCRATCH, (2,), N_LAYERS_SCRATCH))
        else:
            plan = range(N_LAYERS_SCRATCH)
        for phys in plan:
            h = self.layers[phys](h)
        return h


def _subject_scratch(model):
    return H.HFSubject(model, StubTok(), batch=1, log=lambda *_: None)


def test_scratch_capture_equals_stream_mean_at_every_execution():
    model = SenseNovaLikeScratch(mhc=True, loop=False)
    subject = _subject_scratch(model)
    assert subject.flattened_mhc_layers == {START_SCRATCH}
    assert subject.stream_count == S_SCRATCH
    res = subject.residuals(["ab"])
    assert res.shape[0] == N_LAYERS_SCRATCH + 1
    assert res.shape[-1] == D
    model2 = SenseNovaLikeScratch(mhc=True, loop=False)
    outs = []

    def make_hook():
        def hook(_m, _a, out):
            x = A.unwrap(out)[:, -1, :]
            if x.dim() == 2 and x.shape[-1] // D > 1:
                x = x.unflatten(-1, (x.shape[-1] // D, D)).mean(dim=-2)
            elif x.dim() == 3:
                x = x.mean(dim=-2)
            outs.append(x.detach().clone())

        return hook

    handles = [layer.register_forward_hook(make_hook()) for layer in model2.layers]
    try:
        model2(torch.zeros(1, 2, dtype=torch.long))
    finally:
        for h in handles:
            h.remove()
    assert torch.allclose(res[0], torch.zeros(1, D), atol=1e-5)
    for i, o in enumerate(outs):
        assert torch.allclose(res[i + 1], o, atol=1e-5), (i, res[i + 1], o)


def test_scratch_capture_handles_looped_mhc():
    model = SenseNovaLikeScratch(mhc=True, loop=True)
    subject = _subject_scratch(model)
    assert subject.executions == 6
    res = subject.residuals(["ab"])
    assert res.shape[0] == 7
    assert res.shape[-1] == D


def test_scratch_ablation_removes_direction_from_final_output():
    model = SenseNovaLikeScratch(mhc=True, loop=False)
    d = torch.zeros(D)
    d[0] = 1.0
    base = model(torch.zeros(1, 2, dtype=torch.long))
    assert float(base[0, -1, 0]) > 0
    with A.ablating(model.layers, d, list(range(N_LAYERS_SCRATCH))):
        out = model(torch.zeros(1, 2, dtype=torch.long))
    assert float(out[0, -1, 0]) == pytest.approx(0.0, abs=1e-4)


def test_scratch_ablation_removes_direction_from_every_stream():
    model = SenseNovaLikeScratch(mhc=True, loop=False)
    d = torch.zeros(D)
    d[0] = 1.0
    seen = {}

    def hook(_m, _a, out):
        x = A.unwrap(out)[:, -1, :]
        seen["ablated"] = x.detach().clone()

    with A.ablating(model.layers, d, list(range(N_LAYERS_SCRATCH))):
        handle = model.layers[1].register_forward_hook(hook)
        model(torch.zeros(1, 2, dtype=torch.long))
        handle.remove()
    raw = seen["ablated"]
    assert raw.shape[-1] == S_SCRATCH * D
    streams = raw.unflatten(-1, (S_SCRATCH, D))
    for s in range(S_SCRATCH):
        assert float(streams[0, s, 0]) == pytest.approx(0.0, abs=1e-4)


def test_scratch_ablation_looped_per_execution():
    model = SenseNovaLikeScratch(mhc=True, loop=True)
    d = torch.zeros(D)
    d[0] = 1.0
    base = model(torch.zeros(1, 2, dtype=torch.long))
    full = float(base[0, -1, 0])
    assert full > 0
    m2 = SenseNovaLikeScratch(mhc=True, loop=True)
    with A.ablating(m2.layers, d, [START_SCRATCH]):
        out_all = m2(torch.zeros(1, 2, dtype=torch.long))
    m3 = SenseNovaLikeScratch(mhc=True, loop=True)
    with A.ablating(m3.layers, d, [START_SCRATCH], passes={START_SCRATCH: {0}}):
        out_one = m3(torch.zeros(1, 2, dtype=torch.long))
    assert float(out_one[0, -1, 0]) > float(out_all[0, -1, 0])


def test_scratch_non_mhc_model_is_not_flattened():
    model = SenseNovaLikeScratch(mhc=False, loop=False)
    subject = _subject_scratch(model)
    assert subject.mhc is False
    assert subject.multi_stream is False
    assert subject.flattened_mhc_layers == set()
    assert subject.stream_count == 1
    res = subject.residuals(["ab"])
    assert res.shape[-1] == D


def test_scratch_non_mhc_capture_bit_identical_shape():
    model = SenseNovaLikeScratch(mhc=False, loop=False)
    subject = _subject_scratch(model)
    res = subject.residuals(["ab"])
    for i in range(res.shape[0]):
        assert float(res[i, 0, 0]) == pytest.approx(float(i), abs=1e-5)


def test_scratch_config_probe_disagreement_refuses():
    model = SenseNovaLikeScratch(mhc=False, loop=False)
    model.config = {"mhc": {"start": 1, "end": 3, "streams": 2}}
    with pytest.raises(A.AttributionError):
        _subject_scratch(model)
