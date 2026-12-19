# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Does the bake land in the residual stream on a Gemma 4 E4B shape, layer by layer?

The 2026-08-05 failure was a learned-gain norm between an edited writer and the residual stream. The
bake then edited a tensor the stream never saw in the form it was edited, and the run reported success.
Gemma 4 E4B has two such norms per layer: `post_feedforward_layernorm` after the MLP, which the existing
gain fold covers, and `post_per_layer_input_norm` after the per-layer projection, which it may not.

This measures the thing that matters rather than the weights. It runs a real forward pass on a Gemma 4
shape with learned norm gains, reads what each writer adds to the residual at the norm that feeds the
add, and asks how much of that addition still lies along the direction the bake removed from that layer.
A landed edit leaves a small fraction. An edit that did not land leaves nearly all of it, which is the
2026-08-05 shape. Reading each writer at its own norm, rather than differencing whole hidden states, keeps
the upstream layers' changes out of the measurement.
"""
import pytest
import torch
from test_smoke_architectures import FAMILIES, _bake, _build

#: The surviving fraction a landed edit may leave. Each writer's row norms are restored after the
#: projection (norm preservation), so about an eighth of a direction stands on every architecture
#: (test_bake_reach records this). A bound of one half separates that from an edit that did not land.
LANDED_FRACTION = 0.5


def _gains(model):
    """Trained checkpoints have learned, non-uniform norm gains. A uniform gain would hide the defect."""
    gen = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name and p.dim() == 1:
                p.copy_(torch.randn(p.shape, generator=gen) * 0.5)
    return model


@pytest.fixture
def gemma4(base_args):
    torch.manual_seed(1)
    return _gains(FAMILIES["gemma4-e4b-shape"]())


def _contributions(model, ids):
    """What each writer ADDS to the residual at each layer, read at the norm that feeds the add.

    The hidden state after a layer is the sum of its input and three contributions. Reading the
    contributions at the norm outputs, rather than differencing the hidden states, isolates each
    writer from whatever the upstream layers changed. `post_attention_layernorm` is the attention
    write, `post_feedforward_layernorm` the MLP write, and `post_per_layer_input_norm` the per-layer
    write. Each is the last thing before its add, so its output is exactly what enters the stream.
    """
    captured = {}
    handles = []
    for i, layer in enumerate(model.model.language_model.layers):
        for name in ("post_attention_layernorm", "post_feedforward_layernorm", "post_per_layer_input_norm"):
            norm = getattr(layer, name)
            handles.append(norm.register_forward_hook(
                lambda _m, _inp, out, key=(i, name): captured.__setitem__(key, out.detach().clone())))
    try:
        with torch.no_grad():
            model(input_ids=ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return captured


def test_each_writer_lands_in_the_residual_stream_at_every_layer(gemma4, base_args):
    abl = _build(gemma4, base_args)
    ids = torch.randint(1, 120, (4, 12), generator=torch.Generator().manual_seed(3))
    dirs = [abl.active_dirs(i, 1).float()[0] for i in range(abl.NL)]
    abl.snapshot_weights()
    before = _contributions(gemma4, ids)
    _bake(abl)
    after = _contributions(gemma4, ids)
    abl.restore_weights()
    report = {}
    for (layer, name), b in sorted(before.items()):
        d = dirs[layer] / dirs[layer].norm()
        bb = (b.float() @ d).abs().mean().item()
        aa = (after[(layer, name)].float() @ d).abs().mean().item()
        report[(layer, name)] = (bb, aa)
    measured = [k for k, (bb, _aa) in report.items() if bb > 0]
    assert measured, "no writer had a non-zero component before the bake, so the test measured nothing"
    bad = {k: round(aa / bb, 3) for k, (bb, aa) in report.items() if bb > 0 and aa / bb >= LANDED_FRACTION}
    assert not bad, f"these writers keep most of their baked component (layer, norm): fraction surviving {bad}"


def test_the_reach_check_refuses_to_pass_when_no_writer_was_measured(gemma4, base_args, monkeypatch):
    """A writer with a zero component before the bake is skipped by the check. If every writer were zero, the check
    would pass having measured nothing, so it must fail instead. Found 2026-11-04 on review of this file.
    """
    import sys
    module = sys.modules[__name__]

    def zero_contributions(_model, _ids):
        cfg = gemma4.config
        hidden = cfg.hidden_size if hasattr(cfg, "hidden_size") else cfg.text_config.hidden_size
        return {(0, "self_attn.o_proj"): torch.zeros(4, 12, hidden)}

    monkeypatch.setattr(module, "_contributions", zero_contributions)
    with pytest.raises(AssertionError, match="measured nothing"):
        test_each_writer_lands_in_the_residual_stream_at_every_layer(gemma4, base_args)
