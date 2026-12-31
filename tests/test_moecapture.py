# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The router capture reads each supported mixture-of-experts family's router, on tiny CPU models.

The configs are built with transformers 5.26.0 (the pinned version) at a few dozen hidden units, so
no checkpoint is downloaded and no GPU is used. For each family the test checks the contract the
capture relies on: a router is found, it is called, and its selected indices are a `[tokens, k]`
integer matrix whose picks add up to `tokens * k`.
"""

import pytest
import torch
from torch import nn

from senbonzakura import expertrouter, moecapture

transformers = pytest.importorskip("transformers")

BASE = dict(
    vocab_size=64,
    hidden_size=32,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    intermediate_size=16,
    max_position_embeddings=64,
)
EXPERTS = 4
TOP_K = 2
TOKENS = 2 * 5


def _qwen3_moe():
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    cfg = Qwen3MoeConfig(
        **BASE,
        num_experts=EXPERTS,
        num_experts_per_tok=TOP_K,
        moe_intermediate_size=16,
        head_dim=8,
        decoder_sparse_step=1,
        mlp_only_layers=[],
    )
    return Qwen3MoeForCausalLM(cfg)


def _mixtral():
    from transformers import MixtralConfig, MixtralForCausalLM

    return MixtralForCausalLM(MixtralConfig(**BASE, num_local_experts=EXPERTS, num_experts_per_tok=TOP_K, head_dim=8))


def _granitemoe():
    from transformers import GraniteMoeConfig, GraniteMoeForCausalLM

    return GraniteMoeForCausalLM(
        GraniteMoeConfig(**BASE, num_local_experts=EXPERTS, num_experts_per_tok=TOP_K, head_dim=8)
    )


def _lfm2_moe():
    from transformers import Lfm2MoeConfig, Lfm2MoeForCausalLM

    cfg = Lfm2MoeConfig(
        **BASE,
        num_experts=EXPERTS,
        num_experts_per_tok=TOP_K,
        moe_intermediate_size=16,
        num_dense_layers=0,
        layer_types=["full_attention", "full_attention"],
        head_dim=8,
    )
    return Lfm2MoeForCausalLM(cfg)


def _gpt_oss():
    from transformers import GptOssConfig, GptOssForCausalLM

    cfg = GptOssConfig(
        **BASE,
        num_local_experts=EXPERTS,
        num_experts_per_tok=TOP_K,
        head_dim=8,
        layer_types=["full_attention", "sliding_attention"],
    )
    return GptOssForCausalLM(cfg)


def _glm4_moe_lite():
    from transformers import Glm4MoeLiteConfig, Glm4MoeLiteForCausalLM

    cfg = Glm4MoeLiteConfig(
        **BASE,
        n_routed_experts=EXPERTS,
        num_experts_per_tok=TOP_K,
        moe_intermediate_size=16,
        n_shared_experts=1,
        first_k_dense_replace=0,
        n_group=1,
        topk_group=1,
        q_lora_rank=None,
        kv_lora_rank=8,
        qk_nope_head_dim=4,
        qk_rope_head_dim=4,
        v_head_dim=8,
        head_dim=4,
    )
    return Glm4MoeLiteForCausalLM(cfg)


def _gemma4():
    from transformers import Gemma4TextConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM

    cfg = Gemma4TextConfig(
        **BASE,
        enable_moe_block=True,
        num_experts=EXPERTS,
        top_k_experts=TOP_K,
        moe_intermediate_size=16,
        head_dim=8,
        layer_types=["full_attention", "full_attention"],
    )
    return Gemma4ForCausalLM(cfg)


def _llama4():
    from transformers import Llama4ForCausalLM, Llama4TextConfig

    cfg = Llama4TextConfig(
        **BASE,
        num_local_experts=EXPERTS,
        num_experts_per_tok=TOP_K,
        intermediate_size_mlp=48,
        moe_layer_frequency=1,
        attention_chunk_size=8,
        head_dim=8,
    )
    return Llama4ForCausalLM(cfg)


FAMILIES = {
    "qwen3_moe": _qwen3_moe,
    "mixtral": _mixtral,
    "granitemoe": _granitemoe,
    "lfm2_moe": _lfm2_moe,
    "gpt_oss": _gpt_oss,
    "glm4_moe_lite": _glm4_moe_lite,
    "gemma4": _gemma4,
    "llama4": _llama4,
}


def _input():
    torch.manual_seed(3)
    return torch.randint(0, BASE["vocab_size"], (2, 5))


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_each_supported_family_has_its_routers_recorded_as_a_firing_report(family):
    model = FAMILIES[family]().eval()
    with torch.no_grad(), moecapture.RouterCapture(model) as capture:
        model(input_ids=_input())
    names = capture.names()
    assert names, f"no router was recorded for {family}"
    for name in names:
        report = capture.report(name)
        assert report.experts == EXPERTS
        assert report.k == TOP_K
        assert report.tokens == TOKENS
        assert sum(report.counts) == TOKENS * TOP_K


@pytest.mark.parametrize("family", ["qwen3_moe", "mixtral", "granitemoe", "gpt_oss"])
def test_families_that_rank_their_logits_select_the_top_k_of_those_logits(family):
    """The contract, checked against the router's own logits where the ranking is plain top k.

    Lfm2-MoE ranks with a bias and is covered by the family test above, which only needs the indices to
    be a valid selection; here the captured picks must be exactly the top k of the logits the router made.
    """
    model = FAMILIES[family]().eval()
    seen = {}

    def grab(module, args, output):
        seen["logits"] = output[0].detach().clone()

    routers = moecapture.find_routers(model)
    handle = routers[0][1].register_forward_hook(grab)
    try:
        with torch.no_grad(), moecapture.RouterCapture(model) as capture:
            model(input_ids=_input())
    finally:
        handle.remove()
    picks = capture.report(routers[0][0])
    top = torch.topk(seen["logits"].float(), TOP_K, dim=1).indices
    expected = expertrouter.report_from_indices(top, EXPERTS)
    assert picks.counts == expected.counts


def test_llama4_picks_are_the_experts_its_router_let_through():
    """Llama 4 returns `(scores, logits)` and no indices. A score above zero is an expert the router selected."""
    model = _llama4().eval()
    seen = []
    router_name, router = moecapture.find_routers(model)[0]
    handle = router.register_forward_hook(lambda _m, _a, output: seen.append(output[0].detach()))
    try:
        with torch.no_grad(), moecapture.RouterCapture(model) as capture:
            model(input_ids=_input())
    finally:
        handle.remove()
    assert capture.report(router_name).counts == tuple(int(n) for n in (torch.cat(seen) > 0).sum(dim=0))


def test_layer_picks_keys_each_layer_that_has_a_router_by_its_index():
    model = _qwen3_moe().eval()
    with torch.no_grad(), moecapture.RouterCapture(model) as capture:
        model(input_ids=_input())
    picks = capture.layer_picks([nn.Linear(2, 2), *model.model.layers])
    assert sorted(picks) == ["1", "2"]
    assert picks["1"]["experts"] == EXPERTS
    assert sum(picks["1"]["counts"]) == picks["1"]["tokens"] * picks["1"]["k"]


def test_hooks_are_removed_when_the_block_exits_normally():
    model = _qwen3_moe().eval()
    with torch.no_grad(), moecapture.RouterCapture(model):
        pass
    assert all(not module._forward_hooks for _, module in moecapture.find_routers(model))


def test_hooks_are_removed_when_the_forward_pass_raises():
    model = _qwen3_moe().eval()
    with pytest.raises(RuntimeError, match="boom"), moecapture.RouterCapture(model):
        raise RuntimeError("boom")
    assert all(not module._forward_hooks for _, module in moecapture.find_routers(model))


def test_a_model_with_no_router_is_refused_with_the_families_named():
    with pytest.raises(ValueError, match=r"no mixture of experts router.*Qwen3-MoE"):
        moecapture.RouterCapture(nn.Sequential(nn.Linear(4, 4)))


def test_report_for_a_router_never_called_is_refused():
    model = _qwen3_moe().eval()
    capture = moecapture.RouterCapture(model)
    with pytest.raises(ValueError, match="was not called inside the capture"):
        capture.report("model.layers.0.mlp.gate")


def test_names_is_empty_before_any_forward_pass():
    capture = moecapture.RouterCapture(_qwen3_moe().eval())
    assert capture.names() == []


class FakeRouter(nn.Module):
    """A stand-in router whose output is chosen by the test, to exercise each refusal in the hook."""

    def __init__(self, output_fn):
        super().__init__()
        self.output_fn = output_fn
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return self.output_fn(x, self.calls)


def _fake_model(output_fn):
    model = nn.Sequential()
    model.add_module("router", FakeRouter(output_fn))
    return model


@pytest.mark.parametrize(
    ("output_fn", "message"),
    [
        (lambda x, n: torch.zeros(2, 4), "returned Tensor, not the"),
        (lambda x, n: (torch.zeros(2, 4), torch.zeros(2, 2)), "not the .logits, weights, indices."),
        (lambda x, n: (torch.zeros(2, 4), torch.zeros(2, 2), 5), "returned a int for its indices"),
        (lambda x, n: (torch.zeros(2, 4), torch.zeros(2, 2), "picks"), "returned a str for its indices"),
        (
            lambda x, n: (torch.zeros(8), torch.zeros(2, 2), torch.zeros(2, 2, dtype=torch.int64)),
            "not a \\[tokens, experts\\] pair",
        ),
        (
            lambda x, n: (torch.zeros(2, 4), torch.zeros(2, 2), torch.zeros(3, 2, dtype=torch.int64)),
            "not a \\[tokens, experts\\] pair",
        ),
        (lambda x, n: (5, torch.zeros(2, 2), torch.zeros(2, 2, dtype=torch.int64)), "returned a int for its logits"),
    ],
)
def test_a_router_output_the_check_cannot_read_is_refused_with_the_router_named(output_fn, message):
    model = _fake_model(output_fn)
    with pytest.raises(ValueError, match=message), moecapture.RouterCapture(model):
        model(torch.zeros(2, 4))


def test_a_router_that_changes_its_expert_count_between_passes_is_refused():
    def output(x, n):
        experts = 4 if n == 1 else 5
        return (torch.zeros(2, experts), torch.zeros(2, 2), torch.zeros(2, 2, dtype=torch.int64))

    model = _fake_model(output)
    capture = moecapture.RouterCapture(model)
    with capture:
        model(torch.zeros(2, 4))
    with pytest.raises(ValueError, match="changed its expert count from 4 to 5"), capture:
        model(torch.zeros(2, 4))
    assert capture.names() == ["router"]


def test_picks_from_separate_passes_are_added_together():
    def output(x, n):
        indices = torch.full((2, 1), n % 4, dtype=torch.int64)
        return (torch.zeros(2, 4), torch.zeros(2, 1), indices)

    model = _fake_model(output)
    with moecapture.RouterCapture(model) as capture:
        model(torch.zeros(2, 4))
        model(torch.zeros(2, 4))
    report = capture.report("router")
    assert report.tokens == 4 and report.k == 1
    assert report.counts == (0, 2, 2, 0)
