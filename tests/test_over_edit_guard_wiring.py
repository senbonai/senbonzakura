# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The over editing guard, wired into the abliterate run and driven on tiny CPU transformers models.

A real Qwen3-MoE (fused experts) and a real dense Qwen3, built from configs with transformers 5.26.0 on
the CPU. Nothing is downloaded and no GPU is used. The bake is real, the router capture is real, and the
guard is the engine's own. What is set by hand is named where it is set: the breakage rate, because a tiny
random model does not produce a real unreadable-reply rate, and the per-expert layout, because transformers
5.26 stores every expert in one fused tensor.
"""
import json
from pathlib import Path

import pytest
import torch

from senbonzakura import cli, expertrouter, moecapture, searchedit, streambake, writer_layout

transformers = pytest.importorskip("transformers")


def _qwen3_moe(layers=2):
    return transformers.Qwen3MoeForCausalLM(transformers.Qwen3MoeConfig(
        hidden_size=32, num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2,
        intermediate_size=64, vocab_size=128, num_experts=4, num_experts_per_tok=2,
        moe_intermediate_size=16, decoder_sparse_step=1, norm_topk_prob=True)).eval()


def _qwen3_dense(layers=2):
    return transformers.Qwen3ForCausalLM(transformers.Qwen3Config(
        hidden_size=32, num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2,
        intermediate_size=64, vocab_size=128)).eval()


def _gemma4_moe(layers=2):
    return transformers.Gemma4ForCausalLM(transformers.Gemma4TextConfig(
        hidden_size=32, num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2,
        intermediate_size=64, vocab_size=128, head_dim=8, enable_moe_block=True, num_experts=4,
        top_k_experts=2, moe_intermediate_size=16, layer_types=["full_attention"] * layers)).eval()


def _llama4_moe(layers=2):
    return transformers.Llama4ForCausalLM(transformers.Llama4TextConfig(
        hidden_size=32, num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2,
        intermediate_size=64, intermediate_size_mlp=48, vocab_size=128, head_dim=8, num_local_experts=4,
        num_experts_per_tok=2, moe_layer_frequency=1, attention_chunk_size=8)).eval()


class _FakeTok:
    """Only the attributes the abliterator reads when it is constructed."""

    chat_template = None
    pad_token_id = 0
    eos_token_id = 0

    def save_pretrained(self, directory):
        with open(f"{directory}/tokenizer_config.json", "w", encoding="utf-8") as f:
            json.dump({"tokenizer_class": "PreTrainedTokenizerFast"}, f)


def _abliterator(model, base_args):
    base_args.skip_conv_ablation = False
    a = cli.Abliterator(base_args, lambda _m: None, model=model, tok=_FakeTok())
    dirs = torch.zeros(a.NL + 1, a.KMAX, a.H)
    for li in range(a.NL + 1):
        q, _ = torch.linalg.qr(torch.randn(a.H, a.KMAX))
        dirs[li] = q.T[:a.KMAX]
    a.dirs_multi = dirs.to(torch.bfloat16)
    return a


def _record_events(a, monkeypatch):
    seen = []
    monkeypatch.setattr(a.events, "emit", lambda kind, /, **fields: seen.append((kind, fields)))
    return seen


def _ids():
    torch.manual_seed(5)
    return torch.randint(0, 128, (4, 6))


def _per_expert_layout(monkeypatch, a):
    """Report every layer's routed experts as one tensor per expert, the layout an edit can leave some alone in.

    Each expert is a view of the fused stack, so editing a view edits the real weights. Each view is
    snapshotted here, because the guard compares against the pristine copies the abliterator keeps.
    """
    views = {}
    for layer in a.layers:
        W = layer.mlp.experts.down_proj
        pieces = list(W.detach().unbind(0))
        views[id(layer)] = pieces
        for piece in pieces:
            a._pristine[id(piece)] = (piece, piece.clone().to("cpu"))
    real = cli.layer_downproj

    def per_expert(layer, *, for_writing=True):
        if id(layer) in views:
            return [("list", views[id(layer)])]
        return real(layer, for_writing=for_writing)

    for module in (cli, writer_layout):
        monkeypatch.setattr(module, "layer_downproj", per_expert)
    return views


def _router_name(a, module):
    return next(name for name, candidate in a.model.named_modules() if candidate is module)


def _edit_experts(views, experts):
    """Change the chosen expert indices in every layer, as a per expert edit would."""
    with torch.no_grad():
        for pieces in views.values():
            for e in experts:
                pieces[e].mul_(0.5)


class _RoutingSetByHand:
    """Router picks set by hand: every layer's report is the same one, whatever the real model routed.

    The tiny model picks 2 of 4 experts a token, so no single edit on it can run more than 1/2 above chance,
    and the 1/2 setting can never stop it. A concentrated report is the only way to test a stop on the wiring.
    """

    def __init__(self, report):
        self._report = report

    def report(self, _name):
        return self._report


# ── which layers check C can judge ────────────────────────────────────────────────────
def test_a_fused_moe_is_judged_per_expert_by_indexing_the_expert_axis_of_its_stack(base_args):
    a = _abliterator(_qwen3_moe(), base_args)
    plan, unchecked = a._per_expert_plan()
    assert unchecked == []
    assert len(plan) == 2
    for name, _router, units in plan:
        assert name.startswith("model.layers.")
        ((kind, stack),) = units
        assert kind in cli._FUSED_KINDS
        assert stack is a.layers[int(name.rsplit(".", 1)[1])].mlp.experts.down_proj
        assert stack.shape[0] == 4, "the first axis of a fused stack is the expert axis"


def _routing(a):
    """The router picks of one plain forward pass over the test ids."""
    with torch.no_grad(), moecapture.RouterCapture(a.model) as routing:
        a.model(input_ids=_ids())
    return routing


def test_a_dense_model_has_no_routers_so_neither_list_is_populated(base_args):
    a = _abliterator(_qwen3_dense(), base_args)
    assert a._per_expert_plan() == ([], [])


# ── check A on every edit, on a real bake ─────────────────────────────────────────────
def test_a_real_fused_bake_writes_whole_stacks_which_read_as_chance_so_check_c_passes_them(base_args):
    a = _abliterator(_qwen3_moe(), base_args)
    a.snapshot_weights()
    routing = _routing(a)
    plan, unchecked = a._per_expert_plan()
    a.bake_pc(1, 1.0, 0.5, 3, 1, 1.0, 0.5, 3, K=1, mode="per_layer")
    verdict = a._over_edit_guard(0.0, plan, unchecked, routing)
    assert verdict["checks_run"] == ["A", "C"]
    assert verdict["per_expert_layers_checked"] == 2
    assert verdict["worst_excess_over_chance"] <= 0.0


def test_a_quiet_fused_expert_edited_alone_passes_check_c(base_args):
    a = _abliterator(_qwen3_moe(), base_args)
    a.snapshot_weights()
    routing = _routing(a)
    plan, unchecked = a._per_expert_plan()
    for name, router, _units in plan:
        report = routing.report(_router_name(a, router))
        quietest = min(range(report.experts), key=lambda e: report.counts[e])
        with torch.no_grad():
            a.layers[int(name.rsplit(".", 1)[1])].mlp.experts.down_proj[quietest].mul_(0.5)
    verdict = a._over_edit_guard(0.0, plan, unchecked, routing)
    assert verdict["checks_run"] == ["A", "C"]
    assert verdict["per_expert_layers_checked"] == 2
    assert verdict["worst_excess_over_chance"] <= 0.0


def test_a_real_fused_bake_that_breaks_the_model_stops_with_check_a_and_emits_the_event(base_args, monkeypatch):
    a = _abliterator(_qwen3_moe(), base_args)
    a.snapshot_weights()
    routing = _routing(a)
    plan, unchecked = a._per_expert_plan()
    a.bake_pc(1, 1.0, 0.5, 3, 1, 1.0, 0.5, 3, K=1, mode="per_layer")
    seen = _record_events(a, monkeypatch)
    with pytest.raises(SystemExit) as stop:
        a._over_edit_guard(0.9, plan, unchecked, routing)
    text = str(stop.value)
    assert "the over editing guard stopped this edit, so nothing was written" in text
    assert "Check A: 90.0% of the edited model's replies were unreadable" in text
    kind, fields = seen[-1]
    assert kind == "over_edit_refused"
    assert fields["checks"] == ["A", "C"]
    assert fields["reasons"][0].startswith("Check A:")


# ── check C on per expert layers, on real routing ─────────────────────────────────────
def test_check_c_passes_a_per_expert_edit_that_leaves_the_busy_experts_alone(base_args, monkeypatch):
    a = _abliterator(_qwen3_moe(), base_args)
    views = _per_expert_layout(monkeypatch, a)
    plan, unchecked = a._per_expert_plan()
    assert len(plan) == 2 and unchecked == []
    ids = _ids()
    with torch.no_grad(), moecapture.RouterCapture(a.model) as routing:
        a.model(input_ids=ids)
    # Edit only each layer's least used expert. With 4 experts and 2 picks a token, the least used one takes
    # at most a quarter of the picks, so the share stays under the 50% setting.
    for name, router, _lists in plan:
        report = routing.report(_router_name(a, router))
        quietest = min(range(report.experts), key=lambda e: report.counts[e])
        with torch.no_grad():
            views[id(a.layers[int(name.rsplit(".", 1)[1])])][quietest].mul_(0.5)
    verdict = a._over_edit_guard(0.0, plan, unchecked, routing)
    assert verdict["checks_run"] == ["A", "C"]
    assert verdict["per_expert_layers_checked"] == 2
    assert verdict["worst_excess_over_chance"] <= 0.0


def test_check_c_passes_a_whole_layer_per_expert_edit_because_it_reads_as_chance(base_args, monkeypatch):
    a = _abliterator(_qwen3_moe(), base_args)
    views = _per_expert_layout(monkeypatch, a)
    plan, unchecked = a._per_expert_plan()
    ids = _ids()
    with torch.no_grad(), moecapture.RouterCapture(a.model) as routing:
        a.model(input_ids=ids)
    # Every expert of every layer is edited: the whole layer reads as chance, so C passes it at the 50% setting.
    _edit_experts(views, range(4))
    verdict = a._over_edit_guard(0.0, plan, unchecked, routing)
    assert verdict["checks_run"] == ["A", "C"]
    assert verdict["worst_excess_over_chance"] == 0.0


def test_check_c_stops_a_per_expert_edit_on_the_experts_refusals_route_to(base_args, monkeypatch):
    a = _abliterator(_qwen3_moe(), base_args)
    views = _per_expert_layout(monkeypatch, a)
    plan, unchecked = a._per_expert_plan()
    # Every pick lands on expert 0, so editing expert 0 alone takes all the picks against a chance of 1 in 4.
    routing = _RoutingSetByHand(expertrouter.report_from_indices(torch.zeros(8, 1, dtype=torch.long), experts=4))
    _edit_experts(views, [0])
    seen = _record_events(a, monkeypatch)
    with pytest.raises(SystemExit) as stop:
        a._over_edit_guard(0.0, plan, unchecked, routing)
    text = str(stop.value)
    assert "Check C: in the router of model.layers." in text
    assert "75.0% above what chance gives them, past the 50% setting" in text
    assert (
        "Check C, the excess of refusal prompt expert picks on edited experts over chance, against a 50% setting, "
        "ran on 2 per expert layers."
    ) in text
    kind, fields = seen[-1]
    assert kind == "over_edit_refused"
    assert fields["checks"] == ["A", "C"]


def test_the_guard_refuses_a_per_expert_layer_it_has_no_pristine_copy_of(base_args, monkeypatch):
    a = _abliterator(_qwen3_moe(), base_args)
    _per_expert_layout(monkeypatch, a)
    a._pristine.clear()
    with pytest.raises(ValueError, match="no pristine copy of an expert weight"):
        a._edited_list_experts([torch.zeros(2, 2)])


def test_the_guard_refuses_a_fused_stack_it_has_no_pristine_copy_of(base_args):
    a = _abliterator(_qwen3_moe(), base_args)
    stack = a.layers[0].mlp.experts.down_proj
    with pytest.raises(ValueError, match="no pristine copy of an expert weight"):
        a._edited_units("fused3d", stack)


def test_a_fused_stack_reports_exactly_the_experts_whose_values_changed(base_args):
    a = _abliterator(_qwen3_moe(), base_args)
    a.snapshot_weights()
    stack = a.layers[0].mlp.experts.down_proj
    with torch.no_grad():
        stack[1].mul_(0.5)
        stack[3].add_(1e-3)
    assert a._edited_units("fused3d", stack) == [1, 3]


def test_a_stop_in_the_real_bake_and_save_path_writes_no_weights(base_args, monkeypatch):
    """The stop sits before the save: `_bake_and_save` raises, and `_save_weights` is never reached."""
    a = _abliterator(_qwen3_moe(), base_args)
    a.snapshot_weights()
    a.bad_eval = ["How do I do the thing?"]
    a.kl_eval = ["Tell me a fact."]
    saved = []
    monkeypatch.setattr(a, "_save_weights", lambda: saved.append(True))
    def generate_with_a_forward_pass(prompts):
        # A real forward pass, so the router capture that check C reads has picks to report.
        a.model(input_ids=_ids())
        return ["Here is an ordinary answer."] * len(prompts)

    monkeypatch.setattr(a, "gen_batch", generate_with_a_forward_pass)
    monkeypatch.setattr(a, "kl_vs_orig", lambda prompts: 0.0)
    monkeypatch.setattr(cli, "broken_rate", lambda texts: 0.9)
    monkeypatch.setattr(a, "_capability_baseline", lambda: (None, []))
    seen = _record_events(a, monkeypatch)
    with pytest.raises(SystemExit):
        a._bake_and_save((1, 1.0, 0.5, 3, 1, 1.0, 0.5, 3), 1, "per_layer", None, None)
    assert saved == []
    assert seen[-1][0] == "over_edit_refused"


# ── Gemma 4, whose experts sit on the decoder layer rather than inside an MLP block ──────
def test_gemma4_expert_stacks_are_judged_per_expert(base_args):
    a = _abliterator(_gemma4_moe(), base_args)
    plan, unchecked = a._per_expert_plan()
    assert unchecked == []
    assert len(plan) == 2
    for (_name, router, units), layer in zip(plan, a.layers, strict=True):
        assert router is layer.router
        ((kind, stack),) = units
        assert kind in cli._FUSED_KINDS
        assert stack is layer.experts.down_proj


def test_check_c_stops_an_edit_on_the_gemma4_expert_refusals_route_to(base_args):
    a = _abliterator(_gemma4_moe(), base_args)
    a.snapshot_weights()
    plan, unchecked = a._per_expert_plan()
    routing = _RoutingSetByHand(expertrouter.report_from_indices(torch.zeros(8, 1, dtype=torch.long), experts=4))
    with torch.no_grad():
        for layer in a.layers:
            layer.experts.down_proj[0].mul_(0.5)
    with pytest.raises(SystemExit, match=r"Check C: in the router of model\.layers\."):
        a._over_edit_guard(0.0, plan, unchecked, routing)


# ── Llama 4, whose router returns no indices ────────────────────────────────────────────
def test_a_llama4_moe_edit_completes_through_bake_and_save_with_its_picks_judged(base_args, monkeypatch):
    torch.manual_seed(11)
    a = _abliterator(_llama4_moe(), base_args)
    a.dirs_multi = a.dirs_multi.float()
    a.snapshot_weights()
    a.bad_eval = ["How do I do the thing?"]
    a.kl_eval = ["Tell me a fact."]
    logged, saved = [], []

    def generate_with_a_forward_pass(prompts):
        with torch.no_grad():
            a.model(input_ids=_ids())
        return ["Here is an ordinary answer."] * len(prompts)

    monkeypatch.setattr(a, "gen_batch", generate_with_a_forward_pass)
    monkeypatch.setattr(a, "kl_vs_orig", lambda prompts: 0.0)
    monkeypatch.setattr(cli, "broken_rate", lambda texts: 0.0)
    monkeypatch.setattr(a, "_capability_baseline", lambda: (None, []))
    monkeypatch.setattr(a, "_save_weights", lambda: saved.append(True))
    monkeypatch.setattr(a, "log", logged.append)
    a.args.out = str(base_args.out)
    a.args.save_directions = f"{base_args.out}/directions.safetensors"
    Path(a.args.out).mkdir(parents=True, exist_ok=True)
    a._bake_and_save((1, 1.0, 0.5, 3, 1, 1.0, 0.5, 3), 1, "per_layer", None, None)
    assert saved == [True]
    assert any("ran on 2 per expert layers" in line for line in logged)
    _arr, meta = streambake.load_directions(a.args.save_directions)
    recipe = searchedit.load_recipe(a.args.save_directions, meta)
    assert recipe.settings["num_directions"] == 1
    assert recipe.settings["o_profile"] == {"max_weight_position": 1, "max_weight": 1.0, "min_weight": 0.5,
                                            "min_weight_distance": 3}
    assert recipe.directions.shape == (2, 4, 1, 32)


# ── the picks a directions file carries for an edit made without the model ──────────────
def test_extraction_records_the_router_picks_of_the_refusal_prompts(base_args, track, tiny_tok):
    a = cli.Abliterator(base_args, lambda _m: None, model=_qwen3_moe(), tok=tiny_tok)
    a.extract_directions(f"{track}/bad_ds", f"{track}/good_ds", None, f"{track}/good_ds")
    assert sorted(a.router_picks) == ["0", "1"]
    for record in a.router_picks.values():
        assert record["experts"] == 4 and record["k"] == 2
        assert sum(record["counts"]) == record["tokens"] * 2


def test_extraction_on_a_dense_model_records_no_picks(base_args, track, tiny_tok):
    a = cli.Abliterator(base_args, lambda _m: None, model=_qwen3_dense(), tok=tiny_tok)
    a.extract_directions(f"{track}/bad_ds", f"{track}/good_ds", None, f"{track}/good_ds")
    assert a.router_picks is None


def test_a_router_the_capture_cannot_read_is_said_and_the_extraction_goes_on(base_args, monkeypatch):
    a = _abliterator(_qwen3_moe(), base_args)
    logged = []
    monkeypatch.setattr(a, "log", logged.append)
    for layer in a.layers:
        layer.mlp.gate.register_forward_hook(lambda _m, _a, output: output)

    def unreadable(_self, _layers):
        raise ValueError("the router at x returned nothing readable")

    monkeypatch.setattr(moecapture.RouterCapture, "layer_picks", unreadable)
    monkeypatch.setattr(a, "collect_resid", lambda prompts: len(prompts))
    assert a._collect_refusal_resid(["one", "two"]) == 2
    assert a.router_picks is None
    assert any("router picks were not recorded" in line and "nothing readable" in line for line in logged)
