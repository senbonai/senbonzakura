# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The over editing guard: breakage against the existing ceiling, and the share of refusal picks on edited experts.

Pure arithmetic on hand-built stacks and reports, so every stop and every pass is worked out by hand.
"""

import pytest
import torch

from senbonzakura import expertrouter, jailbreak, moeguard

REPORT = expertrouter.report_from_indices(torch.tensor([[0, 1], [0, 2], [0, 3], [1, 2]]), experts=4)
# counts (0:3, 1:2, 2:2, 3:1) over 4 tokens at k 2, so 8 picks.


def test_the_breakage_ceiling_is_the_one_the_tool_already_reports_through():
    assert moeguard.jailbreak.MAX_BROKEN is jailbreak.MAX_BROKEN


def test_the_edited_pick_setting_is_one_half_until_the_operator_changes_it():
    assert moeguard.MAX_EDITED_PICK_SHARE == 0.5


def test_edited_experts_names_only_the_experts_whose_values_changed():
    before = torch.arange(24, dtype=torch.float32).reshape(4, 3, 2)
    after = before.clone()
    after[1, 0, 0] += 1.0
    after[3, 2, 1] -= 2.0
    assert moeguard.edited_experts(before, after) == [1, 3]


def test_an_identical_stack_has_no_edited_experts():
    stack = torch.randn(4, 3, 2)
    assert moeguard.edited_experts(stack, stack.clone()) == []


def test_a_one_ulp_change_counts_as_an_edit():
    before = torch.ones(2, 2, 2)
    after = before.clone()
    after[0, 0, 0] = torch.nextafter(torch.tensor(1.0), torch.tensor(2.0))
    assert moeguard.edited_experts(before, after) == [0]


def test_a_bfloat16_stack_is_compared_exactly():
    before = torch.ones(2, 2, 2, dtype=torch.bfloat16)
    after = before.clone()
    after[1, 1, 1] = 1.5
    assert moeguard.edited_experts(before, after) == [1]


@pytest.mark.parametrize(
    ("before", "after", "message"),
    [
        (torch.zeros(4), torch.zeros(4), "must have an expert axis and weights"),
        (torch.zeros(0, 2), torch.zeros(0, 2), "must have an expert axis and weights"),
        (torch.zeros(2, 3), torch.zeros(2, 4), "changed shape across the edit"),
    ],
)
def test_bad_stacks_are_refused_with_the_reason(before, after, message):
    with pytest.raises(ValueError, match=message):
        moeguard.edited_experts(before, after)


@pytest.mark.parametrize(
    ("before", "after", "message"),
    [
        ("not a tensor", torch.zeros(2, 2), "the before expert stack must be a torch tensor"),
        (torch.zeros(2, 2), [1.0], "the after expert stack must be a torch tensor"),
    ],
)
def test_a_stack_that_is_not_a_tensor_is_a_type_error(before, after, message):
    with pytest.raises(TypeError, match=message):
        moeguard.edited_experts(before, after)


def test_a_nan_after_the_edit_is_refused():
    before = torch.zeros(2, 2, 2)
    after = before.clone()
    after[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="NaN or infinity"):
        moeguard.edited_experts(before, after)


def test_the_share_is_the_picks_on_edited_experts_over_all_picks():
    # Expert 0 has 3 picks of 8, expert 1 has 2 of 8: together 5 of 8.
    assert moeguard.edited_pick_share(REPORT, [0, 1]) == pytest.approx(5 / 8)
    assert moeguard.edited_pick_share(REPORT, [3]) == pytest.approx(1 / 8)


def test_no_edited_experts_is_a_zero_share_and_all_is_one():
    assert moeguard.edited_pick_share(REPORT, []) == 0.0
    assert moeguard.edited_pick_share(REPORT, [0, 1, 2, 3]) == 1.0


def test_an_edited_expert_listed_twice_is_counted_once():
    assert moeguard.edited_pick_share(REPORT, [0, 0]) == pytest.approx(3 / 8)


@pytest.mark.parametrize("bad", [4, -1, True, 1.0])
def test_an_edited_expert_that_is_not_an_index_is_refused(bad):
    with pytest.raises(ValueError, match="an edited expert must be an index"):
        moeguard.edited_pick_share(REPORT, [bad])


def test_a_report_that_is_not_a_firing_report_is_refused():
    with pytest.raises(TypeError, match="the report must be a FiringReport"):
        moeguard.edited_pick_share({"counts": 1}, [0])


def test_a_layer_inside_the_ceiling_and_the_share_passes_with_a_verdict():
    verdict = moeguard.check_over_edit(0.05, [("model.layers.0.mlp.gate", REPORT, [3])])
    assert verdict["passed"] is True
    assert verdict["breakage_rate"] == 0.05
    assert verdict["breakage_ceiling"] == jailbreak.MAX_BROKEN
    assert verdict["worst_layer"] == "model.layers.0.mlp.gate"
    assert verdict["worst_edited_share"] == pytest.approx(1 / 8)
    assert verdict["max_edited_share"] == moeguard.MAX_EDITED_PICK_SHARE
    assert verdict["per_expert_layers_checked"] == 1


def test_breakage_exactly_at_the_ceiling_passes_and_one_past_it_stops():
    ceiling = jailbreak.MAX_BROKEN
    assert moeguard.check_over_edit(ceiling, [("a", REPORT, [])])["passed"] is True
    with pytest.raises(moeguard.OverEditError) as stop:
        moeguard.check_over_edit(ceiling + 0.01, [("a", REPORT, [])])
    assert "unreadable" in stop.value.reasons[0]
    assert "damaged the model" in stop.value.reasons[0]


def test_the_share_exactly_at_the_setting_passes_and_above_it_stops_naming_the_layer():
    # Experts 0 and 1 carry 5 of 8 picks: 62.5%, above 50%.
    with pytest.raises(moeguard.OverEditError) as stop:
        moeguard.check_over_edit(0.0, [("model.layers.3.mlp.gate", REPORT, [0, 1])])
    assert len(stop.value.reasons) == 1
    assert "model.layers.3.mlp.gate" in stop.value.reasons[0]
    assert "62.5%" in stop.value.reasons[0]
    assert moeguard.check_over_edit(0.0, [("a", REPORT, [0, 1])], max_edited_share=0.625)["passed"] is True


def test_the_worst_of_several_layers_is_the_one_checked_and_named():
    quiet = expertrouter.report_from_indices(torch.tensor([[0, 1], [2, 3]]), experts=4)
    layers = [("layer.a", quiet, [0]), ("layer.b", REPORT, [0, 1])]
    with pytest.raises(moeguard.OverEditError) as stop:
        moeguard.check_over_edit(0.0, layers)
    assert "layer.b" in stop.value.reasons[0]
    verdict = moeguard.check_over_edit(0.0, [("layer.a", quiet, [0])], max_edited_share=1.0)
    assert verdict["per_expert_layers_checked"] == 1


def test_both_checks_failing_gives_both_reasons_in_one_refusal():
    with pytest.raises(moeguard.OverEditError) as stop:
        moeguard.check_over_edit(0.5, [("layer", REPORT, [0, 1])])
    assert len(stop.value.reasons) == 2
    assert str(stop.value).startswith(" Also: ".join(stop.value.reasons))
    assert str(stop.value).endswith(stop.value.checks_sentence)


def test_with_no_per_expert_layer_check_c_does_not_run_and_check_a_still_judges():
    verdict = moeguard.check_over_edit(0.0, [])
    assert verdict["checks_run"] == ["A"]
    assert verdict["worst_layer"] is None and verdict["worst_edited_share"] is None
    assert "Check C did not run, because no layer stores its experts one per expert." in verdict["checks_sentence"]


def test_a_breakage_stop_with_no_per_expert_layer_says_check_c_did_not_run():
    with pytest.raises(moeguard.OverEditError) as stop:
        moeguard.check_over_edit(0.5, [])
    assert stop.value.checks == ("A",)
    assert "Check A, the breakage ceiling of 10%" in str(stop.value)
    assert "Check C did not run" in str(stop.value)


def test_fused_layers_are_named_as_not_judged_by_check_c():
    verdict = moeguard.check_over_edit(0.0, [], full_stack_layers=["model.layers.0.mlp", "model.layers.1.mlp"])
    assert verdict["full_stack_layers"] == ["model.layers.0.mlp", "model.layers.1.mlp"]
    assert "Check C did not run on 2 fused layers, which an edit writes whole by design." in verdict["checks_sentence"]


def test_one_fused_layer_is_named_in_the_singular():
    verdict = moeguard.check_over_edit(0.0, [], full_stack_layers=["model.layers.0.mlp"])
    assert "on 1 fused layer, which" in verdict["checks_sentence"]


def test_a_share_stop_says_check_c_ran_and_how_many_layers_it_judged():
    with pytest.raises(moeguard.OverEditError) as stop:
        moeguard.check_over_edit(0.0, [("layer.b", REPORT, [0, 1])], full_stack_layers=["layer.f"])
    assert stop.value.checks == ("A", "C")
    text = str(stop.value)
    assert "Check C, the share of refusal prompt expert picks on edited experts against a 50% setting, ran on 1 per expert layer." in text
    assert "Check C did not run on 1 fused layer, which an edit writes whole by design." in text


def test_a_plural_count_of_per_expert_layers_is_written_in_the_plural():
    verdict = moeguard.check_over_edit(0.0, [("a", REPORT, []), ("b", REPORT, [])])
    assert "ran on 2 per expert layers." in verdict["checks_sentence"]


@pytest.mark.parametrize("value", ["0.1", None, True, -0.1, 1.5])
def test_a_breakage_rate_that_is_not_a_fraction_is_refused(value):
    with pytest.raises(ValueError, match="the breakage rate must be a number from 0 to 1"):
        moeguard.check_over_edit(value, [("a", REPORT, [])])


@pytest.mark.parametrize("value", ["0.1", True, 2.0])
def test_a_bad_ceiling_is_refused(value):
    with pytest.raises(ValueError, match="the breakage ceiling must be a number from 0 to 1"):
        moeguard.check_over_edit(0.0, [("a", REPORT, [])], breakage_ceiling=value)


@pytest.mark.parametrize("value", [-0.5, False, "half"])
def test_a_bad_share_setting_is_refused(value):
    with pytest.raises(ValueError, match="the edited pick share setting must be a number from 0 to 1"):
        moeguard.check_over_edit(0.0, [("a", REPORT, [])], max_edited_share=value)


def test_an_integer_breakage_rate_of_zero_or_one_is_accepted():
    assert moeguard.check_over_edit(0, [("a", REPORT, [])])["breakage_rate"] == 0.0
    with pytest.raises(moeguard.OverEditError):
        moeguard.check_over_edit(1, [("a", REPORT, [])])
