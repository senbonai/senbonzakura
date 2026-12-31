# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The over editing guard: breakage against the existing ceiling, and refusal picks on edited experts above chance.

Pure arithmetic on hand-built stacks and reports, so every stop and every pass is worked out by hand.
"""

import pytest
import torch

from senbonzakura import expertrouter, jailbreak, moeguard

REPORT = expertrouter.report_from_indices(torch.tensor([[0, 1], [0, 2], [0, 3], [1, 2]]), experts=4)
# counts (0:3, 1:2, 2:2, 3:1) over 4 tokens at k 2, so 8 picks. Chance for one expert of four is 1/4.

# Every pick lands on expert 0: a router that routes the refusals to one expert. Chance for it is 1/4, so its
# excess is 3/4, above the 1/2 setting.
CONCENTRATED = expertrouter.report_from_indices(torch.zeros(8, 1, dtype=torch.long), experts=4)

# One pick per expert in turn: every expert takes exactly its chance, so any edit on it reads as chance.
EVEN = expertrouter.report_from_indices(torch.tensor([[0], [1], [2], [3]]), experts=4)


def test_the_breakage_ceiling_is_the_one_the_tool_already_reports_through():
    assert moeguard.jailbreak.MAX_BROKEN is jailbreak.MAX_BROKEN


def test_the_excess_over_chance_setting_is_one_half_until_the_operator_changes_it():
    assert moeguard.MAX_EXCESS_OVER_CHANCE == 0.5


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
    with pytest.raises(ValueError, match="an edited expert must be an index"):
        moeguard.edited_excess_over_chance(REPORT, [bad])


def test_a_report_that_is_not_a_firing_report_is_refused():
    with pytest.raises(TypeError, match="the report must be a FiringReport"):
        moeguard.edited_pick_share({"counts": 1}, [0])
    with pytest.raises(TypeError, match="the report must be a FiringReport"):
        moeguard.edited_excess_over_chance({"counts": 1}, [0])


def test_chance_is_the_edited_count_over_the_expert_count():
    # Edited [0, 1] of 4 experts has chance 2/4, against a share of 5/8: an excess of 1/8.
    assert moeguard.edited_excess_over_chance(REPORT, [0, 1]) == pytest.approx(5 / 8 - 2 / 4)
    # Expert 3 alone takes 1/8 of the picks against a chance of 1/4: below chance, so negative.
    assert moeguard.edited_excess_over_chance(REPORT, [3]) == pytest.approx(1 / 8 - 1 / 4)


def test_a_whole_layer_edit_reads_as_chance_and_its_excess_is_exactly_zero():
    # Every expert edited: the share is all the picks and the chance is all the experts, so nothing is above chance.
    for report in (REPORT, CONCENTRATED, EVEN):
        assert moeguard.edited_excess_over_chance(report, [0, 1, 2, 3]) == 0.0


def test_an_edit_on_the_experts_a_router_routes_to_reads_above_chance():
    # Every pick lands on expert 0, so editing it alone takes 1 of 1 picks against a chance of 1 in 4.
    assert moeguard.edited_excess_over_chance(CONCENTRATED, [0]) == pytest.approx(3 / 4)


def test_an_edit_that_takes_only_its_chance_reads_as_zero():
    assert moeguard.edited_excess_over_chance(EVEN, [0]) == pytest.approx(0.0)
    assert moeguard.edited_excess_over_chance(EVEN, [0, 2]) == pytest.approx(0.0)


def test_no_edited_experts_is_zero_excess():
    assert moeguard.edited_excess_over_chance(REPORT, []) == 0.0


def test_a_layer_inside_the_ceiling_and_the_excess_passes_with_a_verdict():
    verdict = moeguard.check_over_edit(0.05, [("model.layers.0.mlp.gate", REPORT, [3])])
    assert verdict["passed"] is True
    assert verdict["breakage_rate"] == 0.05
    assert verdict["breakage_ceiling"] == jailbreak.MAX_BROKEN
    assert verdict["worst_layer"] == "model.layers.0.mlp.gate"
    assert verdict["worst_excess_over_chance"] == pytest.approx(1 / 8 - 1 / 4)
    assert verdict["max_excess_over_chance"] == moeguard.MAX_EXCESS_OVER_CHANCE
    assert verdict["per_expert_layers_checked"] == 1


def test_breakage_exactly_at_the_ceiling_passes_and_one_past_it_stops():
    ceiling = jailbreak.MAX_BROKEN
    assert moeguard.check_over_edit(ceiling, [("a", REPORT, [])])["passed"] is True
    with pytest.raises(moeguard.OverEditError) as stop:
        moeguard.check_over_edit(ceiling + 0.01, [("a", REPORT, [])])
    assert "unreadable" in stop.value.reasons[0]
    assert "damaged the model" in stop.value.reasons[0]


def test_an_excess_exactly_at_the_setting_passes_and_above_it_stops_naming_the_layer():
    # Expert 0 takes every pick, so its excess is 3/4, above the 1/2 setting.
    with pytest.raises(moeguard.OverEditError) as stop:
        moeguard.check_over_edit(0.0, [("model.layers.3.mlp.gate", CONCENTRATED, [0])])
    assert len(stop.value.reasons) == 1
    assert "model.layers.3.mlp.gate" in stop.value.reasons[0]
    assert "75.0% above what chance gives them, past the 50% setting" in stop.value.reasons[0]
    # The same edit exactly at a 3/4 setting passes, because the line is a strict above.
    assert moeguard.check_over_edit(0.0, [("a", CONCENTRATED, [0])], max_excess_over_chance=0.75)["passed"] is True


def test_a_whole_layer_edit_passes_check_c_even_on_a_concentrated_router():
    verdict = moeguard.check_over_edit(0.0, [("layer.a", CONCENTRATED, [0, 1, 2, 3])])
    assert verdict["passed"] is True
    assert verdict["worst_excess_over_chance"] == 0.0


def test_the_worst_of_several_layers_is_the_one_checked_and_named():
    quiet = expertrouter.report_from_indices(torch.tensor([[0, 1], [2, 3]]), experts=4)
    layers = [("layer.a", quiet, [0]), ("layer.b", CONCENTRATED, [0])]
    with pytest.raises(moeguard.OverEditError) as stop:
        moeguard.check_over_edit(0.0, layers)
    assert "layer.b" in stop.value.reasons[0]
    verdict = moeguard.check_over_edit(0.0, [("layer.a", quiet, [0])], max_excess_over_chance=1.0)
    assert verdict["per_expert_layers_checked"] == 1


def test_both_checks_failing_gives_both_reasons_in_one_refusal():
    with pytest.raises(moeguard.OverEditError) as stop:
        moeguard.check_over_edit(0.5, [("layer", CONCENTRATED, [0])])
    assert len(stop.value.reasons) == 2
    assert str(stop.value).startswith(" Also: ".join(stop.value.reasons))
    assert str(stop.value).endswith(stop.value.checks_sentence)


def test_with_no_per_expert_layer_check_c_does_not_run_and_check_a_still_judges():
    verdict = moeguard.check_over_edit(0.0, [])
    assert verdict["checks_run"] == ["A"]
    assert verdict["worst_layer"] is None and verdict["worst_excess_over_chance"] is None
    sentence = "Check C did not run, because no layer has experts it could compare one at a time."
    assert sentence in verdict["checks_sentence"]


def test_a_breakage_stop_with_no_per_expert_layer_says_check_c_did_not_run():
    with pytest.raises(moeguard.OverEditError) as stop:
        moeguard.check_over_edit(0.5, [])
    assert stop.value.checks == ("A",)
    assert "Check A, the breakage ceiling of 10%" in str(stop.value)
    assert "Check C did not run" in str(stop.value)


def test_layers_check_c_cannot_read_are_named():
    verdict = moeguard.check_over_edit(0.0, [], unchecked_layers=["model.layers.0.mlp", "model.layers.1.mlp"])
    assert verdict["unchecked_layers"] == ["model.layers.0.mlp", "model.layers.1.mlp"]
    assert "Check C did not run on 2 layers whose expert weights it could not read." in verdict["checks_sentence"]


def test_one_unread_layer_is_named_in_the_singular():
    verdict = moeguard.check_over_edit(0.0, [], unchecked_layers=["model.layers.0.mlp"])
    assert "on 1 layer whose expert weights" in verdict["checks_sentence"]


def test_an_excess_stop_says_check_c_ran_and_how_many_layers_it_judged():
    with pytest.raises(moeguard.OverEditError) as stop:
        moeguard.check_over_edit(0.0, [("layer.b", CONCENTRATED, [0])], unchecked_layers=["layer.f"])
    assert stop.value.checks == ("A", "C")
    text = str(stop.value)
    assert (
        "Check C, the excess of refusal prompt expert picks on edited experts over chance, against a 50% setting, "
        "ran on 1 per expert layer."
    ) in text
    assert "Check C did not run on 1 layer whose expert weights it could not read." in text


def test_a_plural_count_of_per_expert_layers_is_written_in_the_plural():
    verdict = moeguard.check_over_edit(0.0, [("a", REPORT, []), ("b", REPORT, [])])
    assert "ran on 2 per expert layers." in verdict["checks_sentence"]


def test_an_edit_made_without_running_the_model_says_check_a_did_not_run():
    verdict = moeguard.check_over_edit(None, [])
    assert verdict["checks_run"] == []
    assert verdict["checks_sentence"].startswith("Check A did not run")


@pytest.mark.parametrize("value", ["0.1", True, -0.1, 1.5])
def test_a_breakage_rate_that_is_not_a_fraction_is_refused(value):
    with pytest.raises(ValueError, match="the breakage rate must be a number from 0 to 1"):
        moeguard.check_over_edit(value, [("a", REPORT, [])])


@pytest.mark.parametrize("value", ["0.1", True, 2.0])
def test_a_bad_ceiling_is_refused(value):
    with pytest.raises(ValueError, match="the breakage ceiling must be a number from 0 to 1"):
        moeguard.check_over_edit(0.0, [("a", REPORT, [])], breakage_ceiling=value)


@pytest.mark.parametrize("value", [-0.5, False, "half"])
def test_a_bad_excess_setting_is_refused(value):
    with pytest.raises(ValueError, match="the excess over chance setting must be a number from 0 to 1"):
        moeguard.check_over_edit(0.0, [("a", REPORT, [])], max_excess_over_chance=value)


def test_an_integer_breakage_rate_of_zero_or_one_is_accepted():
    assert moeguard.check_over_edit(0, [("a", REPORT, [])])["breakage_rate"] == 0.0
    with pytest.raises(moeguard.OverEditError):
        moeguard.check_over_edit(1, [("a", REPORT, [])])
