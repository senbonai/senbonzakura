# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The per-edit writer coverage report: what the edit reached, group by group, against what the checkpoint holds.

WHY THIS EXISTS

A name predicate can miss a writer without saying so. On the 2026-11-17 MoE study a name-only edit reached
0.066 of a 0.776 removal and raised no error, because the fused expert tensors hid from name matching. The
bake already refuses a writer the planner did not select (`unplanned_writers`). This report adds what that
refusal cannot say: which group the edit reached, how many bytes of each group it covers, and what it left
alone. It is checked before the first byte is written, and it names the group so the refusal is actionable.

These tests drive the report with a small index stand-in. The real index is read from headers and is covered
by the end-to-end file, so every branch here is reached without torch or a checkpoint.
"""
from dataclasses import dataclass

import pytest

from senbonzakura import streambake, writers

HIDDEN = 32


@dataclass(frozen=True)
class FakeTensor:
    shape: tuple
    nbytes: int


class FakeIndex:
    """Just enough of `streaming.LayerIndex` for the report: a count and per-layer `{name: (shard, tensor)}`."""

    def __init__(self, layers):
        self.layers = layers
        self.count = len(layers)


def _layer(*entries):
    return {name: ("model-00001.safetensors", FakeTensor(shape, nbytes)) for name, shape, nbytes in entries}


def _healthy():
    """Two layers, each with attention, a dense MLP, a router, and a planned edit of all writers."""
    layers = [
        _layer(
            ("model.layers.0.self_attn.o_proj.weight", (HIDDEN, HIDDEN), 100),
            ("model.layers.0.mlp.down_proj.weight", (HIDDEN, 8), 50),
            ("model.layers.0.mlp.gate.weight", (4, HIDDEN), 10),
            ("model.layers.0.input_layernorm.weight", (HIDDEN,), 1),
        ),
        _layer(
            ("model.layers.1.self_attn.o_proj.weight", (HIDDEN, HIDDEN), 100),
            ("model.layers.1.mlp.down_proj.weight", (HIDDEN, 8), 50),
        ),
    ]
    plan = {
        "model.layers.0.self_attn.o_proj.weight": 0,
        "model.layers.0.mlp.down_proj.weight": 0,
        "model.layers.1.self_attn.o_proj.weight": 1,
        "model.layers.1.mlp.down_proj.weight": 1,
    }
    return FakeIndex(layers), plan


def test_a_fully_edited_checkpoint_passes_and_reports_each_group():
    index, plan = _healthy()
    coverage = streambake.writer_coverage(index, plan, HIDDEN)
    assert coverage["groups"] == {
        writers.GROUP_ATTENTION: {"present": 2, "edited": 2, "present_bytes": 200, "edited_bytes": 200},
        writers.GROUP_DENSE: {"present": 2, "edited": 2, "present_bytes": 100, "edited_bytes": 100},
    }
    assert coverage["routers"] == 1
    assert coverage["unclassified"] == 0
    streambake.check_coverage(coverage)


def test_a_residual_writer_group_the_plan_never_touches_is_refused_by_name():
    # A routed expert stack the census names and the plan skipped. The group check fires on its own, with
    # the group's plain label, before any byte is written.
    index = FakeIndex([_layer(
        ("model.layers.0.mlp.experts.down_proj", (4, HIDDEN, 8), 400),
        ("model.layers.0.self_attn.o_proj.weight", (HIDDEN, HIDDEN), 100),
    )])
    plan = {"model.layers.0.self_attn.o_proj.weight": 0}
    coverage = streambake.writer_coverage(index, plan, HIDDEN)
    with pytest.raises(streambake.StreamBakeError) as err:
        streambake.check_coverage(coverage)
    message = str(err.value)
    assert "routed expert stack" in message
    assert "touches none of them" in message
    assert "Nothing was written" in message


def test_a_group_below_the_threshold_is_refused_with_its_share():
    index = FakeIndex([
        _layer(("model.layers.0.self_attn.o_proj.weight", (HIDDEN, HIDDEN), 100)),
        _layer(("model.layers.1.self_attn.o_proj.weight", (HIDDEN, HIDDEN), 100)),
    ])
    plan = {"model.layers.0.self_attn.o_proj.weight": 0}
    coverage = streambake.writer_coverage(index, plan, HIDDEN)
    with pytest.raises(streambake.StreamBakeError, match=r"50.0%"):
        streambake.check_coverage(coverage)
    streambake.check_coverage(coverage, threshold=0.5)
    with pytest.raises(streambake.StreamBakeError, match=r"below the required 60.0%"):
        streambake.check_coverage(coverage, threshold=0.6)


def test_the_default_threshold_is_the_one_the_writers_module_declares(monkeypatch):
    index = FakeIndex([
        _layer(("model.layers.0.self_attn.o_proj.weight", (HIDDEN, HIDDEN), 100)),
        _layer(("model.layers.1.self_attn.o_proj.weight", (HIDDEN, HIDDEN), 100)),
    ])
    coverage = streambake.writer_coverage(index, {"model.layers.0.self_attn.o_proj.weight": 0}, HIDDEN)
    monkeypatch.setattr(writers, "COVERAGE_THRESHOLD", 0.25)
    streambake.check_coverage(coverage)


@pytest.mark.parametrize("bad", [True, False, "1", 0, 0.0, -0.5, 1.5, float("nan"), object()])
def test_a_threshold_that_is_not_a_share_is_a_programming_error(bad):
    coverage = {"groups": {}, "routers": 0, "unclassified": 0, "unclassified_examples": []}
    with pytest.raises(ValueError, match="share above zero"):
        streambake.check_coverage(coverage, threshold=bad)


def test_a_group_with_present_tensors_but_zero_bytes_is_not_a_byte_share_failure():
    coverage = {"groups": {writers.GROUP_BIAS: {"present": 1, "edited": 1, "present_bytes": 0, "edited_bytes": 0}},
                "routers": 0, "unclassified": 0, "unclassified_examples": []}
    streambake.check_coverage(coverage)


def test_the_unclassified_count_is_exact_and_its_examples_are_capped():
    shape = (HIDDEN, 8)
    index = FakeIndex([_layer(*[(f"model.layers.0.weird_block.proj_{k}.weight", shape, 1) for k in range(12)])])
    coverage = streambake.writer_coverage(index, {}, HIDDEN)
    assert coverage["unclassified"] == 12
    assert len(coverage["unclassified_examples"]) == streambake.UNCLASSIFIED_EXAMPLES
    assert coverage["unclassified_examples"][0] == "layer 0 model.layers.0.weird_block.proj_0.weight"


def test_an_unclassified_tensor_in_an_undeclared_family_is_a_warning_not_a_refusal():
    index = FakeIndex([_layer(("model.layers.0.weird_block.proj_out.weight", (HIDDEN, 8), 1))])
    coverage = streambake.writer_coverage(index, {}, HIDDEN)
    assert coverage["unclassified"] == 1
    assert coverage["groups"] == {}
    streambake.check_coverage(coverage)
    streambake.check_coverage(coverage, declared=False)


def test_an_unclassified_tensor_in_a_declared_family_is_refused_by_name():
    index = FakeIndex([_layer(("model.layers.0.weird_block.proj_out.weight", (HIDDEN, 8), 1))])
    coverage = streambake.writer_coverage(index, {}, HIDDEN)
    with pytest.raises(streambake.StreamBakeError) as err:
        streambake.check_coverage(coverage, declared=True)
    message = str(err.value)
    assert "1 tensor(s)" in message
    assert "model.layers.0.weird_block.proj_out.weight" in message
    assert "Nothing was written" in message
    assert "declared layout" in message
    assert "(and" not in message


def test_a_declared_refusal_says_how_many_more_tensors_it_did_not_name():
    index = FakeIndex([_layer(*[(f"model.layers.0.weird_block.proj_{k}.weight", (HIDDEN, 8), 1) for k in range(10)])])
    coverage = streambake.writer_coverage(index, {}, HIDDEN)
    with pytest.raises(streambake.StreamBakeError, match=r"\(and 2 more\)"):
        streambake.check_coverage(coverage, declared=True)


def test_a_declared_family_with_no_unclassified_tensors_passes_the_unclassified_check():
    index, plan = _healthy()
    coverage = streambake.writer_coverage(index, plan, HIDDEN)
    assert coverage["unclassified"] == 0
    streambake.check_coverage(coverage, declared=True)


def test_a_planned_writer_outside_every_known_group_is_reported_as_other():
    index = FakeIndex([_layer(("model.layers.0.weird_block.down_proj.weight", (HIDDEN, 8), 10))])
    plan = {"model.layers.0.weird_block.down_proj.weight": 0}
    coverage = streambake.writer_coverage(index, plan, HIDDEN)
    assert coverage["groups"] == {writers.GROUP_OTHER: {"present": 1, "edited": 1, "present_bytes": 10,
                                                        "edited_bytes": 10}}


def test_the_control_arm_leaves_mixer_only_blocks_out_of_the_report_entirely():
    index = FakeIndex([_layer(
        ("model.layers.0.conv.out_proj.weight", (HIDDEN, HIDDEN), 100),
        ("model.layers.0.conv.proj_out.weight", (HIDDEN, 8), 100),
    )])
    coverage = streambake.writer_coverage(index, {}, HIDDEN, ablate_conv=False)
    assert coverage["groups"] == {}
    assert coverage["unclassified"] == 0


def test_a_router_is_counted_apart_and_never_refused():
    index = FakeIndex([_layer(("model.layers.0.block_sparse_moe.gate.weight", (4, HIDDEN), 10))])
    coverage = streambake.writer_coverage(index, {}, HIDDEN)
    assert coverage == {"groups": {}, "routers": 1, "unclassified": 0, "unclassified_examples": []}
    streambake.check_coverage(coverage)


def test_the_report_is_identical_when_built_twice():
    index, plan = _healthy()
    assert streambake.writer_coverage(index, plan, HIDDEN) == streambake.writer_coverage(index, plan, HIDDEN)


def test_the_groups_come_out_in_sorted_order_whatever_order_they_were_met_in():
    index = FakeIndex([
        _layer(("model.layers.0.mlp.down_proj.weight", (HIDDEN, 8), 10)),
        _layer(("model.layers.1.self_attn.o_proj.weight", (HIDDEN, HIDDEN), 10)),
    ])
    plan = {"model.layers.0.mlp.down_proj.weight": 0, "model.layers.1.self_attn.o_proj.weight": 1}
    assert list(streambake.writer_coverage(index, plan, HIDDEN)["groups"]) == [
        writers.GROUP_ATTENTION, writers.GROUP_DENSE]


def test_a_report_with_nothing_to_say_writes_nothing_to_the_log():
    lines = []
    streambake._report_coverage(
        {"groups": {}, "routers": 0, "unclassified": 0, "unclassified_examples": []}, lines.append)
    assert lines == []


def test_the_report_names_each_group_and_what_it_left_alone():
    index, plan = _healthy()
    lines = []
    streambake._report_coverage(streambake.writer_coverage(index, plan, HIDDEN), lines.append)
    text = "\n".join(lines)
    assert "attention output: 2 of 2 tensor(s)" in text
    assert "dense MLP down projection: 2 of 2 tensor(s)" in text
    assert "router: 1 tensor(s), left alone by design" in text


def test_the_report_warns_about_unclassified_tensors_and_names_them():
    index = FakeIndex([_layer(("model.layers.0.weird_block.proj_out.weight", (HIDDEN, 8), 1))])
    lines = []
    streambake._report_coverage(streambake.writer_coverage(index, {}, HIDDEN), lines.append)
    text = "\n".join(lines)
    assert "WARNING: 1 tensor(s)" in text
    assert "model.layers.0.weird_block.proj_out.weight" in text
