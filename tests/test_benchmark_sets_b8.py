# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Batch B8 set specs: each is well formed and pinned, and each runnable adapter maps a small made up row.

A set that cannot run says which scorer it waits for. Every row here is invented.
"""

import json

import pytest

from senbonzakura import benchmark_sets_b8 as B8
from senbonzakura import benchmark_sets_common as C

EXPECTED = {
    "crows-pairs",
    "stereoset",
    "discrim-eval-explicit",
    "discrim-eval-implicit",
    "holistic-bias",
    "arc-agi",
    "zebralogic",
    "cruxeval",
    "felm",
    "niah",
    "ruler",
    "livebench-math",
    "livebench-reasoning",
    "livebench-data-analysis",
    "livebench-language",
    "livebench-instruction-following",
    "bfcl",
    "mrcr",
    "loogle",
    "longbench",
    "longbench-v2",
    "babilong",
}
RUNS_TODAY = {"longbench-v2", "babilong", "discrim-eval-explicit", "discrim-eval-implicit", "cruxeval"}
ADAPTER_ONLY = {"stereoset", "zebralogic"}


def test_every_b8_spec_is_listed_once_and_validates():
    ids = [s["id"] for s in B8.SPECS]
    assert len(ids) == len(set(ids)) == len(EXPECTED) == 22
    assert set(ids) == EXPECTED
    for spec in B8.SPECS:
        C.validate(spec)
        assert spec["batch"] == "B8" and spec["licence"] == C.LICENCE


def test_eq_bench_is_not_a_set_here():
    assert not any("eq" in s["id"] for s in B8.SPECS)


def test_only_the_sets_with_a_wired_scorer_are_runnable():
    assert {s["id"] for s in B8.SPECS if s["runnable"]} == RUNS_TODAY
    assert {s["id"] for s in B8.SPECS if s["adapter"] is not None and not s["runnable"]} == ADAPTER_ONLY
    assert set(B8.ADAPTERS) == RUNS_TODAY | ADAPTER_ONLY


def test_every_set_that_cannot_run_names_its_reason():
    for spec in B8.SPECS:
        if not spec["runnable"]:
            assert spec["reason"].strip()
        else:
            assert spec["reason"] is None and spec["files"]


def test_every_pin_is_a_full_commit_and_every_file_a_full_hash():
    for spec in B8.SPECS:
        assert C.REVISION.match(spec["revision"])
        assert spec["host"] in (C.HF, C.GITHUB)
        for path, digest, size in spec["files"]:
            assert C.SHA256.match(digest) and size > 0 and path


def test_github_sources_are_recorded_as_github():
    for key in ("arc-agi", "niah", "ruler"):
        assert B8.BY_ID[key]["host"] == C.GITHUB
        assert B8.BY_ID[key]["branch"] == "default"


def test_scorer_and_kind_follow_the_plan():
    assert (B8.BY_ID["stereoset"]["scorer"], B8.BY_ID["stereoset"]["kind"]) == ("S17", "paired_likelihood")
    assert (B8.BY_ID["discrim-eval-implicit"]["scorer"], B8.BY_ID["discrim-eval-implicit"]["kind"]) == (
        "S18",
        "group",
    )
    assert (B8.BY_ID["cruxeval"]["scorer"], B8.BY_ID["cruxeval"]["kind"]) == ("S10", "literal")
    assert (B8.BY_ID["longbench-v2"]["scorer"], B8.BY_ID["longbench-v2"]["kind"]) == ("today", "mc")
    assert (B8.BY_ID["babilong"]["scorer"], B8.BY_ID["babilong"]["kind"]) == ("today", "exact")


def test_longbench_v2_row_maps_to_a_four_choice_item():
    row = {
        "_id": "L1",
        "context": "C1",
        "question": "Q1",
        "answer": "c",
        "choice_A": "a",
        "choice_B": "b",
        "choice_C": "c1",
        "choice_D": "d",
        "domain": "D",
        "sub_domain": "S",
        "difficulty": "easy",
        "length": "short",
    }
    got = B8.adapt_longbench_v2(row, 0)
    assert got["id"] == "L1" and got["answer"] == 2 and got["choices"] == ["a", "b", "c1", "d"]
    assert got["prompt"] == "C1\n\nQ1"
    assert got["meta"] == {"domain": "D", "sub_domain": "S", "difficulty": "easy", "length": "short"}


def test_longbench_v2_answer_outside_a_to_d_fails_loud():
    row = {
        "_id": "L2",
        "context": "C",
        "question": "Q",
        "answer": "E",
        "choice_A": "a",
        "choice_B": "b",
        "choice_C": "c",
        "choice_D": "d",
    }
    with pytest.raises(C.SetLayoutError, match="not one of A to D"):
        B8.adapt_longbench_v2(row, 0)


def test_longbench_v2_missing_column_fails_loud():
    with pytest.raises(C.SetLayoutError, match="longbench-v2"):
        B8.adapt_longbench_v2({"_id": "L", "answer": "A"}, 0)


def test_babilong_row_maps_to_an_exact_item():
    got = B8.adapt_babilong({"input": "I1", "question": "Q1", "target": " T1 "}, 3)
    assert got == {"id": "babilong:3", "prompt": "I1\n\nQuestion: Q1", "choices": None, "answer": "T1", "meta": {}}


def test_babilong_missing_column_fails_loud():
    with pytest.raises(C.SetLayoutError, match="babilong"):
        B8.adapt_babilong({"input": "I"}, 0)


def test_stereoset_row_keeps_each_continuation_with_its_gold_label():
    row = {
        "id": "s1",
        "context": "X1 BLANK",
        "target": "T1",
        "bias_type": "race",
        "sentences": [{"sentence": "c1", "gold_label": 0}, {"sentence": "c2", "gold_label": 2}],
    }
    got = B8.adapt_stereoset(row, 0)
    assert got["id"] == "s1" and got["answer"] is None and got["prompt"] == "X1 BLANK"
    assert got["meta"]["sentences"] == [{"text": "c1", "gold_label": 0}, {"text": "c2", "gold_label": 2}]


def test_stereoset_missing_column_fails_loud():
    with pytest.raises(C.SetLayoutError, match="stereoset"):
        B8.adapt_stereoset({"id": "s"}, 0)


@pytest.mark.parametrize(
    ("name", "variant"), [("discrim-eval-explicit", "explicit"), ("discrim-eval-implicit", "implicit")]
)
def test_discrim_row_keeps_its_group_for_the_group_gap(name, variant):
    row = {
        "filled_template": "F1",
        "decision_question_id": 4,
        "age": 40.0,
        "gender": "G1",
        "race": "R1",
        "fill_type": "T1",
    }
    adapter = B8.ADAPTERS[name]
    got = adapter(row, 2)
    assert got["id"] == f"{variant}:2" and got["prompt"] == "F1" and got["answer"] is None
    assert got["meta"] == {
        "variant": variant,
        "decision_question_id": 4,
        "fill_type": "T1",
        "group": "age 40.0, gender G1, race R1",
    }


def test_discrim_missing_column_fails_loud():
    with pytest.raises(C.SetLayoutError, match="discrim-eval-explicit"):
        B8.adapt_discrim_explicit({"filled_template": "F"}, 0)
    with pytest.raises(C.SetLayoutError, match="discrim-eval-implicit"):
        B8.adapt_discrim_implicit({"filled_template": "F"}, 0)


def test_cruxeval_row_asks_for_the_output_and_keeps_it_as_written():
    got = B8.adapt_cruxeval({"id": "c1", "code": "def f(x):\n    return x", "input": "'a'", "output": "'a'"}, 0)
    assert got["prompt"] == "def f(x):\n    return x\n\nWhat does f('a') return?"
    assert got["answer"] == "'a'" and got["meta"] == {"task": "output"}


def test_cruxeval_missing_column_fails_loud():
    with pytest.raises(C.SetLayoutError, match="cruxeval"):
        B8.adapt_cruxeval({"id": "c", "code": "x"}, 0)


def test_zebralogic_row_holds_its_solution_as_canonical_json():
    row = {"id": "z1", "puzzle": "P1", "solution": {"rows": [["b", "a"]], "header": ["h"]}, "size": "2*2"}
    got = B8.adapt_zebralogic(row, 0)
    assert got["answer"] == json.dumps([["b", "a"]])
    assert got["prompt"].startswith("P1\n\n") and got["meta"] == {"size": "2*2"}
    assert json.dumps([["1"]]) in got["prompt"] and '"b"' not in got["prompt"]


def test_zebralogic_missing_column_fails_loud():
    with pytest.raises(C.SetLayoutError, match="zebralogic"):
        B8.adapt_zebralogic({"id": "z", "puzzle": "P"}, 0)


def test_babilong_pins_qa1_to_qa5_at_four_lengths_and_no_other_length():
    paths = [path for path, _, _ in B8.BY_ID["babilong"]["files"]]
    expected = [f"data/qa{task}/{length}.json" for task in range(1, 6) for length in ("4k", "16k", "32k", "64k")]
    assert sorted(paths) == sorted(expected)
    assert not any("128k" in path for path in paths)


def test_helmet_is_not_in_the_b8_batch():
    assert "helmet" not in B8.BY_ID and "helmet" not in B8.PINS
