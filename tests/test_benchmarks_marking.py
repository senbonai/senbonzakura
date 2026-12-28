# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Marking for sets whose items choose their own rule, and the new letter sets. Every item here is made up."""
import types

import pytest

torch = pytest.importorskip("torch")

from _bench_fakes import write_catalogue  # noqa: E402

from senbonzakura import benchmarks as B  # noqa: E402
from senbonzakura import benchmarks_marking as M  # noqa: E402
from senbonzakura import capability  # noqa: E402


def mixed(i, grader, answer):
    return {"id": f"m{i}", "prompt": f"question {i}", "choices": None, "answer": answer, "meta": {"grader": grader}}


ITEMS = [mixed(1, "letter", "B"), mixed(2, "exact", "Paris"), mixed(3, "letter", "C"), mixed(4, "exact", "Rome")]


def test_split_by_grader_groups_in_file_order():
    groups = M.split_by_grader(ITEMS)
    assert [i["id"] for i in groups["letter"]] == ["m1", "m3"]
    assert [i["id"] for i in groups["exact"]] == ["m2", "m4"]


@pytest.mark.parametrize("meta", [{"grader": "judge"}, {}, None])
def test_split_by_grader_refuses_an_item_with_no_known_rule(meta):
    with pytest.raises(B.BenchmarkError, match="marked by"):
        M.split_by_grader([{"id": "z", "prompt": "q", "answer": "x", "meta": meta}])


def test_mixed_scoring_marks_each_item_by_its_own_rule(monkeypatch):
    seen = []

    def gen(model, tok, prompts, device, batch, max_new, log=None, runtime=None, model_path=None):
        seen.append(prompts[0])
        if "letter of the correct option" in prompts[0]:
            return ["The answer is B."] * len(prompts), [False] * len(prompts)
        return ["working\nParis."] * len(prompts), [False] * len(prompts)

    monkeypatch.setattr(capability, "generate_with_truncation", gen)
    out = M.score_mixed_set({"kind": "mixed"}, ITEMS, None, None, "cpu", batch=2, max_new=8)
    assert len(seen) == 2
    # B is right once of two letter items, Paris once of two exact items
    assert out["acc"]["correct"] == 2 and out["acc"]["n"] == 4 and out["task"] == "mixed"
    assert out["by_grader"]["letter"]["acc"]["correct"] == 1 and out["by_grader"]["exact"]["acc"]["correct"] == 1
    assert out["indeterminate"] == 0 and "not_quotable" not in out


def test_mixed_scoring_keeps_cut_off_answers_out_of_the_score_and_says_so(monkeypatch):
    def gen(model, tok, prompts, device, batch, max_new, log=None, runtime=None, model_path=None):
        if "letter of the correct option" in prompts[0]:
            return ["B", "B"], [False, False]
        return ["x", "y"], [True, True]

    monkeypatch.setattr(capability, "generate_with_truncation", gen)
    out = M.score_mixed_set({"kind": "mixed"}, ITEMS, None, None, "cpu", batch=2, max_new=8)
    assert out["acc"]["n"] == 2 and out["indeterminate"] == 2
    assert out["by_grader"]["exact"]["acc"] is None and out["by_grader"]["letter"]["acc"]["n"] == 2
    assert out["indeterminate_rate"] == 0.5 and "easier subset" in out["not_quotable"]


def test_mixed_scoring_refuses_when_nothing_could_be_marked(monkeypatch):
    def fake_generate(model, tok, prompts, *a, **k):
        return ["x"] * len(prompts), [True] * len(prompts)

    monkeypatch.setattr(capability, "generate_with_truncation", fake_generate)
    with pytest.raises(B.BenchmarkError, match="every answer was indeterminate"):
        M.score_mixed_set({"kind": "mixed"}, ITEMS[:2], None, None, "cpu", batch=1, max_new=1)


def test_method_for_treats_the_new_sets_correctly():
    assert B.method_for({"id": "gpqa-diamond", "kind": "mc"}) == "letter"
    assert B.method_for({"id": "supergpqa", "kind": "mc"}) == "letter"
    for sid in ("gpqa-main", "gpqa-extended", "mmlu-cf", "mmlu-redux", "medxpertqa-text", "medqa-usmle", "medmcqa",
                "agieval", "reclor", "logiqa", "logiqa-2", "race", "quality", "rewardbench", "bbq", "aqua-rat",
                "mathqa"):
        assert B.method_for({"id": sid, "kind": "mc"}) == "letter", sid
    assert B.method_for({"id": "anli", "kind": "mc"}) == "loglik"
    for sid in ("ceval", "cmmlu", "afrimmlu", "arabicmmlu", "belebele", "global-mmlu", "global-mmlu-lite", "include",
                "jmmlu", "kmmlu", "m-mmlu", "mmmlu", "tmmluplus", "turkishmmlu", "mmlu-prox", "c3", "haerae-bench",
                "click", "indommlu"):
        assert B.method_for({"id": sid, "kind": "mc"}) == "letter", sid
    for sid in ("m-arc", "xcopa", "xnli", "paws-x", "jcommonsenseqa"):
        assert B.method_for({"id": sid, "kind": "mc"}) == "loglik", sid
    hle = {"id": "hle", "kind": "mixed", "name": "HLE"}
    assert B.method_for(hle) == "generate" and B.method_for(hle, "generate") == "generate"
    with pytest.raises(B.BenchmarkError, match="scored by generate"):
        B.method_for(hle, "letter")


def test_run_set_marks_a_mixed_set(tmp_path, monkeypatch):
    monkeypatch.setenv("SENBONZAKURA_BENCH_DIR", str(tmp_path / "cache"))
    cat = write_catalogue(tmp_path / "cat", {"hle": ("mixed", ITEMS, {})})
    monkeypatch.setattr(capability, "generate_with_truncation",
                        lambda model, tok, prompts, device, batch, max_new, log=None, runtime=None, model_path=None:
                        (["B"] * len(prompts), [False] * len(prompts)))
    a = types.SimpleNamespace(catalogue=str(cat), method="auto", n=0, skip=0, seed=0, batch=2, max_len=64, max_new=8,
                              label="", model="m", device="cpu")
    out = B.run_set("hle", a, log=lambda m: None, model_loader=lambda a: (None, None))
    assert out["kind"] == "mixed" and out["method"] == "generate" and out["by_grader"]["letter"]["acc"]["correct"] == 1
