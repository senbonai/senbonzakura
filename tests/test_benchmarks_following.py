# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Running a constraints set: prompts as written, replies marked by S6, and every refusal."""
from types import SimpleNamespace

import pytest

from senbonzakura import benchmarks as B
from senbonzakura import benchmarks_following as F
from senbonzakura import capability


def item(i, ids=("punctuation:no_comma",), kwargs=({},)):
    return {"id": i, "prompt": f"prompt {i}", "meta": {"instruction_id_list": list(ids), "kwargs": list(kwargs)}}


def fake(replies, cut, seen):
    def gen(model, tok, prompts, device, *, batch, max_new, log, runtime=None, model_path=None):
        seen.append((list(prompts), batch, max_new))
        return replies, cut
    return gen


def test_the_prompt_is_sent_as_written_and_the_record_holds_all_four_figures(monkeypatch):
    seen = []
    monkeypatch.setattr(capability, "generate_with_truncation", fake(["fine", "a, b", "x"], [False, False, True], seen))
    out = F.score_constraint_set({"kind": "constraints"}, [item("1"), item("2"), item("3")], None, None, "cpu",
                                 batch=2, max_new=9)
    assert seen == [(["prompt 1", "prompt 2", "prompt 3"], 2, 9)]
    assert out["acc"]["correct"] == 1 and out["acc"]["n"] == 2 and out["headline"] == "acc"
    assert out["prompt_strict"]["n"] == out["instruction_loose"]["n"] == out["instruction_strict"]["n"] == 2
    assert out["indeterminate"] == 1 and out["scorer"] == "s6-ifeval" and out["scorer_version"] == "1.0.0"
    assert "--max-new (it was 9)" in out["not_quotable"]


def test_a_full_set_with_nothing_cut_off_is_quotable():
    out = F.mark_replies([item("1")], ["ok"], [False], max_new=9)
    assert "not_quotable" not in out and out["indeterminate_rate"] == 0.0


def test_everything_cut_off_is_a_refusal_not_a_zero():
    with pytest.raises(B.BenchmarkError, match="raise --max-new"):
        F.mark_replies([item("1")], ["a"], [True], max_new=1)


@pytest.mark.parametrize("meta", [None, {}, {"instruction_id_list": [], "kwargs": []},
                                  {"instruction_id_list": ["punctuation:no_comma"], "kwargs": []}])
def test_an_item_without_instructions_is_refused_before_generating(meta, monkeypatch):
    monkeypatch.setattr(capability, "generate_with_truncation", lambda *a, **k: pytest.fail("generated"))
    with pytest.raises(B.BenchmarkError, match="no usable instruction list"):
        F.generate_replies([{"id": "z", "prompt": "p", "meta": meta}], None, None, "cpu", batch=1, max_new=1)


def test_an_item_the_scorer_cannot_mark_names_itself():
    with pytest.raises(B.BenchmarkError, match="item bad cannot be marked"):
        F.mark_replies([item("bad", ids=("nope",))], ["a"], [False], max_new=1)


def test_run_set_runs_a_constraints_set_end_to_end(tmp_path, monkeypatch):
    from test_benchmarks import write_catalogue

    row = dict(item("1"), answer=None, choices=None)
    cat = write_catalogue(tmp_path / "cat", {"ifeval": ("constraints", [row], {})})
    monkeypatch.setattr(capability, "generate_with_truncation", lambda *a, **k: (["no commas here"], [False]))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    a = SimpleNamespace(catalogue=str(cat), method="auto", n=0, skip=0, seed=0, model="m", label=None, device="cpu",
                        batch=1, max_new=16, max_len=64)
    out = B.run_set("ifeval", a, log=lambda m: None, model_loader=lambda a: (None, None))
    assert out["method"] == "generate" and out["acc"]["correct"] == 1 and out["kind"] == "constraints"
