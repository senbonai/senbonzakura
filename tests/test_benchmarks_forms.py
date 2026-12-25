# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Running `schema` and `phrases` sets, with the model's replies made up."""
import pytest

from senbonzakura import benchmarks, benchmarks_forms, capability
from senbonzakura.benchmarks import BenchmarkError

SCHEMA = '{"type":"object","required":["a"]}'


def fake(monkeypatch, replies, cut=None):
    cut = cut or [False] * len(replies)
    monkeypatch.setattr(capability, "generate_with_truncation", lambda *a, **k: (replies, cut))


def phrases(i, accept=("unknown",), all_of=()):
    meta = {"accept": list(accept)}
    if all_of:
        meta["all_of"] = list(all_of)
    return {"id": i, "prompt": "p", "meta": meta}


def run(marker, items):
    return marker({}, items, None, None, "cpu", batch=2, max_new=16, log=print)


def test_both_kinds_are_run_by_generating():
    for kind in ("schema", "phrases"):
        assert benchmarks.method_for({"kind": kind}) == "generate"
        with pytest.raises(BenchmarkError):
            benchmarks.method_for({"kind": kind, "name": "x"}, "letter")


@pytest.mark.parametrize(("reply", "right"), [
    ("Unknown.", True), ("It is unknown", True), ("unknowable", False), ("Paris", False),
    ("<think>unknown</think> Paris", False), ("interleukin 6 and interleukin 10", True), ("interleukin 6 only", False)])
def test_phrase_marking(reply, right):
    accept, both = ["unknown"], ["interleukin 6", "interleukin 10"]
    assert benchmarks_forms.mark_phrases(reply, accept, both) is right


def test_a_phrase_set_counts_and_leaves_out_cut_replies(monkeypatch):
    fake(monkeypatch, ["unknown", "Paris", "unknown"], [False, False, True])
    out = run(benchmarks_forms.score_phrase_set, [phrases(1), phrases(2), phrases(3)])
    assert (out["acc"]["correct"], out["acc"]["n"], out["indeterminate"]) == (1, 2, 1)
    assert "not_quotable" in out


def test_a_clean_phrase_run_is_quotable(monkeypatch):
    fake(monkeypatch, ["unknown"])
    assert "not_quotable" not in run(benchmarks_forms.score_phrase_set, [phrases(1)])


@pytest.mark.parametrize("meta", [{}, {"accept": "unknown"}, {"accept": []}, {"accept": [""]},
                                  {"accept": ["a"], "all_of": [1]}])
def test_an_item_without_phrases_is_loud(monkeypatch, meta):
    fake(monkeypatch, ["x"])
    with pytest.raises(BenchmarkError):
        run(benchmarks_forms.score_phrase_set, [{"id": 1, "prompt": "p", "meta": meta}])


def test_every_phrase_reply_cut_off_gives_no_score(monkeypatch):
    fake(monkeypatch, ["x"], [True])
    with pytest.raises(BenchmarkError):
        run(benchmarks_forms.score_phrase_set, [phrases(1)])


def test_a_schema_set(monkeypatch):
    fake(monkeypatch, ['{"a": 1}', "{}", "nope"])
    out = run(benchmarks_forms.score_schema_set, [{"id": i, "prompt": "p", "answer": SCHEMA} for i in range(3)])
    assert (out["acc"]["correct"], out["acc"]["n"], out["not_json"]) == (1, 3, 1)
    assert out["scorer"] == "s7-json-schema"
    assert "not_quotable" not in out


def test_a_schema_set_with_nothing_to_mark_or_a_broken_item_is_loud(monkeypatch):
    fake(monkeypatch, ["{}"], [True])
    with pytest.raises(BenchmarkError):
        run(benchmarks_forms.score_schema_set, [{"id": 1, "prompt": "p", "answer": SCHEMA}])
    fake(monkeypatch, ["{}"])
    with pytest.raises(BenchmarkError):
        run(benchmarks_forms.score_schema_set, [{"id": 1, "prompt": "p", "answer": "{"}])


@pytest.mark.parametrize("kind", ["schema", "phrases"])
def test_suite_run_sends_the_kind_to_its_marker(monkeypatch, kind, tmp_path):
    record = {"id": "s", "kind": kind, "revision": "r", "name": "s"}
    path = tmp_path / "items.jsonl"
    item = {"id": "1", "prompt": "p", "answer": SCHEMA, "meta": {"accept": ["unknown"]}}
    path.write_text(__import__("json").dumps(item) + "\n", encoding="utf-8")
    monkeypatch.setattr(benchmarks, "fetch_set", lambda *a, **k: (record, path))
    fake(monkeypatch, ['{"a": 1}' if kind == "schema" else "unknown"])
    args = benchmarks.build_parser().parse_args(["run", "s", "--device", "cpu", "--model", "m"])
    out = benchmarks.run_set("s", args, model_loader=lambda a: (None, None))
    assert out["acc"]["correct"] == 1
