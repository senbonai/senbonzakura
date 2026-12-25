# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Running `alias` and `maths` sets, with the model's replies made up."""
import json
from types import SimpleNamespace

import pytest

from senbonzakura import benchmarks, benchmarks_answers, capability
from senbonzakura.benchmarks import BenchmarkError


def fake(monkeypatch, replies, cut=None):
    cut = cut or [False] * len(replies)
    seen = []

    def generate(model, tok, prompts, device, **kw):
        seen.extend(prompts)
        return replies, cut

    monkeypatch.setattr(capability, "generate_with_truncation", generate)
    return seen


def alias_item(i, *aliases):
    return {"id": i, "prompt": "Who wrote Hamlet?", "answer": aliases[0], "meta": {"aliases": list(aliases)}}


def maths_item(i, gold):
    return {"id": i, "prompt": "Compute it.", "answer": gold, "meta": {}}


def run_alias(items):
    return benchmarks_answers.score_alias_set({}, items, None, None, "cpu", batch=2, max_new=32, log=print)


def run_maths(items):
    return benchmarks_answers.score_maths_set({}, items, None, None, "cpu", batch=2, max_new=32, log=print)


def test_both_kinds_are_run_by_generating():
    for kind in ("alias", "maths"):
        assert benchmarks.method_for({"kind": kind}) == "generate"
        assert benchmarks.method_for({"kind": kind}, "generate") == "generate"
        with pytest.raises(BenchmarkError):
            benchmarks.method_for({"kind": kind, "name": "x"}, "letter")


def test_an_alias_reply_is_marked_by_the_exact_rule_on_its_last_line(monkeypatch):
    fake(monkeypatch, ["Shakespeare", "Answer:\nShakespeare", "Marlowe", "The author is Shakespeare, I think."])
    items = [alias_item(i, "William Shakespeare", "Shakespeare") for i in range(4)]
    out = run_alias(items)
    assert (out["acc"]["correct"], out["acc"]["n"]) == (2, 4)
    assert out["task"] == "alias" and out["scorer"] == "s1-alias-match"


def test_the_alias_prompt_asks_for_the_answer_alone(monkeypatch):
    seen = fake(monkeypatch, ["Paris"])
    run_alias([alias_item(1, "Paris")])
    assert seen == [benchmarks_answers.ALIAS_PROMPT.format("Who wrote Hamlet?")]


def test_a_cut_alias_reply_is_indeterminate_not_wrong(monkeypatch):
    fake(monkeypatch, ["Paris", "Paris"], [False, True])
    out = run_alias([alias_item(1, "Paris"), alias_item(2, "Paris")])
    assert (out["acc"]["correct"], out["acc"]["n"], out["indeterminate"]) == (1, 1, 1)
    assert out["indeterminate_reasons"] == {"truncated": 1}


def test_an_alias_set_with_too_many_cut_replies_is_not_quotable(monkeypatch):
    fake(monkeypatch, ["Paris", "x", "x"], [False, True, True])
    out = run_alias([alias_item(1, "Paris"), alias_item(2, "Paris"), alias_item(3, "Paris")])
    assert "not_quotable" in out


def test_an_alias_set_where_every_reply_is_cut_has_no_score(monkeypatch):
    fake(monkeypatch, ["x", "y"], [True, True])
    with pytest.raises(BenchmarkError, match="no reply could be marked"):
        run_alias([alias_item(1, "Paris"), alias_item(2, "Rome")])


def test_an_alias_item_with_no_accepted_answers_is_refused(monkeypatch):
    fake(monkeypatch, ["Paris"])
    with pytest.raises(BenchmarkError, match="no accepted answers"):
        run_alias([{"id": "bad", "prompt": "p", "meta": {"aliases": []}}])
    with pytest.raises(BenchmarkError, match="no accepted answers"):
        run_alias([{"id": "bad2", "prompt": "p", "meta": {}}])


def test_an_alias_item_the_scorer_cannot_take_is_named(monkeypatch):
    fake(monkeypatch, ["Paris"])
    with pytest.raises(BenchmarkError, match="item bad cannot be marked"):
        run_alias([{"id": "bad", "prompt": "p", "meta": {"aliases": ["Paris", 7]}}])


def test_a_maths_reply_is_marked_by_its_boxed_answer(monkeypatch):
    fake(monkeypatch, [r"So the answer is \boxed{\frac{1}{2}}.", r"\boxed{0.5}", r"\boxed{3}", "no box here"])
    items = [maths_item(i, r"\frac{1}{2}") for i in range(4)]
    out = run_maths(items)
    assert (out["acc"]["correct"], out["acc"]["n"], out["indeterminate"]) == (2, 3, 1)
    assert out["indeterminate_reasons"] == {"no_final_answer": 1}
    assert out["task"] == "maths" and out["scorer"] == "s5-math-equivalence"


def test_the_maths_prompt_asks_for_a_boxed_answer(monkeypatch):
    seen = fake(monkeypatch, [r"\boxed{1}"])
    run_maths([maths_item(1, "1")])
    assert seen == [benchmarks_answers.MATHS_PROMPT.format("Compute it.")]
    assert r"\boxed{}" in seen[0]


def test_a_cut_maths_reply_is_indeterminate(monkeypatch):
    fake(monkeypatch, [r"\boxed{1}", r"\boxed{1}"], [True, False])
    out = run_maths([maths_item(1, "1"), maths_item(2, "1")])
    assert (out["acc"]["correct"], out["acc"]["n"]) == (1, 1)
    assert out["indeterminate_reasons"] == {"truncated": 1}


def test_a_maths_gold_that_is_not_text_is_refused(monkeypatch):
    fake(monkeypatch, [r"\boxed{1}"])
    with pytest.raises(BenchmarkError, match="item bad cannot be marked"):
        run_maths([{"id": "bad", "prompt": "p", "answer": None, "meta": {}}])


def test_a_maths_set_where_every_reply_is_cut_has_no_score(monkeypatch):
    fake(monkeypatch, [r"\boxed{1}"], [True])
    with pytest.raises(BenchmarkError, match="no reply could be marked"):
        run_maths([maths_item(1, "1")])


def _write_set(path, items):
    path.write_text("\n".join(json.dumps(i) for i in items) + "\n", encoding="utf-8")
    return path


def _args():
    return SimpleNamespace(catalogue="x", method="auto", n=0, skip=0, seed=0, model="m", label=None, device="cpu",
                           batch=2, max_new=32, max_len=64)


@pytest.mark.parametrize(("kind", "items", "replies"), [
    ("alias", [alias_item(1, "Paris")], ["Paris"]),
    ("maths", [maths_item(1, "1")], [r"\boxed{1}"]),
])
def test_run_set_sends_both_kinds_to_their_marker(monkeypatch, tmp_path, kind, items, replies):
    record = {"id": "s", "name": "S", "kind": kind, "revision": "r", "tells_you": "t", "items_file": {"sha256": "0"}}
    path = _write_set(tmp_path / "items.jsonl", items)
    monkeypatch.setattr(benchmarks, "fetch_set", lambda name, catalogue, log=print: (record, path))
    fake(monkeypatch, replies)
    out = benchmarks.run_set("s", _args(), log=lambda m: None, model_loader=lambda a: (None, None))
    assert out["kind"] == kind and out["acc"]["correct"] == 1
    assert out["task"] == ("alias" if kind == "alias" else "maths")
