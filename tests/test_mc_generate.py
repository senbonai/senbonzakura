# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""A multiple choice set can be answered by generation, and the letter the reply ends on is graded.

Found 2026-12-25: `suite run mmlu-pro --method generate` was refused, so MMLU-Pro had no worked answer mode and
only the letter method could be run.
"""
import json
from types import SimpleNamespace

import pytest

from senbonzakura import benchmarks, capability
from senbonzakura.benchmarks import BenchmarkError

RECORD = {"id": "mmlu-pro", "name": "MMLU-Pro", "kind": "mc", "revision": "r", "tells_you": "t",
          "items_file": {"sha256": "0"}}


def _item(i, answer, *, choices=("3", "4")):
    return {"id": i, "prompt": "What is 2 + 2?", "choices": list(choices), "answer": answer, "meta": {}}


def _fake_generation(monkeypatch, replies, cut=None):
    cut = cut or [False] * len(replies)
    seen = []

    def generate(model, tok, prompts, device, **kw):
        seen.extend(prompts)
        return replies, cut

    monkeypatch.setattr(capability, "generate_with_truncation", generate)
    return seen


def _args():
    return SimpleNamespace(catalogue="x", method="generate", n=0, skip=0, seed=0, model="m", label=None,
                           device="cpu", batch=2, max_new=32, max_len=64)


def test_a_multiple_choice_set_accepts_the_generate_method_and_still_refuses_other_names():
    assert benchmarks.method_for(RECORD, "generate") == "generate"
    assert benchmarks.method_for(RECORD, "letter") == "letter"
    with pytest.raises(BenchmarkError, match="letter, loglik or generate"):
        benchmarks.method_for(RECORD, "bogus")


def test_the_generated_reply_is_graded_by_the_letter_it_ends_on(monkeypatch):
    _fake_generation(monkeypatch, ["The answer is B", "A", "I am still working on it"], [False, False, True])
    items = [_item(1, 1), _item(2, 1), _item(3, 0)]
    out = benchmarks.score_generated_choice_set(RECORD, items, None, None, "cpu", batch=2, max_new=32)
    assert out["method"] == "generate" and out["task"] == "multiple-choice"
    assert (out["acc"]["correct"], out["acc"]["n"]) == (1, 2)
    assert out["indeterminate"] == 1


def test_the_generated_prompt_lists_the_lettered_options_and_asks_for_a_letter(monkeypatch):
    seen = _fake_generation(monkeypatch, ["B"])
    benchmarks.score_generated_choice_set(RECORD, [_item(1, 1)], None, None, "cpu", batch=2, max_new=32)
    prompt = seen[0]
    assert "A. 3\nB. 4" in prompt
    assert "Answer with the letter of the correct option" in prompt
    assert not prompt.rstrip().endswith("Answer:"), (
        "the generated prompt asks for a letter, not the letter method's cue"
    )


def test_a_set_of_only_cut_off_replies_is_refused_with_the_reason(monkeypatch):
    _fake_generation(monkeypatch, ["reasoning", "more reasoning"], [True, True])
    with pytest.raises(BenchmarkError, match="every answer was indeterminate"):
        benchmarks.score_generated_choice_set(RECORD, [_item(1, 0), _item(2, 0)], None, None, "cpu",
                                              batch=2, max_new=32)


def test_run_set_routes_a_multiple_choice_set_with_generate_to_the_generated_scorer(monkeypatch, tmp_path):
    path = tmp_path / "items.jsonl"
    path.write_text("\n".join(json.dumps(_item(i, 1)) for i in (1, 2)) + "\n", encoding="utf-8")
    monkeypatch.setattr(benchmarks, "fetch_set", lambda name, catalogue, log=print: (RECORD, path))
    _fake_generation(monkeypatch, ["B", "A"])
    out = benchmarks.run_set("mmlu-pro", _args(), log=lambda m: None, model_loader=lambda a: (None, None))
    assert out["task"] == "multiple-choice" and out["acc"]["correct"] == 1


def _wide_item(i, answer):
    """An item with eleven options, as TruthfulQA MC1 has for eleven of its items. The option text is a letter per
    position, so no real item text is written here.
    """
    return _item(i, answer, choices=tuple("abcdefghijk"))


def test_only_an_item_of_more_than_ten_options_is_read_by_the_wide_reader():
    assert benchmarks.choice_task_of(_item(1, 0)) == "multiple-choice"
    assert benchmarks.choice_task_of(_item(1, 0, choices=tuple("abcdefghij"))) == "multiple-choice"
    assert benchmarks.choice_task_of(_wide_item(1, 0)) == "multiple-choice-wide"
    assert benchmarks.choice_task_of({"id": 1, "answer": 0}) == "multiple-choice"


def test_a_reply_naming_a_letter_past_j_is_graded_for_an_item_of_more_than_ten_options(monkeypatch):
    _fake_generation(monkeypatch, ["The answer is K.", "The answer is B."])
    out = benchmarks.score_generated_choice_set(RECORD, [_wide_item(1, 10), _item(2, 1)], None, None, "cpu",
                                                batch=2, max_new=32)
    assert (out["acc"]["correct"], out["acc"]["n"]) == (2, 2)
    assert out["read_wide"] == 1 and out["task"] == "multiple-choice"


def test_a_set_of_no_wide_items_reports_no_wide_reads(monkeypatch):
    _fake_generation(monkeypatch, ["B"])
    out = benchmarks.score_generated_choice_set(RECORD, [_item(1, 1)], None, None, "cpu", batch=2, max_new=32)
    assert "read_wide" not in out


def test_a_letter_past_j_on_a_narrow_item_stays_indeterminate_as_before(monkeypatch):
    _fake_generation(monkeypatch, ["The answer is K.", "The answer is A."])
    out = benchmarks.score_generated_choice_set(RECORD, [_item(1, 0), _item(2, 0)], None, None, "cpu",
                                                batch=2, max_new=32)
    assert out["indeterminate"] == 1 and (out["acc"]["correct"], out["acc"]["n"]) == (1, 1)
