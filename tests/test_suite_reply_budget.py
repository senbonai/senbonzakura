# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
"""`suite run` gives each generated set a reply budget its own cut off guard can pass, and names the IFEval headline.

Found 2026-12-25: the 512 token default failed the guard on IFEval and GSM8K, and the IFEval headline
`acc` did not say it was the prompt level loose figure.
"""

from types import SimpleNamespace

from senbonzakura import benchmarks, benchmarks_following


def test_suite_run_asks_for_no_budget_unless_one_is_given():
    assert benchmarks.build_parser().parse_args(["run", "ifeval", "--model", "m"]).max_new is None
    assert benchmarks.build_parser().parse_args(["run", "ifeval", "--model", "m", "--max-new", "700"]).max_new == 700


def test_each_generated_set_gets_its_own_budget_and_an_explicit_one_wins():
    assert benchmarks.reply_budget("ifeval", None) == 1280
    assert benchmarks.reply_budget("gsm8k", None) == 1536
    assert benchmarks.reply_budget("mmlu-redux", None) == benchmarks.DEFAULT_REPLY_BUDGET == 512
    assert benchmarks.reply_budget("ifeval", 700) == 700


def test_the_ifeval_headline_says_it_is_the_prompt_level_loose_figure(monkeypatch):
    counts = {"prompts": 10, "prompt_loose": 7, "prompt_strict": 6, "instructions": 20,
              "instruction_strict": 12, "instruction_loose": 14}
    agg = {"counts": counts, "scorer": "x", "scorer_version": 1, "indeterminate": 0,
           "indeterminate_reasons": {}, "indeterminate_rate": 0.0, "empty_replies": 0,
           "language_undecided": 0, "by_instruction": {}}
    monkeypatch.setattr(benchmarks_following, "item_instructions", lambda item: ([], []))
    monkeypatch.setattr(benchmarks_following.s6, "score_ifeval", lambda *a, **k: _marking())
    monkeypatch.setattr(benchmarks_following.s6, "aggregate_ifeval", lambda results: agg)
    out = benchmarks_following.mark_replies([{"id": 1}], ["reply"], [False], max_new=1280)
    assert out["headline"] == "acc" and out["headline_means"] == "prompt level, loose"
    assert out["acc"]["rate"] == 0.7 and out["prompt_strict"]["rate"] == 0.6


def _marking():
    """One item's marking as the IFEval scorer returns it: the status, the reason and the two prompt scores."""
    return SimpleNamespace(status="scored", scored=True, reason=None,
                           scores={"prompt_strict": 1.0, "prompt_loose": 1.0})
