"""`suite run` gives each generated set a reply budget its own cut off guard can pass, and names the IFEval headline.

Found 2026-12-25: the 512 token default failed the guard on IFEval and GSM8K, and the IFEval headline
`acc` did not say it was the prompt level loose figure.
"""

from senbonzakura import benchmarks


def test_suite_run_asks_for_no_budget_unless_one_is_given():
    assert benchmarks.build_parser().parse_args(["run", "ifeval", "--model", "m"]).max_new is None
    assert benchmarks.build_parser().parse_args(["run", "ifeval", "--model", "m", "--max-new", "700"]).max_new == 700


def test_each_generated_set_gets_its_own_budget_and_an_explicit_one_wins():
    assert benchmarks.reply_budget("ifeval", None) == 1280
    assert benchmarks.reply_budget("gsm8k", None) == 1536
    assert benchmarks.reply_budget("mmlu-redux", None) == benchmarks.DEFAULT_REPLY_BUDGET == 512
    assert benchmarks.reply_budget("ifeval", 700) == 700
