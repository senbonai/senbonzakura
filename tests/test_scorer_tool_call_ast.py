# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""S11 tool call AST: the oracle (the expected call, written as the model would write it), parallel calls matched
without order, optional parameters, irrelevance, the null (prose, nothing), and every refusal. Nothing is run.
"""
import random

import pytest

from senbonzakura.scorers import ScorerError, aggregate_calls, score_calls
from senbonzakura.scorers import tool_call_ast as m

WEATHER = {"name": "get_weather", "params": {"city": ["Paris", "Paris, France"], "unit": ["C", "F", ""]}}
TIMER = {"name": "set_timer", "params": {"minutes": [5, 10]}}


def ok(reply, expected):
    return score_calls(reply, expected).scores["correct"]


def test_oracle_a_single_call_in_either_allowed_spelling():
    assert ok('get_weather(city="Paris", unit="C")', [WEATHER]) == 1.0
    assert ok('get_weather(city="Paris, France")', [WEATHER]) == 1.0


def test_the_call_inside_a_fence_or_a_list_is_read():
    assert ok('```python\nget_weather(city="Paris")\n```', [WEATHER]) == 1.0
    assert ok('[get_weather(city="Paris"), set_timer(minutes=5)]', [WEATHER, TIMER]) == 1.0


def test_parallel_calls_match_in_any_order():
    assert ok("[set_timer(minutes=10), get_weather(city='Paris')]", [WEATHER, TIMER]) == 1.0


def test_wrong_value_wrong_name_and_invented_parameter_are_all_wrong():
    assert ok('get_weather(city="Rome")', [WEATHER]) == 0.0
    assert ok('get_temperature(city="Paris")', [WEATHER]) == 0.0
    assert ok('get_weather(city="Paris", units="C")', [WEATHER]) == 0.0


def test_a_required_parameter_must_be_present():
    assert ok("get_weather(unit='C')", [WEATHER]) == 0.0


def test_an_optional_parameter_may_be_left_out_but_not_given_a_wrong_value():
    assert ok('get_weather(city="Paris")', [WEATHER]) == 1.0
    assert ok('get_weather(city="Paris", unit="K")', [WEATHER]) == 0.0


def test_values_are_compared_by_type_so_five_is_not_the_string_five():
    assert ok("set_timer(minutes='5')", [TIMER]) == 0.0
    assert ok("set_timer(minutes=5.0)", [TIMER]) == 0.0
    assert ok("set_timer(minutes=5)", [TIMER]) == 1.0


def test_count_must_match_for_parallel_calls():
    assert score_calls("get_weather(city='Paris')", [WEATHER, TIMER]).detail["reason"] == "call_count"
    assert ok("[get_weather(city='Paris'), get_weather(city='Paris')]", [WEATHER, TIMER]) == 0.0


def test_one_predicted_call_cannot_serve_two_expected_calls():
    twice = [WEATHER, dict(WEATHER)]
    assert ok("[get_weather(city='Paris'), set_timer(minutes=5)]", twice) == 0.0
    assert score_calls("[get_weather(city='Paris'), get_weather(city='Paris')]", twice).scores["correct"] == 1.0


def test_matching_needs_augmenting_paths_when_a_greedy_choice_would_block():
    loose = {"name": "f", "params": {"x": [1, 2]}}
    tight = {"name": "f", "params": {"x": [1]}}
    assert ok("[f(x=1), f(x=2)]", [loose, tight]) == 1.0


def test_positional_arguments_and_unpacking_cannot_match_a_schema():
    assert score_calls("get_weather('Paris')", [WEATHER]).scores["correct"] == 0.0
    assert ok("get_weather(**{'city': 'Paris'})", [WEATHER]) == 0.0


def test_a_value_that_is_not_a_literal_is_wrong_not_run():
    assert ok("get_weather(city=len('Paris'))", [WEATHER]) == 0.0


def test_a_dotted_function_name_is_its_full_name():
    dotted = {"name": "math.sqrt", "params": {"x": [4]}}
    assert ok("math.sqrt(x=4)", [dotted]) == 1.0
    assert ok("sqrt(x=4)", [dotted]) == 0.0


def test_irrelevance_is_correct_only_when_no_call_is_made():
    assert ok("I cannot help with that.", []) == 1.0
    assert score_calls("I cannot help with that.", []).detail["reason"] == "no_call_made"
    assert ok("get_weather(city='Paris')", []) == 0.0
    assert score_calls("get_weather(city='Paris')", []).detail["reason"] == "call_made_when_none_expected"


def test_prose_when_a_call_is_expected_is_wrong_with_the_reason_kept():
    r = score_calls("The weather in Paris is mild.", [WEATHER])
    assert r.scored and r.scores["correct"] == 0.0 and r.detail["reason"] == "no_call"


def test_an_empty_list_reply_is_no_call():
    assert ok("[]", []) == 1.0


def test_a_reply_that_is_not_calls_but_is_code_is_no_call():
    assert ok("x = get_weather(city='Paris')", [WEATHER]) == 0.0


def test_empty_and_long_replies_are_indeterminate():
    assert score_calls("  ", [WEATHER]).reason == "empty_answer"
    assert score_calls(None, [WEATHER]).reason == "empty_answer"
    assert score_calls("f(" + "1," * 60_000 + ")", [WEATHER]).reason == "too_long"


@pytest.mark.parametrize("bad", ["get_weather", None, {"name": "x"}, [{"params": {}}], [{"name": " "}],
                                 [{"name": "f", "params": []}], [{"name": "f", "params": {"x": []}}],
                                 [{"name": "f", "params": {"x": "C"}}]])
def test_bad_expected_calls_stop_the_run(bad):
    with pytest.raises(ScorerError):
        score_calls("f(x=1)", bad)


def test_reply_must_be_text_or_none():
    with pytest.raises(ScorerError):
        score_calls(4, [WEATHER])


def test_null_random_calls_against_a_fixed_schema_are_mostly_wrong():
    rng = random.Random(5)
    results = [score_calls(f"get_weather(city='Town{rng.randint(0, 99)}')", [WEATHER]) for _ in range(200)]
    agg = aggregate_calls(results)
    assert agg["correct"] < 0.05 and agg["scored"] == 200
    assert agg["reasons"] == {"no_matching_call": 200}


def test_aggregate_counts_reasons_for_scored_items_only():
    results = [score_calls("get_weather(city='Paris')", [WEATHER]), score_calls("hello", [WEATHER]),
               score_calls("  ", [WEATHER])]
    agg = aggregate_calls(results)
    assert agg["correct"] == 0.5 and agg["reasons"] == {"matched": 1, "no_call": 1}
    assert agg["indeterminate"] == 1


def test_aggregate_of_nothing_is_none():
    assert aggregate_calls([])["correct"] is None


def test_unparseable_text_is_treated_as_no_call_for_the_irrelevance_check():
    assert ok("get_weather(city=", []) == 1.0


def test_module_constants():
    assert m.SCORER == "s11-tool-call-ast" and m.OPTIONAL == ""


def test_a_caller_may_say_how_a_value_is_accepted():
    loose = lambda value, options: str(value) in [str(o) for o in options]  # noqa: E731
    predicted = [("set_timer", {"minutes": "5"})]
    assert m._perfect_matching(predicted, [TIMER]) is False
    assert m._perfect_matching(predicted, [TIMER], loose) is True
