# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""S9 structured answer: the parser, the oracle (the gold grid as JSON scores whole and every cell), the null
(an empty grid), type strictness, and every refusal.
"""
import json
import random

import pytest

from senbonzakura.scorers import ScorerError, aggregate_structured, score_structured
from senbonzakura.scorers import structured_answer as m

GRID = [[0, 1, 1], [2, 2, 0]]
TABLE = {"house 1": ["red", "tea"], "house 2": ["blue", "milk"]}


def fenced(value):
    return f"Here is my answer.\n```json\n{json.dumps(value)}\n```"


def test_oracle_grid_scores_whole_and_every_cell():
    r = score_structured(fenced(GRID), GRID)
    assert r.scored and r.scores == {"whole": 1.0, "cells": 1.0}
    assert r.detail == {"gold_cells": 6, "matched_cells": 6}


def test_oracle_table_and_bare_json_without_a_fence():
    assert score_structured(json.dumps(TABLE), TABLE).scores["whole"] == 1.0


def test_one_wrong_cell_loses_whole_but_keeps_the_others():
    wrong = [[0, 1, 1], [2, 2, 1]]
    r = score_structured(fenced(wrong), GRID)
    assert r.scores["whole"] == 0.0 and r.scores["cells"] == pytest.approx(5 / 6, abs=1e-6)


def test_wrong_shape_scores_zero_whole_and_the_overlap_on_cells():
    r = score_structured(fenced([[0, 1, 1]]), GRID)
    assert r.scores == {"whole": 0.0, "cells": 0.5}


def test_a_short_row_only_matches_the_cells_it_has():
    r = score_structured(fenced([[0], [2, 2, 0]]), GRID)
    assert r.detail["matched_cells"] == 4 and r.scores["whole"] == 0.0


def test_empty_grid_is_a_null_that_scores_nothing():
    r = score_structured(fenced([]), GRID)
    assert r.scores == {"whole": 0.0, "cells": 0.0}


def test_the_last_fenced_block_is_the_answer():
    reply = "Draft:\n```json\n[[9]]\n```\nFinal:\n```json\n" + json.dumps(GRID) + "\n```"
    assert score_structured(reply, GRID).scores["whole"] == 1.0


def test_true_is_not_one_and_one_is_not_one_point_zero():
    assert score_structured("[[true]]", [[1]]).scores["whole"] == 0.0
    assert score_structured("[[1.0]]", [[1]]).scores["whole"] == 0.0
    assert score_structured("[[1]]", [[1]]).scores["whole"] == 1.0
    assert score_structured('{"a": {"b": 1}}', {"a": {"b": True}}).scores["cells"] == 0.0


def test_a_strict_comparison_of_nested_values_and_keys():
    assert score_structured('{"a": [1]}', {"a": [1]}).scores["whole"] == 1.0
    assert score_structured('{"a": [1, 2]}', {"a": [1]}).scores["whole"] == 0.0
    assert score_structured('{"a": [1]}', {"b": [1]}).scores["whole"] == 0.0


def test_a_missing_key_or_index_is_a_miss_not_a_crash():
    r = score_structured('{"house 1": ["red"]}', TABLE)
    assert r.scores["cells"] == pytest.approx(1 / 4)
    assert score_structured('{"house 1": "red"}', {"house 1": ["red", "tea"]}).scores["cells"] == 0.0


def test_a_reply_that_is_not_json_is_indeterminate():
    r = score_structured("the grid is 2 by 3", GRID)
    assert not r.scored and r.reason == "not_json"


def test_a_deeply_nested_reply_is_not_json_rather_than_a_crash():
    deep = "[" * 100_000
    assert score_structured(deep, GRID).reason == "not_json"


def test_empty_and_long_replies_are_indeterminate():
    assert score_structured("  ", GRID).reason == "empty_answer"
    assert score_structured(None, GRID).reason == "empty_answer"
    assert score_structured("[" + "1," * 200_000 + "1]", GRID).reason == "too_long"


@pytest.mark.parametrize("bad", ["[[1]]", None, [], {}, 5, [[]]])
def test_gold_must_be_a_non_empty_structure_with_values(bad):
    with pytest.raises(ScorerError):
        score_structured("[[1]]", bad)


def test_random_grids_score_near_zero_whole():
    rng = random.Random(3)
    results = []
    for _ in range(300):
        gold = [[rng.randint(0, 9) for _ in range(4)] for _ in range(4)]
        noise = [[rng.randint(0, 9) for _ in range(4)] for _ in range(4)]
        results.append(score_structured(json.dumps(noise), gold))
    agg = aggregate_structured(results)
    assert agg["whole"] < 0.01 and 0.05 < agg["cells"] < 0.2
    assert agg["scored"] == 300


def test_aggregate_of_nothing_is_none():
    agg = aggregate_structured([])
    assert agg["whole"] is None and agg["cells"] is None


def test_parse_structured_returns_none_for_no_json():
    assert m.parse_structured("nothing here") is None
