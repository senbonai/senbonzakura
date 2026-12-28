# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The result writer: the native text must equal `json.dumps(result, indent=2)`."""
import json

import pytest

from _bench_items_parity import _outcome
from senbonzakura import benchmarks_items as BI
from senbonzakura.benchmarks_items import ITEMS_ENV


RESULTS = [
    {"benchmark": "mmlu", "revision": "abc", "n_items": 3, "seed": 0, "tells_you": None,
     "acc": {"correct": 2, "n": 3, "rate": 0.6667, "ci95": [0.2077, 0.9385]},
     "route": {"kind": "transformers"}, "flag": True, "off": False, "items": [], "empty": {}},
    {"benchmark": "caf\u00e9 \U0001F600", "rate": 1e16, "tiny": 0.00001, "neg": -0.0, "big": 10 ** 30,
     "nan": float("nan"), "inf": float("-inf"), "pair": (1, "two"), "seconds": 12.5000001},
    {"seconds": 1 / 3, "rate": 2.5e-7, "ints": [1, -2, 0]},
]


@pytest.mark.parametrize("result", RESULTS, ids=["plain", "unicode-and-edges", "floats"])
def test_result_text_matches_json_dumps_indent_two(result):
    rust = _outcome(BI.result_text, result, switch=True)
    assert rust == ("ok", json.dumps(result, indent=2))


def test_result_text_falls_back_to_json_for_a_value_the_native_writer_refuses(monkeypatch):
    # A set is not a JSON value: json refuses it, and so must the switched path.
    monkeypatch.setenv(ITEMS_ENV, "rust")
    with pytest.raises(TypeError):
        BI.result_text({"a": {1, 2}})


