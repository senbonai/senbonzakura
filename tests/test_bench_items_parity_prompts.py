# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Prompt text for each kind of item: the Rust path must match the Python one byte for byte."""
import pytest
from _bench_items_parity import _both

from senbonzakura import benchmarks as B

LETTER_ITEMS = [
    {"id": "a", "prompt": "  Q?  ", "choices": ["x", "y"], "meta": {"subject": "high_school_math"}},
    {"id": "b", "prompt": "Q\x1c", "choices": ["x", "y", "z"]},
    {"id": "c", "prompt": "Q", "choices": ["x"]},
    {"id": "d", "prompt": "Q", "choices": [str(i) for i in range(16)]},
    {"id": "e", "prompt": "Q", "choices": [str(i) for i in range(17)]},
    {"id": "f", "prompt": "Q", "choices": [1, 2]},
    {"id": "g", "prompt": "Q", "choices": ["a", "b"], "meta": {"category": ""}},
    {"id": "h", "choices": ["a", "b"]},
    {"id": 7, "prompt": "Q", "choices": ["a", "b"]},
    {"id": "i", "prompt": "Q", "choices": []},
    {"id": "j", "prompt": "\u00a0\u00fcn\u00ef\u3000", "choices": ["\u00e9", "\u00fc"], "meta": {"subject": "x"}},
    {"id": "k", "prompt": "Q", "choices": ["a", "b"], "meta": {"subject": "two_words_here"}},
    {"id": "l", "prompt": "Q", "choices": "ab"},
    {"id": "m", "prompt": 5, "choices": ["a", "b"]},
    {"prompt": "no id", "choices": ["a", "b"]},
]


@pytest.mark.parametrize("item", LETTER_ITEMS, ids=lambda it: str(it.get("id", "noid")))
def test_letter_prompt_matches_python_for_every_shape(item):
    python, rust = _both(B.letter_prompt, item)
    assert python == rust


@pytest.mark.parametrize("item", LETTER_ITEMS, ids=lambda it: str(it.get("id", "noid")))
def test_mc_loglik_requests_match_python_for_every_shape(item):
    python, rust = _both(B.mc_loglik_requests, item)
    assert python == rust


LIKELIHOOD_ITEMS = [
    {"id": "l1", "prompt": "The end of the", "answer": " door"},
    {"id": "l2", "prompt": "Passage", "answer": 42},
    {"id": "l3", "prompt": 9, "answer": "x"},
    {"id": "l4", "prompt": "P"},
    {"id": "w1", "prompt": "", "choices": ["red", "blue"],
     "meta": {"prefix": "The cat sat on the ", "suffix": " mat."}},
    {"id": "w2", "prompt": "", "choices": ["red"], "meta": {"prefix": "a", "suffix": "b"}},
    {"id": "w3", "prompt": "", "choices": ["red"], "meta": {"prefix": "a"}},
    {"id": "w4", "prompt": "", "choices": [], "meta": {"prefix": "a", "suffix": "b"}},
    {"id": "w5", "prompt": "", "choices": None, "meta": {"prefix": "a", "suffix": "b"}},
    {"id": "w6", "prompt": "", "choices": ["x"], "meta": {"prefix": 1, "suffix": "b"}},
    {"id": "w7", "prompt": "", "choices": ["x"], "meta": "not a dict"},
    {"id": "w8", "prompt": "", "choices": ["x", 2], "meta": {"prefix": "a", "suffix": "b"}},
    {"id": "o1", "prompt": "P", "choices": [" a ", "b"]},
    {"id": "o2", "prompt": "P", "choices": []},
    {"id": "o3", "prompt": "P", "choices": "abc"},
    {"id": "o4", "prompt": "P", "choices": [3, 4]},
    {"id": "o5", "choices": ["a"]},
]


@pytest.mark.parametrize("name", ["lambada", "winogrande", "hellaswag"])
@pytest.mark.parametrize("item", LIKELIHOOD_ITEMS, ids=lambda it: str(it.get("id", "noid")))
def test_likelihood_requests_match_python_for_every_set_kind(name, item):
    python, rust = _both(B.likelihood_requests, name, item)
    assert python == rust


@pytest.mark.parametrize("item", [["id", "x"], "not an item", 7, None])
def test_prompts_match_python_for_values_that_are_not_objects(item):
    python, rust = _both(B.letter_prompt, item)
    assert python == rust
    python, rust = _both(B.likelihood_requests, "hellaswag", item)
    assert python == rust


def test_the_blank_rule_refuses_with_the_python_sentence_on_both_paths():
    item = {"id": "w9", "prompt": "", "choices": ["x"], "meta": {"prefix": "a"}}
    python, rust = _both(B.likelihood_requests, "winogrande", item)
    assert python[0] == "err" and python == rust


def test_the_rust_path_takes_well_formed_items_rather_than_falling_back():
    # Guards the parity above: if every case fell back to Python, the parity would prove nothing.
    from senbonzakura import benchmarks_items as BI2

    assert BI2.letter_prompt_rust(LETTER_ITEMS[0]) is not None
    assert BI2.mc_loglik_requests_rust(LETTER_ITEMS[0]) is not None
    assert BI2.likelihood_requests_rust("hellaswag", LIKELIHOOD_ITEMS[12]) is not None
    assert BI2.likelihood_requests_rust("winogrande", LIKELIHOOD_ITEMS[4]) is not None
