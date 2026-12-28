# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Module-level patterns compiled on first use, and still matching exactly what they matched before.

Twenty-eight modules hold their regular expressions as `LazyPattern` objects instead of compiled
patterns. The equivalence tests here compile each one the old way, with `re.compile` from the same
source and flags, and check that the lazy object reports the same source and flags and gives the same
answers on a fixed set of strings. The unit tests pin the compile-on-first-use behaviour itself.
"""
import importlib
import re

import pytest

from senbonzakura._lazyre import LazyPattern

CONVERTED = (
    "behaviourset", "benchmarks_forms", "benchmarks_upstream", "capability", "chattemplate",
    "completion", "dataset", "editname", "envsetup", "fetch", "firsttoken", "ggufrun",
    "gguf_split", "hubcard", "imatrix", "modelcard", "modelmap", "prereg", "quantise", "say",
    "set_mismatch", "stock_edit", "streaming", "thinking", "track", "vllm_backend", "writers",
)

SAMPLES = (
    "", "a", "user", "Hello World", "owner/name", "owner/name@" + "a" * 40, "x" * 64,
    "<think>reasoning</think>answer", "<|im_start|>user", "[INST] hi [/INST]", "--flag-name",
    "model-00001-of-00004.gguf", "Qwen3-0.6B", "1.5B", "2024-01-01", "a\nb\nc", "ERROR: 3 of 9 tensor(s)",
    "computing over 512 chunks", "/home/someone/models", "sha256:" + "f" * 64, "\t  spaced  \n",
)


def test_nothing_is_compiled_until_the_pattern_is_used():
    pat = LazyPattern(r"a+b", 0)
    assert pat._compiled is None
    assert pat.search("xaab") is not None
    assert pat._compiled is not None


def test_a_later_call_reuses_the_same_compiled_pattern():
    pat = LazyPattern(r"\d+")
    pat.search("12")
    first = pat._compiled
    pat.search("34")
    assert pat._compiled is first


def test_source_and_flags_read_through_the_lazy_object():
    pat = LazyPattern(r"^x$", re.MULTILINE | re.IGNORECASE)
    reference = re.compile(r"^x$", re.MULTILINE | re.IGNORECASE)
    assert pat.pattern == reference.pattern
    assert pat.flags == reference.flags


def test_methods_give_the_compiled_answers():
    pat = LazyPattern(r"(?P<n>\d+)")
    reference = re.compile(r"(?P<n>\d+)")
    assert pat.sub("#", "a1b22") == reference.sub("#", "a1b22")
    assert pat.findall("a1b22") == reference.findall("a1b22")
    assert pat.match("7x").group("n") == "7"
    assert [m.start() for m in pat.finditer("1 2 3")] == [0, 2, 4]


def test_a_bad_pattern_fails_at_first_use_not_at_construction():
    pat = LazyPattern("(unclosed")
    with pytest.raises(re.error):
        pat.search("x")


def test_repr_names_the_source_and_flags():
    assert repr(LazyPattern("ab", re.IGNORECASE)) == f"LazyPattern('ab', flags={re.IGNORECASE!r})"


@pytest.mark.parametrize("name", CONVERTED)
def test_every_lazy_pattern_in_a_converted_module_matches_as_before(name):
    module = importlib.import_module(f"senbonzakura.{name}")
    lazies = {k: v for k, v in vars(module).items() if isinstance(v, LazyPattern)}
    assert lazies, f"{name} is listed as converted but holds no LazyPattern"
    for attr, lazy in lazies.items():
        reference = re.compile(lazy._source, lazy._flags)
        assert lazy.pattern == reference.pattern, f"{name}.{attr}"
        assert lazy.flags == reference.flags, f"{name}.{attr}"
        for sample in SAMPLES:
            got = lazy.search(sample)
            want = reference.search(sample)
            assert (got is None) == (want is None), f"{name}.{attr} on {sample!r}"
            if want is not None:
                assert got.span() == want.span(), f"{name}.{attr} on {sample!r}"
                assert got.groupdict() == want.groupdict(), f"{name}.{attr} on {sample!r}"
