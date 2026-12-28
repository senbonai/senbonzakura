# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
"""Error paths of the Rust IFEval binding: argument types, refusals and the flag table.

The parity tests compare values with the Python scorer. These tests call the native functions directly
and check what the binding does with input it cannot take, so every refusal has a test.
"""

import pytest

from senbonzakura import _native


def test_a_bool_argument_is_refused_with_a_type_error():
    with pytest.raises(TypeError, match="is a bool"):
        _native.bench_checks_score("text", ["keywords:frequency"], [{"keyword": True}])


def test_a_float_argument_is_refused_with_a_type_error():
    with pytest.raises(TypeError, match="is not an integer, text or a list"):
        _native.bench_checks_score("text", ["keywords:frequency"], [{"frequency": 1.5}])


def test_a_list_of_non_text_is_refused_with_a_type_error():
    with pytest.raises(TypeError):
        _native.bench_checks_score("text", ["keywords:existence"], [{"keywords": [1, 2]}])


def test_a_malformed_relation_is_a_value_error_that_names_the_refusal():
    with pytest.raises(ValueError, match="refused the arguments"):
        _native.bench_checks_score(
            "text",
            ["keywords:frequency"],
            [{"keyword": "x", "frequency": 1, "relation": "about"}],
        )


def test_a_letter_argument_longer_than_one_character_is_a_value_error():
    with pytest.raises(ValueError, match="one character"):
        _native.bench_checks_score(
            "text",
            ["keywords:letter_frequency"],
            [{"letter": "ab", "let_frequency": 1, "let_relation": "at least"}],
        )


def test_a_pattern_that_needs_regex_syntax_returns_none_for_the_python_scorer():
    result = _native.bench_checks_score(
        "a.b here",
        ["keywords:frequency"],
        [{"keyword": "a.b", "frequency": 1, "relation": "at least"}],
    )
    assert result is None


def test_the_flag_table_names_each_bit_once():
    bits = _native.bench_checks_flag_bits()
    assert set(bits) == {"space", "alpha", "decimal", "alnum", "upper", "lower", "bad_upper", "bad_lower"}
    assert sorted(bits.values()) == [1, 2, 4, 8, 16, 32, 64, 128]


def test_char_flags_gives_one_byte_per_character():
    flags = _native.bench_checks_char_flags("aA1 \u00e9")
    assert isinstance(flags, bytes)
    assert len(flags) == 5
