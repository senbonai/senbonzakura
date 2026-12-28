# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Item loading and hashing: the Rust path must match the Python one exactly."""
import hashlib

import pytest
from _bench_items_parity import _both

from senbonzakura import benchmarks as B


def test_hash_matches_hashlib_on_both_paths():
    for data in [b"", b"abc", bytes(range(256)) * 300]:
        python, rust = _both(B.sha256_bytes, data)
        assert python == rust == ("ok", hashlib.sha256(data).hexdigest())


@pytest.mark.parametrize("text", [
    '{"id": "a", "prompt": "x"}\n',
    '{"id": "a", "prompt": "x"}\r\n\r\n{"id": "b", "prompt": "y"}',
    '\n  \n{"id": "a", "prompt": "x"}\n',
    '{"id": "a", "prompt": "x"}\n{bad json\n',
    "[1, 2]\n",
    '{"id": "a"}\n',
    "",
    "\n\n",
    '{"id": 1, "prompt": "caf\u00e9 \\u00e9 \U0001F600"}\r{"id": 2, "prompt": "z"}\n',
])
def test_read_items_matches_python_on_text_shapes(tmp_path, text):
    path = tmp_path / "items.jsonl"
    path.write_bytes(text.encode("utf-8"))
    python, rust = _both(B.read_items, path)
    assert python == rust


def test_read_items_refuses_bytes_that_are_not_utf8_on_both_paths(tmp_path):
    path = tmp_path / "items.jsonl"
    path.write_bytes(b'{"id": 1, "prompt": "\xff"}\n')
    python, rust = _both(B.read_items, path)
    assert python[0] == "err" and python == rust


def test_read_items_error_order_matches_python_when_bad_json_precedes_bad_utf8(tmp_path):
    # Both lines sit in one 8 KiB read, so Python decodes the chunk first and reports the bytes.
    path = tmp_path / "same_chunk.jsonl"
    path.write_bytes(b"{bad json\n{\"id\": 1, \"prompt\": \"\xff\"}\n")
    python, rust = _both(B.read_items, path)
    assert python[0] == "err" and "UnicodeDecodeError" in python[1]
    assert python == rust


def test_read_items_error_order_matches_python_when_bad_json_is_in_an_earlier_chunk(tmp_path):
    # The bad JSON line ends before the 8 KiB boundary, so Python parses it before the bad bytes.
    path = tmp_path / "earlier_chunk.jsonl"
    padding = b"x" * 9000
    path.write_bytes(b"{bad json\n" + padding + b"\n{\"id\": 1, \"prompt\": \"\xff\"}\n")
    python, rust = _both(B.read_items, path)
    assert python[0] == "err" and "not valid JSON" in python[2]
    assert python == rust


