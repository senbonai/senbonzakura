# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The Rust path for drawing a benchmark's questions, behind a switch.

`benchmarks.choose` is the Python draw, and it stays the default. Setting `SENBONZAKURA_BENCH_ITEMS` to
`rust` routes the same call through `senbonzakura._native`, which reproduces CPython's
`random.Random(seed).sample` exactly. The two must choose the same items; the parity tests in
`tests/test_bench_items_parity.py` check that for every benchmark seed the engine uses.

Any other value of the switch is refused, so a typo never silently runs the path it did not name.
"""
from __future__ import annotations

import os

from .benchmarks import BenchmarkError

#: The switch. Unset or `python` takes the Python draw; `rust` takes the native one.
ITEMS_ENV = "SENBONZAKURA_BENCH_ITEMS"
PYTHON = "python"
RUST = "rust"


def use_rust(env=None):
    """True when the switch names the Rust path. Any value other than `python`, `rust` or empty is refused."""
    env = os.environ if env is None else env
    value = (env.get(ITEMS_ENV) or PYTHON).strip().lower()
    if value == RUST:
        return True
    if value == PYTHON:
        return False
    raise BenchmarkError(f"{ITEMS_ENV} is {value!r}, but it must be {PYTHON!r} or {RUST!r}. "
                         f"Unset it to use the Python path.")


def choose_rust(items, n, skip, seed):
    """`benchmarks.choose` through the native draw: the same items, in the same order, as the Python draw."""
    from . import _native

    # A skip that leaves nothing is a BenchmarkError, as in the Python draw. A negative n is CPython's own
    # ValueError, raised unchanged, because the Python draw raises that from `sample` itself.
    try:
        indices = _native.bench_choose_indices(len(items), skip, n, seed)
    except _native.BenchSkipError as e:
        raise BenchmarkError(str(e)) from e
    return [items[i] for i in indices]


# The functions below are called from `benchmarks.py` after its own switch check. Each returns None for an
# item or a file it does not take (a missing key, a field of an unexpected type). The caller then runs its
# Python body, which raises whatever it always raised, so an odd shape never changes behaviour.

def _native_module():
    from . import _native

    return _native


def _refused(e):
    return BenchmarkError(str(e))


def sha256_hex_rust(data):
    """The SHA-256 hex of `data` through the native module."""
    return _native_module().bench_sha256_hex(bytes(data))


def read_items_rust(path):
    """`benchmarks.read_items` through the native line numbering, with the JSON and shape checks kept in Python."""
    import json
    from pathlib import Path

    text = Path(path).read_bytes().decode("utf-8")  # the same codec and strictness as open(encoding="utf-8")
    items = []
    for number, line in _native_module().bench_item_lines(text):
        try:
            row = json.loads(line)
        except ValueError as e:
            raise BenchmarkError(f"{path} line {number} is not valid JSON ({e}).") from e
        if not isinstance(row, dict) or "id" not in row or "prompt" not in row:
            raise BenchmarkError(f"{path} line {number} is not an item with an id and a prompt.")
        items.append(row)
    if not items:
        raise BenchmarkError(f"{path} holds no items.")
    return items


