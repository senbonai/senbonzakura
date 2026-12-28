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
