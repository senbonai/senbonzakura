# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Shared helpers for the parity tests of the benchmark items, prompts and writer.

Each case runs the same call twice, once with the switch unset (the Python body) and once with
`SENBONZAKURA_BENCH_ITEMS=rust`, and compares the value, or the exception's type and message.
"""
import os

from senbonzakura.benchmarks_items import ITEMS_ENV



def _outcome(fn, *args, switch):

    old = os.environ.pop(ITEMS_ENV, None)
    if switch:
        os.environ[ITEMS_ENV] = "rust"
    try:
        return ("ok", fn(*args))
    except Exception as e:  # compared, never swallowed: a difference fails the test below
        return ("err", type(e).__name__, str(e))
    finally:
        os.environ.pop(ITEMS_ENV, None)
        if old is not None:
            os.environ[ITEMS_ENV] = old


def _both(fn, *args):
    return _outcome(fn, *args, switch=False), _outcome(fn, *args, switch=True)

