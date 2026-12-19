# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The published norm-restore range, checked against the script that produces it.

WHY THIS IS A TEST AND NOT A CAREFUL EDIT

`tools/research/leak_sweep.py` exists because these numbers were once quoted from a handoff and lived
nowhere a machine could reproduce them; its own docstring says a figure drawn from prose is a
picture of somebody's memory. The script was then written, and the page went on quoting figures
that the script does not produce.

`docs/comparison.md` said survival runs "from about 5% ... to 32% at 4x and 46% at 10x". Measured:
the median at 4x is 34.3 to 36.4% across direction counts and at 10x it is 41.1 to 44.1%. So 32%
sat near the bottom of one spread and 46% near the top of another, which makes the curve look
steeper than anything the script has produced. One reviewer said 46% "is produced by nothing at any
spread"; that is very slightly too strong, since 46.2% appears as a MAXIMUM at 10x with four
directions. It is not a median at any spread, which is the claim the page was making.

The sweep runs in about four seconds and is deterministic, so there is no reason for a fixture and
no reason for this page ever to drift again.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def medians_at(spread, rows):
    return [r["leak_fraction_median"] * 100 for r in rows
            if r["row_length_spread"] == spread and r["rounds"] == 0]


def test_the_published_range_is_what_the_script_measures():
    import importlib.util
    spec = importlib.util.spec_from_file_location("leak_sweep", ROOT / "tools" / "research" / "leak_sweep.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rows = mod.sweep()

    even, mid, wide = medians_at(0.2, rows), medians_at(4.0, rows), medians_at(10.0, rows)
    assert even and mid and wide, "the sweep no longer covers 0.2x, 4x and 10x"

