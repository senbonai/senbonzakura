#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Write `rust/crates/sz-bench-checks/src/tables.rs` from the running interpreter, then format it.

Run it with the CPython whose Unicode version the desktop app ships:
`python3.14 tools/dev/gen_bench_checks_tables.py`. `rustfmt` must be on the path.
"""
from __future__ import annotations

import os
import platform
import re
import string
import subprocess
import tempfile
import unicodedata
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "rust" / "crates" / "sz-bench-checks" / "src" / "tables.rs"
SIGMA_DOC = ("/// Bit 1: case ignorable. Bit 2: cased and not case ignorable (read only for characters that are not "
             "ignorable).")


def code_points():
    return (cp for cp in range(0x110000) if not 0xD800 <= cp <= 0xDFFF)


def flags(char):
    tests = (char.isspace(), char.isalpha(), char.isdecimal(), char.isalnum(), char.isupper(), char.islower(),
             not (char + "A").isupper(), not (char + "a").islower())
    return sum(1 << bit for bit, held in enumerate(tests) if held)


def sigma_flags(char):
    """Read off how CPython lower cases a capital sigma that has `char` after it."""
    final = "\u03c2"
    alone = ("A\u03a3" + char).lower()[1] == final
    before_a_letter = ("A\u03a3" + char + "A").lower()[1] == final
    if not alone:
        return 2
    return 0 if before_a_letter else 1


def runs(value_of):
    """`(start, end, value)` for each run of neighbouring code points with the same non zero value."""
    found = []
    for cp in code_points():
        value = value_of(chr(cp))
        if not value:
            continue
        if found and found[-1][1] == cp - 1 and found[-1][2] == value:
            found[-1][1] = cp
        else:
            found.append([cp, cp, value])
    return found


def hexes(values):
    return ", ".join(f"0x{v:X}" for v in values)


def render():
    stamp = f"CPython {platform.python_version()}"
    version = unicodedata.unidata_version
    out = [f"// Generated from {stamp} (Unicode {version}): each character's string predicates, its lower-case",
           "// mapping and the sigma context, probed by asking CPython directly. Regenerate rather than edit, so the",
           "// tables cannot drift from the interpreter the parity tests compare against.",
           "// Written by tools/dev/gen_bench_checks_tables.py.",
           "/// The Unicode version these tables describe.",
           f'pub const UNICODE_VERSION: &str = "{version}";',
           "pub const FLAG_RUNS: &[(u32, u32, u8)] = &["]
    out += [f"(0x{a:X}, 0x{b:X}, {v})," for a, b, v in runs(flags)]
    out += ["];", "pub const IGNORECASE_CLASSES: [&[u32]; 26] = ["]
    for letter in string.ascii_lowercase:
        pattern = re.compile(letter, re.IGNORECASE)
        out.append(f"&[{hexes(cp for cp in code_points() if pattern.fullmatch(chr(cp)))}],")
    out += ["];", "", f"// {stamp}, Unicode {version}", "pub const LOWER_FULL: &[(u32, &[u32])] = &["]
    out += [f"(0x{cp:X}, &[{hexes(map(ord, chr(cp).lower()))}])," for cp in code_points() if chr(cp).lower() != chr(cp)]
    out += ["];", SIGMA_DOC, "pub const SIGMA_RUNS: &[(u32, u32, u8)] = &["]
    out += [f"(0x{a:X}, 0x{b:X}, {v})," for a, b, v in runs(sigma_flags)]
    out += ["];"]
    return "\n".join(out) + "\n"


def main():
    handle, name = tempfile.mkstemp(dir=OUT.parent, suffix=".rs")
    temp = Path(name)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(render())
        subprocess.run(["rustfmt", "--edition", "2021", str(temp)], check=True, timeout=120)
        temp.chmod(0o644)
        temp.replace(OUT)
    finally:
        temp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
