#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Moves the README's front-page figure pins to one commit, and touches nothing else.

The figures in `assets/readme` are redrawn by the badge job, and a README that names an old commit
would keep showing the copy from that commit. So the job commits the redrawn figures first, then
names that commit here. This script rewrites only the pinned commit in the `assets/readme` URLs.
Every other URL, the shields badges included, is left exactly as it was.

It refuses a SHA that is not forty lowercase hex digits, because a short or branch name is the
promise that failed the banner: a branch can stop carrying the file without anything here changing.

EXIT CODES
  0  the README was rewritten, or was already pinned to that commit
  2  the SHA is not a full commit id
"""
import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
README = ROOT / "README.md"

#: `https://raw.githubusercontent.com/senbonai/senbonzakura/<sha>/assets/readme/...`, with the SHA
#: and the path around it kept as groups so only the SHA is replaced.
FIGURE_PIN = re.compile(
    r"(https://raw\.githubusercontent\.com/senbonai/senbonzakura/)"
    r"[0-9a-f]{40}"
    r"(/assets/readme/)")
FULL_SHA = re.compile(r"^[0-9a-f]{40}$")


def repin(text, sha):
    """The README text with every figure pin naming `sha`. Raises ValueError on a bad SHA."""
    if not FULL_SHA.match(sha):
        raise ValueError(f"{sha!r} is not a full 40-character commit id")
    return FIGURE_PIN.sub(lambda m: m.group(1) + sha + m.group(2), text)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Pin the README's figures to one commit.")
    ap.add_argument("--sha", required=True, help="the full commit id that holds the figures")
    ap.add_argument("--readme", type=Path, default=README)
    a = ap.parse_args(argv)
    try:
        text = a.readme.read_text(encoding="utf-8")
        out = repin(text, a.sha)
    except ValueError as e:
        print(f"cannot re-pin the README: {e}")
        return 2
    except OSError as e:
        print(f"cannot read or write {a.readme}: {e}")
        return 2
    if out != text:
        a.readme.write_text(out, encoding="utf-8")
        print(f"README figures now name {a.sha}")
    else:
        print(f"README figures already name {a.sha}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
