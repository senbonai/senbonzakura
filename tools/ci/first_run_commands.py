#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Pick the commands the documented developer setup executes, and refuse to guess which ones.

WHY A MARKER AND NOT CONTENT

The documented-first-run job runs the developer setup CONTRIBUTING.md shows, as written, from this
checkout. It used to find the block by content, which stops being safe as soon as a page holds two
blocks that look alike. The obvious repair, taking the first match, fails silently: reorder the page
and the job runs something else without saying so.

So the block the job runs is named by an HTML comment directly above it. The comment is invisible on
the rendered page. A block is selected by the marker that names it, not by where it sits or what it
happens to say. Every refusal here stops the job with a reason: a marker missing, a marker repeated,
or a marker that is not directly followed by a ```sh fence.

The block runs as written. Nothing is substituted, so the job tests the same commands a contributor
types.
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]

CONTRIBUTING = "CONTRIBUTING.md"
INSTALL_MARKER = "documented-first-run: install"

_FENCE_AFTER_MARKER = re.compile(r"\s*```sh\n(?P<body>.*?)```", re.DOTALL)


class FirstRunError(Exception):
    """A refusal a person can act on. The message is the whole reason, so the job log is enough."""


def marked_block(text, marker, path):
    """The body of the ```sh block that the marker names, and nothing else."""
    token = f"<!-- {marker} -->"
    count = text.count(token)
    if count != 1:
        raise FirstRunError(
            f"{path} has {count} `{token}` markers and needs exactly one, because the job cannot "
            f"tell which block the documentation means otherwise. Put the marker directly above "
            f"the ```sh block it names.")
    match = _FENCE_AFTER_MARKER.match(text.split(token, 1)[1])
    if match is None:
        raise FirstRunError(
            f"the `{token}` marker in {path} is not directly followed by a ```sh block. Move the "
            f"marker so that it sits directly above that block, with only whitespace between.")
    return match.group("body")


def _read(root, rel):
    try:
        return (root / rel).read_text(encoding="utf-8")
    except (OSError, ValueError) as exc:
        raise FirstRunError(f"cannot read {rel}: {exc}") from exc


def build(root, out):
    """Write install.sh into `out`, and return the commands it holds."""
    install = marked_block(_read(root, CONTRIBUTING), INSTALL_MARKER, CONTRIBUTING)
    out.mkdir(parents=True, exist_ok=True)
    (out / "install.sh").write_text(install, encoding="utf-8")
    return install


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--out", required=True, type=pathlib.Path,
                        help="directory to write install.sh into")
    parser.add_argument("--root", default=ROOT, type=pathlib.Path,
                        help="repository root to read the documentation from")
    args = parser.parse_args(argv)
    try:
        install = build(args.root, args.out)
    except FirstRunError as exc:
        print(f"first-run: {exc}", file=sys.stderr)
        return 1
    print("--- install ---")
    print(install)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
