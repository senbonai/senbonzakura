# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Read a model from a folder of held files and record it under its real path.

A caller that has to be sure which bytes are loaded opens the model's files itself and hands over a folder of links to
the open handles. That folder is `<anywhere>/.senbonzakura-held<real path of the model folder>`, so every part of the
real path is still there and the real one is what follows the marker. Reading uses the path as given. Anything
written down about the model goes through `real` for a single path, or `restore` for a whole text.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

MARKER = ".senbonzakura-held"

_HELD_TARGET = re.compile(r"/proc/[0-9]+/fd/[0-9]+")
_prefixes: set[str] = set()


def _split(text):
    """`(prefix, rest)` around the marker folder, or None when `text` is not inside one."""
    head, found, rest = text.partition(f"/{MARKER}/")
    return (f"{head}/{MARKER}", f"/{rest}") if found else None


def note(*values):
    """Remember the held folders named in `values`, so `restore` can find them in a text."""
    for value in values:
        parts = _split(value) if isinstance(value, str) else None
        if parts is not None:
            prefix = parts[0]
            # An argument written as `--model=/path` carries its flag in front of the path.
            _prefixes.add(prefix[prefix.index("/"):])


def real(path):
    """The real path behind a held one, as text. Anything else is returned as it was given."""
    if not isinstance(path, (str, os.PathLike)):
        return path
    text = os.fspath(path)
    parts = _split(text) if isinstance(text, str) else None
    if parts is None:
        return path
    note(text)
    return parts[1]


def restore(text):
    """`text` with every held path in it written as the real one, plain or escaped as JSON."""
    note(*sys.argv)
    for prefix in sorted(_prefixes, key=len, reverse=True):
        for form in {prefix, json.dumps(prefix)[1:-1], json.dumps(prefix, ensure_ascii=False)[1:-1]}:
            text = text.replace(f"{form}/", "/")
    return text


class _Restoring:
    """A text stream that names a held model by its real path. Everything but `write` is the stream's own."""

    def __init__(self, stream):
        self._stream = stream

    def write(self, text):
        self._stream.write(restore(text))
        return len(text)

    def __getattr__(self, name):
        return getattr(self._stream, name)


def restore_output(argv):
    """When `argv` names a held folder, write what this command prints with the real path."""
    if any(isinstance(a, str) and _split(a) for a in argv):
        note(*argv)
        sys.stdout = _Restoring(sys.stdout)
        sys.stderr = _Restoring(sys.stderr)


def is_held(path):
    """Whether `path` is a link to an open handle in a held folder."""
    path = Path(path)
    return bool(_split(str(path.absolute())) and path.is_symlink() and _HELD_TARGET.fullmatch(os.readlink(path)))


def link_target(path):
    """What a new link to `path` should point at: the file's resolved path, or the held link itself, because resolving
    that one would read the file by its name again.
    """
    path = Path(path)
    if is_held(path):
        return path.absolute()
    return path.resolve()
