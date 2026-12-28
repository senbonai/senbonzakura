# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The record an engine leaves for the desktop app when a gated set's file is not the pinned one.

The engine never sends anything. When a file's sha256 does not match the hash the catalogue or the set's
record names, the engine still fails loud for the person at the terminal, and, when the app has passed a path
in `SENBONZAKURA_MISMATCH_REPORT`, it also writes one JSON object there. The app reads the file after the run
and files the issue through its own path.

The record is one JSON object, written with sorted keys, on one line, with a trailing newline:

    {"dataset": "<org>/<name>", "expected_sha256": "<64 lowercase hex>", "file": "<catalogue path>",
     "format": "senbonzakura.set-mismatch", "got_sha256": "<64 lowercase hex>", "revision": "<commit>",
     "set": "<benchmark id>", "version": 1}

`dataset` and `revision` are the empty string when the catalogue entry does not name them. No token, no prompt
text and no file content is ever in the record. The version is 1; a reader must refuse any other version.

A golden line for the inputs `("gpqa-diamond", "org/set", "abc123", "benchmarks/gpqa-diamond/abc123/items.jsonl",
"a" * 64, "b" * 64)` is pinned by the engine's tests and by the app's tests, so both sides read one format.
"""
from __future__ import annotations

import json
import os

from ._lazyre import LazyPattern
from .crashsafe import atomic_write

FORMAT = "senbonzakura.set-mismatch"
VERSION = 1
#: The environment variable the app sets to the path the record is written to.
ENV = "SENBONZAKURA_MISMATCH_REPORT"
FIELDS = ("dataset", "expected_sha256", "file", "format", "got_sha256", "revision", "set", "version")
_SHA256 = LazyPattern(r"[0-9a-f]{64}")


class MismatchReportError(Exception):
    """The mismatch record could not be made or written. The message says why."""


def build(set_id, dataset, revision, file, expected, got):
    """The record for one mismatch. Every value must be text, and both digests lowercase sha256 hex."""
    fields = {"set": set_id, "dataset": dataset, "revision": revision, "file": file}
    for name, value in fields.items():
        if not isinstance(value, str):
            raise MismatchReportError(f"the mismatch record's {name} must be text, not {type(value).__name__}.")
    for name, value in (("expected_sha256", expected), ("got_sha256", got)):
        if not isinstance(value, str) or not _SHA256.fullmatch(value):
            raise MismatchReportError(f"the mismatch record's {name} must be 64 lowercase hex characters.")
    return {"format": FORMAT, "version": VERSION, "set": set_id, "dataset": dataset, "revision": revision,
            "file": file, "expected_sha256": expected, "got_sha256": got}


def encode(record):
    """The record as its one JSON line, with sorted keys and a trailing newline."""
    return json.dumps(record, sort_keys=True) + "\n"


def write(record, path):
    """Write the record to `path` atomically. A failure is raised with its reason and the path."""
    try:
        with atomic_write(path) as fh:
            fh.write(encode(record))
    except (OSError, RuntimeError) as e:
        raise MismatchReportError(f"could not write the mismatch record to {path}: {e}") from e
    return str(path)


def report(set_id, dataset, revision, file, expected, got, env=None):
    """Write the record for one mismatch if the app asked for one; returns the path, or None when it did not.

    An empty `ENV` is refused rather than ignored: the app set it to something, so a silent skip would hide that.
    """
    env = os.environ if env is None else env
    path = env.get(ENV)
    if path is None:
        return None
    if not path:
        raise MismatchReportError(f"{ENV} is set but empty, so the mismatch record has nowhere to go.")
    return write(build(set_id, dataset, revision, file, expected, got), path)
