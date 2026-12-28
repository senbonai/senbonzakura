# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The shape every benchmark set spec in batches B6 and B8 takes, and the checks that keep it honest.

A spec names where a set comes from and pins it: the host repository, the revision (a full commit id, so the set can
never move under a run), and each file's sha256 and byte count. Its row adapter turns one source row into the
catalogue's item (`prompt`, `answer`, `meta`). A spec that cannot be run yet says why, in `reason`, and has no
files pinned for it to fetch: a set is runnable only when its scorer exists and its adapter is written.

Licence: every set here is recorded as `LICENCE`, the standing ruling. The licence is not checked per set.

Downloads are never made here. The pins were read from the hosts' public metadata and public file bytes, and the
files are fetched by the catalogue builder, one revision at a time.
"""
from __future__ import annotations

import re

from .benchmarks import BenchmarkError

LICENCE = "accepted (standing ruling)"
HF = "hf"
GITHUB = "github"
MAIN = "main"
CONVERT = "refs/convert/parquet"
REVISION = re.compile(r"^[0-9a-f]{40}$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")
HOSTS = (HF, GITHUB)
BATCHES = ("B6", "B8")


class SetSpecError(BenchmarkError):
    """A set spec breaks the shape. The message names the set and the field, so the fix is one edit."""


class SetLayoutError(BenchmarkError):
    """A source row lacks a column the adapter reads.

    The upstream layout changed, or the spec points at the wrong file.
    """


def need(row, names, set_id):
    """Raise SetLayoutError when a row lacks one of the columns the adapter reads."""
    missing = [n for n in names if n not in row]
    if missing:
        raise SetLayoutError(f"{set_id}: a row lacks the column(s) {missing}; the upstream layout changed, so this set "
                             f"can't be built from it. Check the pinned revision, and report it if it persists.")


def item(prompt, answer, ident, choices=None, **meta):
    """One catalogue item. `meta` carries what the scorer reads (`aliases`, `answers`, `unanswerable`, ...)."""
    return {"id": ident, "prompt": prompt, "choices": choices, "answer": answer, "meta": meta}


def pin(host, repo, branch, revision, files):
    """A source pin: where the set lives, at which commit, and each file's hash. `files` is a tuple of
    (path, sha256, bytes).
    """
    return {"host": host, "repo": repo, "branch": branch, "revision": revision,
            "files": tuple((p, h, n) for p, h, n in files)}


# The spec key is `id` in every catalogue record, so the keyword keeps that name.
def build_spec(*, id, name, batch, scorer, kind, tells, pinned, runnable, note="", adapter=None, reason=None):  # noqa: A002
    """Assemble one spec and check it at once, so a bad pin fails when the module loads.

    `runnable` is True only when the set's scorer exists today and its adapter is written. A set whose adapter is
    written but whose scorer is still being wired carries `runnable=False` and a `reason` naming the scorer.
    """
    spec = {"id": id, "name": name, "batch": batch, "scorer": scorer, "kind": kind, "tells_you": tells, "note": note,
            "licence": LICENCE, "host": pinned["host"], "repo": pinned["repo"], "branch": pinned["branch"],
            "revision": pinned["revision"], "files": pinned["files"], "adapter": adapter,
            "runnable": runnable, "reason": reason}
    validate(spec)
    return spec


def validate(spec):
    """Raise SetSpecError when a spec is not in the shape the catalogue needs. Used at import and by the tests."""
    sid = spec.get("id", "?")

    def bad(what):
        raise SetSpecError(f"set {sid}: {what}")

    if spec["batch"] not in BATCHES:
        bad(f"batch {spec['batch']!r} is not one of {BATCHES}")
    if spec["host"] not in HOSTS:
        bad(f"host {spec['host']!r} is not one of {HOSTS}")
    if spec["licence"] != LICENCE:
        bad("licence must be the standing ruling wording, recorded without a check")
    if not REVISION.match(spec["revision"] or ""):
        bad("the revision must be a full 40 character commit id")
    if not spec["repo"] or "/" not in spec["repo"]:
        bad("the repo must be owner/name")
    for path, digest, size in spec["files"]:
        if not path or path.startswith("/") or ".." in path.split("/"):
            bad(f"file path {path!r} must be relative and stay inside the set")
        if not SHA256.match(digest or ""):
            bad(f"file {path!r} needs a 64 character sha256")
        if not isinstance(size, int) or size <= 0:
            bad(f"file {path!r} needs a positive byte count")
    if spec["runnable"]:
        if spec["adapter"] is None or not callable(spec["adapter"]):
            bad("a runnable set needs a row adapter")
        if spec["reason"] is not None:
            bad("a runnable set must not carry a reason it cannot run")
        if not spec["files"]:
            bad("a runnable set needs at least one pinned file")
    elif not (spec["reason"] or "").strip():
        bad("a set that cannot run yet must say why in `reason`")


def source_url(spec, path):
    """The public URL a file is fetched from, at the pinned revision. Anonymous reads only."""
    if spec["host"] == GITHUB:
        return f"https://github.com/{spec['repo']}/blob/{spec['revision']}/{path}"
    return f"https://huggingface.co/datasets/{spec['repo']}/resolve/{spec['revision']}/{path}"


def from_pins(pins, key):
    """The pin for one set from its entry in a batch's PINS table. A table entry's `ref` is the branch it was read
    from; a GitHub source is recorded with `ref` set to "github" and its default branch.
    """
    entry = pins[key]
    if entry["ref"] == GITHUB:
        return pin(GITHUB, entry["repo"], "default", entry["revision"], entry["files"])
    return pin(HF, entry["repo"], entry["ref"], entry["revision"], entry["files"])


def build_from_pins(pins, batch, key, **fields):
    """A spec whose source comes from its batch's PINS table, built and checked."""
    return build_spec(batch=batch, pinned=from_pins(pins, key), **fields)
