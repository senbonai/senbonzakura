#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Does the committed tree have the shape the public repository promises?

WHY IT EXISTS

The public repository carries one submodule pointer, `proprietary`, which names the private side
of the project without holding any of its code. Nothing else stops a commit from adding a folder
beneath that path, moving the pointer to a commit nobody reviewed, or pointing the declaration at
another host. Each of those would reach every visitor and every fork, so this check runs on every
push and pull request and refuses all of them.

WHAT IT CHECKS, IN THE COMMITTED TREE (HEAD), NOT IN THE WORKING COPY

  1. `proprietary` is one submodule pointer (mode 160000, kind commit). A missing pointer, and an
     ordinary file or folder at that path, both fail.
  2. Nothing is committed beneath `proprietary/`.
  3. `.gitmodules` is a plain file whose bytes equal the pinned declaration in this module.
  4. No `open` entry sits inside the engine root. After the layout move the engine is the root.
  5. Every symlink points inside the tree: not at an absolute path, not outside the tree, and not
     into `proprietary`.
  6. Every workflow leaves `submodules` out or writes `submodules: false`, so checkouts never
     fetch the private side.
  7. With `--pr-base`, neither `.gitmodules` nor `proprietary` changes between the base commit and
     HEAD. A pull request cannot move the pointer, whoever opened it.

An unpopulated submodule passes. A clone of the public repository has an empty `proprietary/`
folder, and that is the expected state.

With `--artefact`, the check reads a built source distribution (`.tar.gz`) or wheel (`.whl`) and
refuses any member with a `proprietary` folder in its path.

Exit codes: 0 when every rule holds, 1 with one plain line per problem when the tree is wrong, and
2 when the check could not run (not a repository, git missing or hung, an unreadable artefact). A
check that could not run never passes.

    python tools/ci/check_tree_shape.py
    python tools/ci/check_tree_shape.py --pr-base <commit sha>
    python tools/ci/check_tree_shape.py --artefact dist-ci/*.tar.gz dist-ci/*.whl
"""

from __future__ import annotations

import argparse
import posixpath
import re
import subprocess
import sys
import tarfile
import zipfile
import zlib
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

GIT_TIMEOUT_SECONDS = 60
MAX_TREE_ENTRIES = 500_000
MAX_ARTEFACT_MEMBERS = 500_000
MAX_WORKFLOW_BYTES = 1_048_576
SUBMODULE = "proprietary"
SUBMODULE_MODE = "160000"
SYMLINK_MODE = "120000"
DEFAULT_ROOT = Path(__file__).resolve().parents[2]
GITMODULES_PINNED = (
    b'[submodule "proprietary"]\n'
    b"\tpath = proprietary\n"
    b"\turl = https://github.com/elementmerc/senbonzakura-proprietary.git\n"
    b"\tupdate = none\n"
)

_SHA_RE = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
_MODE_RE = re.compile(r"[0-7]{6}")
_KINDS = frozenset({"blob", "tree", "commit"})
_WORKFLOW_RE = re.compile(r"\.github/workflows/[^/]+\.ya?ml")
_SUBMODULES_KEY_RE = re.compile(r"^[ \t]*(?:-[ \t]+)?submodules[ \t]*:[ \t]*([^#\n]*)", re.MULTILINE)


class CheckError(Exception):
    """The check could not finish, so it cannot say whether the tree is right."""


@dataclass(frozen=True)
class TreeEntry:
    mode: str
    kind: str
    sha: str
    path: str


def parse_ls_tree(raw: bytes) -> list[TreeEntry]:
    """Read `git ls-tree -r -z` output. NUL separators keep odd file names from breaking the parse."""
    entries: list[TreeEntry] = []
    for record in raw.split(b"\0"):
        if not record:
            continue
        if len(entries) >= MAX_TREE_ENTRIES:
            raise CheckError(f"the tree holds more than {MAX_TREE_ENTRIES} entries, more than this check reads")
        head, sep, raw_path = record.partition(b"\t")
        fields = head.split(b" ")
        if not sep or len(fields) != 3:
            raise CheckError(f"git ls-tree printed a line this check cannot read: {record[:120]!r}")
        mode, kind, sha = (field.decode("ascii", "replace") for field in fields)
        if not _MODE_RE.fullmatch(mode) or kind not in _KINDS:
            raise CheckError(f"git ls-tree printed a mode or kind this check cannot read: {mode} {kind}")
        if not _SHA_RE.fullmatch(sha):
            raise CheckError(f"git ls-tree printed an object id this check cannot read: {sha!r}")
        try:
            path = raw_path.decode("utf-8")
        except UnicodeDecodeError as e:
            raise CheckError(f"git ls-tree printed a path that is not UTF-8: {raw_path[:120]!r}") from e
        entries.append(TreeEntry(mode, kind, sha, path))
    return entries


def validated_prefix(text: str) -> str:
    """The engine folder's place in the repository, as `git rev-parse --show-prefix` reports it."""
    if text == "":
        return ""
    parts = text.split("/")
    if not text.endswith("/") or text.startswith("/") or ".." in parts or "" in parts[:-1]:
        raise CheckError(f"git reported a folder prefix this check cannot use: {text!r}")
    return text


def scope_entries(entries: Sequence[TreeEntry], prefix: str) -> list[TreeEntry]:
    """Keep the entries under the engine folder, with their paths made relative to it."""
    if not prefix:
        return list(entries)
    return [replace(entry, path=entry.path[len(prefix) :]) for entry in entries if entry.path.startswith(prefix)]


def symlink_problem(path: str, raw_target: bytes) -> str | None:
    """Why a symlink at `path` escapes the tree, or None when it stays inside."""
    try:
        target = raw_target.decode("utf-8")
    except UnicodeDecodeError:
        return "does not hold a UTF-8 target"
    if not target:
        return "has an empty target"
    if target.startswith("/"):
        return f"points at the absolute path {target!r}"
    resolved = posixpath.normpath(posixpath.join(posixpath.dirname(path), target))
    if resolved == ".." or resolved.startswith("../"):
        return f"points outside the tree at {target!r}"
    if resolved == SUBMODULE or resolved.startswith(SUBMODULE + "/"):
        return f"points into the private submodule at {target!r}"
    return None


def workflow_problems(path: str, raw: bytes) -> list[str]:
    """Every `submodules` key in a workflow that would fetch the private side. Empty when none does."""
    if len(raw) > MAX_WORKFLOW_BYTES:
        return [f"{path} is over {MAX_WORKFLOW_BYTES} bytes, too large for this check to read"]
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return [f"{path} is not UTF-8, so this check cannot read its submodule setting"]
    problems = []
    for match in _SUBMODULES_KEY_RE.finditer(text):
        value = match.group(1).strip().strip("'\"")
        if value != "false":
            shown = value or "(empty)"
            problems.append(
                f"{path} sets `submodules: {shown}`; a workflow may only write `submodules: false`, "
                "because public CI must never fetch the private side"
            )
    return problems


def _gitmodules_problems(by_path: dict[str, TreeEntry], read_blob: Callable[[str], bytes]) -> list[str]:
    entry = by_path.get(".gitmodules")
    if entry is None:
        return ["the committed tree has no .gitmodules, so the declaration of the private submodule is missing"]
    if entry.kind != "blob" or entry.mode == SYMLINK_MODE:
        return ["`.gitmodules` must be a plain file, not a folder or a symlink"]
    if read_blob(entry.sha) != GITMODULES_PINNED:
        return [
            (
                "`.gitmodules` differs from the pinned declaration in tools/ci/check_tree_shape.py; "
                "a change to it needs the operator's review"
            )
        ]
    return []


def tree_problems(entries: Sequence[TreeEntry], read_blob: Callable[[str], bytes]) -> list[str]:
    """Every rule the committed tree breaks, as plain sentences. An empty list means it passes."""
    problems: list[str] = []
    by_path = {entry.path: entry for entry in entries}

    pointer = by_path.get(SUBMODULE)
    if pointer is None:
        problems.append(
            "the committed tree has no `proprietary` entry, so the pointer to the private repository is missing"
        )
    elif pointer.mode != SUBMODULE_MODE or pointer.kind != "commit":
        problems.append(
            f"`proprietary` must be a single submodule pointer (mode {SUBMODULE_MODE}, kind commit), "
            f"but the tree holds mode {pointer.mode}, kind {pointer.kind}"
        )

    beneath = sorted(entry.path for entry in entries if entry.path.startswith(SUBMODULE + "/"))
    if beneath:
        problems.append(
            f"{len(beneath)} committed path(s) sit beneath `proprietary/`, first: {beneath[0]}. "
            "Closed code must never be committed to this repository"
        )

    stray = sorted(entry.path for entry in entries if entry.path == "open" or entry.path.startswith("open/"))
    if stray:
        problems.append(
            f"an `open` entry sits inside the engine root, first: {stray[0]}. "
            "After the layout move the engine is the root, not a folder under open/"
        )

    problems.extend(_gitmodules_problems(by_path, read_blob))

    for entry in sorted(entries, key=lambda item: item.path):
        if entry.mode == SYMLINK_MODE:
            reason = symlink_problem(entry.path, read_blob(entry.sha))
            if reason is not None:
                problems.append(f"the symlink {entry.path} {reason}")
        elif entry.kind == "blob" and _WORKFLOW_RE.fullmatch(entry.path):
            problems.extend(workflow_problems(entry.path, read_blob(entry.sha)))
    return problems


def changed_pointer_problems(changed: Sequence[str]) -> list[str]:
    """Problems for a pull request that changes the pointer or its declaration. `changed` is engine-relative."""
    hits = sorted(name for name in changed if name in (".gitmodules", SUBMODULE) or name.startswith(SUBMODULE + "/"))
    if not hits:
        return []
    return [
        (
            f"this pull request changes {hits[0]}. Only the operator changes the private submodule pointer "
            "or its declaration, so the pull request must not touch them"
        )
    ]


def artefact_problems(path: Path) -> list[str]:
    """Problems for a built archive that carries any member under a `proprietary` folder."""
    names = _member_names(path)
    hits = sorted(name for name in names if SUBMODULE in name.split("/"))
    if not hits:
        return []
    return [
        (
            f"{path.name} carries {len(hits)} member(s) beneath a `proprietary` folder, first: {hits[0]}. "
            "The published engine must not contain the private side"
        )
    ]


def _capped(names: list[str], path: Path) -> list[str]:
    if len(names) > MAX_ARTEFACT_MEMBERS:
        raise CheckError(f"{path} holds more than {MAX_ARTEFACT_MEMBERS} members, more than this check reads")
    return names


def _member_names(path: Path) -> list[str]:
    try:
        if path.name.endswith(".whl"):
            with zipfile.ZipFile(path) as archive:
                return _capped(archive.namelist(), path)
        if path.name.endswith(".tar.gz"):
            names: list[str] = []
            with tarfile.open(path, "r:gz") as archive:
                for member in archive:
                    names.append(member.name)
                    _capped(names, path)
            return names
    except (OSError, EOFError, tarfile.TarError, zipfile.BadZipFile, zlib.error) as e:
        raise CheckError(f"{path} could not be read as an archive: {e}") from e
    raise CheckError(f"{path} is not a .whl or .tar.gz file, so this check cannot read it")


def _git(root: Path, *args: str, stdin: bytes | None = None) -> bytes:
    try:
        done = subprocess.run(
            ["git", *args],
            cwd=root,
            input=stdin,
            capture_output=True,
            check=False,
            timeout=GIT_TIMEOUT_SECONDS,
        )
    except FileNotFoundError as e:
        raise CheckError(f"git is not installed, or the folder {root} does not exist") from e
    except subprocess.TimeoutExpired as e:
        raise CheckError(f"git {args[0]} did not finish within {GIT_TIMEOUT_SECONDS} seconds in {root}") from e
    except OSError as e:
        raise CheckError(f"git could not run in {root}: {e}") from e
    if done.returncode != 0:
        detail = done.stderr.decode("utf-8", "replace").strip()
        raise CheckError(f"git {' '.join(args)} failed in {root} with exit code {done.returncode}: {detail}")
    return done.stdout


def _git_blob(root: Path, sha: str) -> bytes:
    return _git(root, "cat-file", "blob", sha)


def load_tree(root: Path) -> tuple[str, list[TreeEntry]]:
    """The engine's prefix in the repository, and the committed entries beneath it."""
    prefix = validated_prefix(_git(root, "rev-parse", "--show-prefix").decode("utf-8", "replace").strip("\n"))
    entries = parse_ls_tree(_git(root, "ls-tree", "-r", "-z", "--full-tree", "HEAD"))
    return prefix, scope_entries(entries, prefix)


def pr_changed_names(root: Path, prefix: str, base_sha: str) -> list[str]:
    """Engine-relative paths changed between `base_sha` and HEAD, limited to the pointer and its declaration."""
    if not _SHA_RE.fullmatch(base_sha):
        raise CheckError(f"--pr-base must be a full commit id, got {base_sha!r}")
    raw = _git(root, "diff", "--name-only", "-z", base_sha, "HEAD", "--", ".gitmodules", SUBMODULE)
    names = []
    for record in raw.split(b"\0"):
        if not record:
            continue
        try:
            name = record.decode("utf-8")
        except UnicodeDecodeError as e:
            raise CheckError(f"git diff printed a path that is not UTF-8: {record[:120]!r}") from e
        if name.startswith(prefix):
            names.append(name[len(prefix) :])
    return names


def run_tree(root: Path, pr_base: str | None) -> list[str]:
    if not root.is_dir():
        raise CheckError(f"{root} is not a folder")
    prefix, entries = load_tree(root)
    problems = tree_problems(entries, partial(_git_blob, root))
    if pr_base is not None:
        problems.extend(changed_pointer_problems(pr_changed_names(root, prefix, pr_base)))
    return problems


def run_artefacts(paths: Sequence[Path]) -> list[str]:
    problems: list[str] = []
    for path in paths:
        problems.extend(artefact_problems(path))
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="check_tree_shape",
        description="Refuse a committed tree, or a built archive, that would publish the private side.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT,
        help="the engine folder to check (default: this checkout's engine root)",
    )
    parser.add_argument(
        "--pr-base",
        default=None,
        metavar="SHA",
        help="the pull request's base commit; also refuse changes to the pointer",
    )
    parser.add_argument(
        "--artefact",
        nargs="+",
        type=Path,
        default=None,
        metavar="PATH",
        help="check built archives (.tar.gz or .whl) instead of the tree",
    )
    args = parser.parse_args(argv)
    if args.artefact is not None and args.pr_base is not None:
        parser.error("--artefact and --pr-base cannot be used together")

    try:
        problems = run_artefacts(args.artefact) if args.artefact is not None else run_tree(args.root, args.pr_base)
    except CheckError as e:
        print(f"check_tree_shape: the check could not run: {e}", file=sys.stderr)
        print(f"check_tree_shape: diagnostic: the engine root was {args.root}", file=sys.stderr)
        return 2

    if problems:
        for problem in problems:
            print(f"check_tree_shape: {problem}", file=sys.stderr)
        print(f"check_tree_shape: {len(problems)} problem(s) found in {args.root}", file=sys.stderr)
        return 1
    print("check_tree_shape: every rule holds")
    return 0


if __name__ == "__main__":
    sys.exit(main())
