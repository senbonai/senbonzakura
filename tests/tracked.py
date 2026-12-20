# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""One definition of "the files this repository holds", for tests that read the whole tree.

Three other trees can sit inside a working copy of the open engine, and none of them is the engine:
`private/`, the plans repository the First day steps clone beside the code (a separate repository,
untracked here); `proprietary/`, the closed repository, a git submodule checked out in the tree; and
any other repository somebody cloned into a subfolder. A test that walks the working tree with
`rglob` reads their files and reports them as engine defects, and the closed files must never be
judged by an open engine guard at all.

`tracked_files` answers "what does this repository hold". With git it asks `git ls-files` WITHOUT
`--recurse-submodules`, so a submodule's contents are never listed. Where git cannot answer (an
unpacked source distribution has no `.git`) it walks the tree and drops the same three kinds of
folder: `private/` by name, the paths `.gitmodules` declares, and any folder holding its own `.git`.
The walk does not follow links, which also keeps it out of a symlink pointing back up the tree.
The fallback is a stated approximation, and the only quiet path here: a git that is present but
fails is an error, never a silently empty list.

`walk_files` is the underlying walk, for a folder that is not the repository root (the companion
package scan names its roots and its skips explicitly).
"""
from __future__ import annotations

import configparser
import fnmatch
import os
import subprocess
from pathlib import Path

#: Folders that are never this repository's files, whatever their contents.
FOREIGN_DIRS = frozenset({"private"})


def submodule_roots(repo: Path) -> tuple[Path, ...]:
    """The absolute folders `repo/.gitmodules` declares, or an empty tuple when it has none.

    A `.gitmodules` that exists but cannot be read or parsed raises `ValueError` with the file and a
    plain reason. Guessing "no submodules" there would let the scan read a closed tree.
    """
    gitmodules = repo / ".gitmodules"
    if not gitmodules.is_file():
        return ()
    parser = configparser.RawConfigParser(strict=False)
    try:
        parser.read_string(gitmodules.read_text(encoding="utf-8"), source=str(gitmodules))
    except (OSError, UnicodeDecodeError, configparser.Error) as error:
        raise ValueError(
            f"{gitmodules} exists but could not be read as a .gitmodules file ({error}). "
            f"Fix or remove it, because the scan needs it to know which folders to leave out."
        ) from error
    roots = []
    for section in parser.sections():
        path = parser.get(section, "path", fallback="").strip()
        if not path:
            raise ValueError(
                f"{gitmodules} section [{section}] has no path, so the scan cannot tell which "
                f"folder it declares. Add its path line, or remove the section.")
        roots.append(repo / path)
    return tuple(roots)


def _is_foreign(folder: Path) -> bool:
    """Whether a folder belongs to another repository: `private/` by name, or one with its own `.git`."""
    return folder.name in FOREIGN_DIRS or (folder / ".git").exists()


def walk_files(top: Path, skip: tuple[Path, ...] = (), pattern: str = "*",
               skip_foreign: bool = False) -> list[Path]:
    """Sorted files under `top` whose name matches `pattern`, never entering a folder in `skip`.

    With `skip_foreign` it also leaves out `private/` and any folder that holds its own `.git`.
    Links are not followed, so a symlink back up the tree is not read twice.
    """
    skipped = {Path(os.path.abspath(p)) for p in skip}
    start = Path(os.path.abspath(top))
    if any(start == gone or gone in start.parents for gone in skipped):
        return []
    found = []
    for folder, dirs, files in os.walk(top, followlinks=False):
        dirs[:] = [d for d in dirs
                   if d != ".git"
                   and Path(os.path.abspath(Path(folder) / d)) not in skipped
                   and not (skip_foreign and _is_foreign(Path(folder) / d))]
        found.extend(Path(folder) / name for name in files if fnmatch.fnmatch(name, pattern))
    return sorted(found)


def _git_listing(root: Path):
    """The tracked paths under `root`, or None when `root` is not the top of a git checkout.

    No `--recurse-submodules`: a submodule shows as one entry (a folder, not a file), and nothing
    inside it is listed, which is the point.
    """
    try:
        probe = subprocess.run(["git", "-C", str(root), "rev-parse", "--show-toplevel"],
                               capture_output=True, text=True, timeout=60, check=False)
    except FileNotFoundError:
        return None
    if probe.returncode != 0 or Path(probe.stdout.strip()).resolve() != Path(root).resolve():
        return None
    listing = subprocess.run(["git", "-C", str(root), "ls-files", "-z"],
                             capture_output=True, text=True, timeout=120, check=False)
    if listing.returncode != 0:
        raise RuntimeError(
            f"`git ls-files` failed in {root} (exit {listing.returncode}): {listing.stderr.strip()}. "
            f"Run it by hand in that folder to see why.")
    return [name for name in listing.stdout.split("\0") if name]


def tracked_files(root: Path, pattern: str = "*") -> list[Path]:
    """The regular files this repository holds under `root`, sorted, as absolute paths.

    Never a submodule's contents, never `private/`, never another repository's folder, never a link.
    """
    root = Path(root)
    listed = _git_listing(root)
    if listed is not None:
        paths = [root / name for name in listed if fnmatch.fnmatch(Path(name).name, pattern)]
    else:
        paths = walk_files(root, submodule_roots(root), pattern, skip_foreign=True)
    return sorted(p for p in paths if p.is_file() and not p.is_symlink())
