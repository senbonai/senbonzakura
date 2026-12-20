# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Walk this repository's files without descending into a git submodule checked out inside it.

In the super repository the open engine is at the root and the closed repository is a submodule
(`proprietary/`). On a machine where it is checked out, a plain `Path.rglob` from the root reads the
closed repository's files as if they were the engine's, and a guard written for the engine fails on
text it was never meant to judge. The submodule paths come from `.gitmodules`, so no folder name is
written down here.

The walk uses `os.walk` without following links. That also keeps it out of a symlink that points
back up the tree (an `open -> ..` style loop), which would otherwise be read twice.
"""
from __future__ import annotations

import configparser
import fnmatch
import os
from collections.abc import Iterator
from pathlib import Path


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


def walk_files(top: Path, skip: tuple[Path, ...] = (), pattern: str = "*") -> list[Path]:
    """Sorted files under `top` whose name matches `pattern`, never entering a folder in `skip`."""
    skipped = {Path(os.path.abspath(p)) for p in skip}
    start = Path(os.path.abspath(top))
    if any(start == gone or gone in start.parents for gone in skipped):
        return []
    found = []
    for folder, dirs, files in os.walk(top, followlinks=False):
        dirs[:] = [d for d in dirs if Path(os.path.abspath(Path(folder) / d)) not in skipped]
        found.extend(Path(folder) / name for name in files if fnmatch.fnmatch(name, pattern))
    return sorted(found)
