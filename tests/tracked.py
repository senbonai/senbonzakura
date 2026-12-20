# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""One definition of "the files this repository tracks", for tests that read the whole tree.

The First day steps clone the private plans repository into `private/` of the working folder. It is
a separate repository, git-excluded here, and not part of the open engine, so a test that walks the
working tree with `rglob` reads thousands of plan files and reports them as engine defects. Asking
git for the tracked files answers the question those tests mean: what does this repository hold.
The closed part is a submodule of this repository, so it is included when it is checked out.

Where git cannot answer (an unpacked source distribution has no `.git`), the fallback walks the
tree and drops the folders that are another repository's: `private/` by name, and any folder
holding its own `.git`. The fallback is a stated approximation, and it is the only silent path here:
a git that is present but fails is an error, never a quiet empty list.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

#: Folders that are never this repository's files, whatever their contents.
FOREIGN_DIRS = frozenset({"private"})


def _git_listing(root):
    """The tracked paths under `root`, or None when `root` is not inside a git checkout."""
    try:
        probe = subprocess.run(["git", "-C", str(root), "rev-parse", "--show-toplevel"],
                               capture_output=True, text=True, timeout=60)
    except FileNotFoundError:
        return None
    if probe.returncode != 0 or Path(probe.stdout.strip()).resolve() != Path(root).resolve():
        return None
    listing = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "--recurse-submodules"],
                             capture_output=True, text=True, timeout=120)
    if listing.returncode != 0:
        raise RuntimeError(
            f"`git ls-files` failed in {root} (exit {listing.returncode}): {listing.stderr.strip()}. "
            f"Run it by hand in that folder to see why.")
    return [name for name in listing.stdout.split("\0") if name]


def _walked(root):
    """Every file under `root`, skipping another repository's folders (the fallback without git)."""
    stack = [Path(root)]
    while stack:
        folder = stack.pop()
        for entry in sorted(folder.iterdir()):
            if entry.is_dir() and not entry.is_symlink():
                foreign = entry.name in FOREIGN_DIRS or (entry / ".git").exists()
                if not foreign and entry.name != ".git":
                    stack.append(entry)
            else:
                yield entry


def tracked_files(root):
    """The regular files this repository tracks under `root`, sorted, as absolute paths."""
    root = Path(root)
    listed = _git_listing(root)
    paths = [root / name for name in listed] if listed is not None else list(_walked(root))
    return sorted(p for p in paths if p.is_file() and not p.is_symlink())
