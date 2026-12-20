# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The tracked-file lister reads this repository's files and never another repository's.

A test that walks the working tree must not read `private/`, the plans repository cloned beside the
engine by the First day steps. These tests build small trees to prove the lister's two paths.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from tests import tracked


def _git(root, *args):
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, timeout=60)


def _repo(tmp_path):
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "src" / "a.py").write_text("x\n")
    (root / "README.md").write_text("x\n")
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    return root


def test_git_lists_only_tracked_files_and_not_a_nested_repository(tmp_path):
    root = _repo(tmp_path)
    private = root / "private"
    private.mkdir()
    (private / "plan.md").write_text("pip install nothing\n")
    _git(private, "init", "-q")
    (root / "scratch.txt").write_text("untracked\n")
    names = [p.relative_to(root).as_posix() for p in tracked.tracked_files(root)]
    assert names == ["README.md", "src/a.py"]


def test_a_folder_with_no_git_is_walked_without_private_or_nested_repositories(tmp_path):
    root = tmp_path / "sdist"
    (root / "src").mkdir(parents=True)
    (root / "src" / "a.py").write_text("x\n")
    (root / "private").mkdir()
    (root / "private" / "plan.md").write_text("x\n")
    (root / "other" / ".git").mkdir(parents=True)
    (root / "other" / "b.py").write_text("x\n")
    (root / "link.py").symlink_to(root / "src" / "a.py")
    names = [p.relative_to(root).as_posix() for p in tracked.tracked_files(root)]
    assert names == ["src/a.py"]


def test_a_subfolder_of_a_checkout_is_not_mistaken_for_the_checkout(tmp_path):
    root = _repo(tmp_path)
    assert [p.name for p in tracked.tracked_files(root / "src")] == ["a.py"]


def test_a_missing_git_binary_falls_back_to_the_walk(tmp_path, monkeypatch):
    root = tmp_path / "tree"
    root.mkdir()
    (root / "a.py").write_text("x\n")

    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")
    monkeypatch.setattr(tracked.subprocess, "run", no_git)
    assert [p.name for p in tracked.tracked_files(root)] == ["a.py"]


def test_a_failing_listing_is_an_error_not_an_empty_list(tmp_path, monkeypatch):
    root = _repo(tmp_path)
    real = subprocess.run

    def failing(cmd, *args, **kwargs):
        if "ls-files" in cmd:
            return subprocess.CompletedProcess(cmd, 128, "", "fatal: broken index")
        return real(cmd, *args, **kwargs)
    monkeypatch.setattr(tracked.subprocess, "run", failing)
    with pytest.raises(RuntimeError, match="git ls-files. failed"):
        tracked.tracked_files(root)
