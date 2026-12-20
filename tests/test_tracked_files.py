# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The shared file lister reads this repository's files and never another repository's.

A test that walks the working tree must not read `private/` (the plans repository cloned beside the
engine), a submodule's contents (the closed repository), or a nested repository. These tests build
small trees to prove both of the lister's paths: git's answer, and the walk used where there is no git.
"""
from __future__ import annotations

import os
import subprocess

import pytest

from tests import test_no_bare_command_in_user_text as pip_guard
from tests import test_published_k_sweep as sweep
from tests import tracked
from tests.tracked import submodule_roots, tracked_files, walk_files

#: Split so this file itself is not counted by the pip guard it exercises.
PIP_LINE = "p" + "ip install requests\n"
GITMODULES = '[submodule "proprietary"]\n\tpath = proprietary\n\turl = https://example.invalid/x.git\n'


def _tree(tmp_path, gitmodules=GITMODULES):
    (tmp_path / ".gitmodules").write_text(gitmodules, encoding="utf-8")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "open.md").write_text("open page\n", encoding="utf-8")
    (tmp_path / "proprietary" / "design").mkdir(parents=True)
    (tmp_path / "proprietary" / "design" / "closed.md").write_text("closed\n", encoding="utf-8")
    return tmp_path


def test_a_checkout_without_gitmodules_declares_no_submodule(tmp_path):
    assert submodule_roots(tmp_path) == ()


def test_the_declared_path_is_read_from_gitmodules(tmp_path):
    assert submodule_roots(_tree(tmp_path)) == (tmp_path / "proprietary",)


def test_a_gitmodules_that_cannot_be_parsed_fails_loud(tmp_path):
    _tree(tmp_path, "this is not a gitmodules file\n")
    with pytest.raises(ValueError, match=r"could not be read as a \.gitmodules file"):
        submodule_roots(tmp_path)


def test_a_gitmodules_that_is_not_text_fails_loud(tmp_path):
    (tmp_path / ".gitmodules").write_bytes(b"\xff\xfe\x00bad")
    with pytest.raises(ValueError, match=r"could not be read as a \.gitmodules file"):
        submodule_roots(tmp_path)


def test_a_section_without_a_path_fails_loud(tmp_path):
    _tree(tmp_path, '[submodule "x"]\n\turl = https://example.invalid/x.git\n')
    with pytest.raises(ValueError, match=r"has no path"):
        submodule_roots(tmp_path)


def test_the_walk_skips_a_declared_submodule_and_keeps_the_rest(tmp_path):
    root = _tree(tmp_path)
    found = walk_files(root, submodule_roots(root), "*.md")
    assert found == [root / "docs" / "open.md"]


def test_a_walk_that_starts_inside_a_submodule_finds_nothing(tmp_path):
    root = _tree(tmp_path)
    assert walk_files(root / "proprietary", submodule_roots(root)) == []


def test_the_walk_reads_a_folder_nobody_declared(tmp_path):
    root = _tree(tmp_path)
    assert {p.name for p in walk_files(root, (), "*.md")} == {"open.md", "closed.md"}


def test_the_walk_matches_on_the_pattern(tmp_path):
    root = _tree(tmp_path)
    (root / "docs" / "code.py").write_text("x = 1\n", encoding="utf-8")
    assert [p.name for p in walk_files(root, (), "*.py")] == ["code.py"]


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="no symlinks here")
def test_the_walk_does_not_follow_a_link_back_up_the_tree(tmp_path):
    root = _tree(tmp_path)
    try:
        (root / "docs" / "again").symlink_to(root, target_is_directory=True)
    except OSError:
        pytest.skip("this machine will not make a symlink")
    assert walk_files(root, (), "*.md").count(root / "docs" / "open.md") == 1
    assert [p for p in walk_files(root, (), "*.md") if "again" in p.parts] == []


def test_the_pip_guard_walks_leave_out_a_declared_submodule(tmp_path, monkeypatch):
    root = _tree(tmp_path)
    (root / "proprietary" / "run.sh").write_text(PIP_LINE, encoding="utf-8")
    (root / "ci.sh").write_text(PIP_LINE, encoding="utf-8")
    (root / "proprietary" / "src" / "senbonzakura").mkdir(parents=True)
    (root / "proprietary" / "src" / "senbonzakura" / "inner.py").write_text("x = 1\n", encoding="utf-8")
    (root / "src" / "senbonzakura").mkdir(parents=True)
    (root / "src" / "senbonzakura" / "outer.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(pip_guard, "REPO", root)
    monkeypatch.setattr(pip_guard, "SUBMODULES", submodule_roots(root))
    monkeypatch.setattr(pip_guard, "SCAN_ROOTS", (root / "src" / "senbonzakura",
                                                   root / "proprietary" / "src" / "senbonzakura"))
    assert set(pip_guard._pip_run_counts()) == {"ci.sh"}
    assert {str(p) for p in pip_guard._doc_files()} == {"docs/open.md"}
    assert [p.name for p in pip_guard._scanned_files()] == ["outer.py"]


def test_the_k_sweep_doc_walk_leaves_out_a_declared_submodule(tmp_path, monkeypatch):
    root = _tree(tmp_path)
    monkeypatch.setattr(sweep, "ROOT_MD", root)
    monkeypatch.setattr(sweep, "_git_ignored", lambda: set())
    assert [rel for rel, _ in sweep._public_docs()] == ["docs/open.md"]


def test_the_walk_with_skip_foreign_leaves_out_private_and_nested_repositories(tmp_path):
    (tmp_path / "private").mkdir()
    (tmp_path / "private" / "plan.md").write_text("x\n", encoding="utf-8")
    (tmp_path / "other" / ".git").mkdir(parents=True)
    (tmp_path / "other" / "b.md").write_text("x\n", encoding="utf-8")
    (tmp_path / "a.md").write_text("x\n", encoding="utf-8")
    assert [p.name for p in walk_files(tmp_path, (), "*.md", skip_foreign=True)] == ["a.md"]
    assert {p.name for p in walk_files(tmp_path, (), "*.md")} == {"a.md", "b.md", "plan.md"}


def test_the_walk_never_reads_inside_a_git_folder(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("x\n", encoding="utf-8")
    (tmp_path / "a.md").write_text("x\n", encoding="utf-8")
    assert [p.name for p in walk_files(tmp_path)] == ["a.md"]


# ---- the lister: git's answer ----

def _git(root, *args):
    subprocess.run(["git", "-C", str(root), "-c", "protocol.file.allow=always", *args],
                   check=True, capture_output=True, timeout=60)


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
    names = [p.relative_to(root).as_posix() for p in tracked_files(root)]
    assert names == ["README.md", "src/a.py"]


def test_git_lists_nothing_from_inside_a_checked_out_submodule(tmp_path):
    inner = tmp_path / "inner"
    inner.mkdir()
    (inner / "closed.md").write_text("closed\n")
    _git(inner, "init", "-q")
    _git(inner, "add", "-A")
    _git(inner, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "-m", "x")
    root = _repo(tmp_path)
    _git(root, "submodule", "add", "-q", str(inner), "proprietary")
    assert (root / "proprietary" / "closed.md").is_file()
    names = [p.relative_to(root).as_posix() for p in tracked_files(root)]
    assert names == [".gitmodules", "README.md", "src/a.py"]


def test_the_pattern_applies_to_the_git_listing_too(tmp_path):
    root = _repo(tmp_path)
    assert [p.name for p in tracked_files(root, "*.md")] == ["README.md"]


def test_a_subfolder_of_a_checkout_is_not_mistaken_for_the_checkout(tmp_path):
    root = _repo(tmp_path)
    assert [p.name for p in tracked_files(root / "src")] == ["a.py"]


def test_a_tracked_symlink_is_not_listed(tmp_path):
    root = _repo(tmp_path)
    (root / "link.py").symlink_to(root / "src" / "a.py")
    _git(root, "add", "-A")
    assert [p.name for p in tracked_files(root)] == ["README.md", "a.py"]


def test_a_failing_listing_is_an_error_not_an_empty_list(tmp_path, monkeypatch):
    root = _repo(tmp_path)
    real = subprocess.run

    def failing(cmd, *args, **kwargs):
        if "ls-files" in cmd:
            return subprocess.CompletedProcess(cmd, 128, "", "fatal: broken index")
        return real(cmd, *args, **kwargs)
    monkeypatch.setattr(tracked.subprocess, "run", failing)
    with pytest.raises(RuntimeError, match="git ls-files. failed"):
        tracked_files(root)


# ---- the lister: no git ----

def test_a_folder_with_no_git_is_walked_without_private_submodules_or_nested_repositories(tmp_path):
    (tmp_path / "sdist").mkdir()
    root = _tree(tmp_path / "sdist")
    (root / "src").mkdir()
    (root / "src" / "a.py").write_text("x\n")
    (root / "private").mkdir()
    (root / "private" / "plan.md").write_text("x\n")
    (root / "other" / ".git").mkdir(parents=True)
    (root / "other" / "b.py").write_text("x\n")
    (root / "link.py").symlink_to(root / "src" / "a.py")
    names = [p.relative_to(root).as_posix() for p in tracked_files(root)]
    assert names == [".gitmodules", "docs/open.md", "src/a.py"]


def test_a_missing_git_binary_falls_back_to_the_walk(tmp_path, monkeypatch):
    root = tmp_path / "tree"
    root.mkdir()
    (root / "a.py").write_text("x\n")

    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")
    monkeypatch.setattr(tracked.subprocess, "run", no_git)
    assert [p.name for p in tracked_files(root)] == ["a.py"]


def test_the_fallback_walk_fails_loud_on_an_unparsable_gitmodules(tmp_path):
    _tree(tmp_path, "this is not a gitmodules file\n")
    with pytest.raises(ValueError, match=r"could not be read as a \.gitmodules file"):
        tracked_files(tmp_path)


def test_the_fallback_walk_does_not_follow_a_link_back_up_the_tree(tmp_path):
    root = _tree(tmp_path)
    try:
        (root / "docs" / "again").symlink_to(root, target_is_directory=True)
    except OSError:
        pytest.skip("this machine will not make a symlink")
    assert [p.name for p in tracked_files(root, "*.md")] == ["open.md"]
