# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The submodule-aware walk skips a declared submodule and still finds everything else."""
import os

import pytest

from tests import test_no_bare_command_in_user_text as pip_guard
from tests import test_published_k_sweep as sweep
from tests.submodule_walk import submodule_roots, walk_files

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
