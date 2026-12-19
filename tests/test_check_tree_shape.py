# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Tests for tools/ci/check_tree_shape.py, which refuses a tree that would publish the private side.

Each git test builds a real repository from index entries (a blob for a file, a raw object id for
the submodule pointer), so no submodule is ever cloned and the tests run the same on Linux, macOS
and Windows. The pure rules are tested on hand-made entries, so every branch is reached without
git. The git layer is tested with real repositories and with failing subprocess calls.
"""

import importlib.util
import io
import os
import runpy
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

_CHECK = Path(__file__).resolve().parents[1] / "tools" / "ci" / "check_tree_shape.py"
_SPEC = importlib.util.spec_from_file_location("check_tree_shape", _CHECK)
check = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = check
_SPEC.loader.exec_module(check)

POINTER_SHA = "a" * 40
BLOB_MODE = "100644"
GITENV = {
    **os.environ,
    "GIT_AUTHOR_NAME": "test",
    "GIT_AUTHOR_EMAIL": "test@example.invalid",
    "GIT_COMMITTER_NAME": "test",
    "GIT_COMMITTER_EMAIL": "test@example.invalid",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
}


def _git(repo, *args, stdin=None):
    done = subprocess.run(["git", *args], cwd=repo, input=stdin, capture_output=True, check=True, env=GITENV)
    return done.stdout


def _good_entries():
    """The committed shape the public repository must have: pointer, declaration and one workflow."""
    return [
        check.TreeEntry("160000", "commit", POINTER_SHA, "proprietary"),
        check.TreeEntry(BLOB_MODE, "blob", "b" * 40, ".gitmodules"),
        check.TreeEntry(BLOB_MODE, "blob", "c" * 40, ".github/workflows/ci.yml"),
        check.TreeEntry(BLOB_MODE, "blob", "d" * 40, "README.md"),
    ]


def _reader(files):
    """A stand-in for `git cat-file blob`: content looked up by object id."""
    contents = {
        "b" * 40: check.GITMODULES_PINNED,
        "c" * 40: b"with:\n  submodules: false\n",
        "d" * 40: b"readme",
    }
    contents.update(files)
    return lambda sha: contents[sha]


def _build(repo, entries):
    """Commit exactly `entries` as (mode, path, content). Bytes become a blob; a str is a raw object id."""
    _git(repo, "init", "-q")
    for mode, path, content in entries:
        if isinstance(content, bytes):
            sha = _git(repo, "hash-object", "-w", "--stdin", stdin=content).decode().strip()
        else:
            sha = content
        _git(repo, "update-index", "--add", "--cacheinfo", f"{mode},{sha},{path}")
    _git(repo, "commit", "-q", "-m", "tree")


def _good_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _build(
        repo,
        [
            ("160000", "proprietary", POINTER_SHA),
            (BLOB_MODE, ".gitmodules", check.GITMODULES_PINNED),
            (BLOB_MODE, "README.md", b"readme"),
        ],
    )
    return repo


def _run(repo, *args):
    return check.main(["--root", str(repo), *args])


# ---- parse_ls_tree -------------------------------------------------------------------------------


def test_parse_ls_tree_reads_records_and_skips_empty_ones():
    first = b"160000 commit " + POINTER_SHA.encode() + b"\tproprietary"
    second = b"100644 blob " + b"b" * 40 + b"\tREADME.md"
    raw = first + b"\0" + second + b"\0\0"
    entries = check.parse_ls_tree(raw)
    assert entries == [
        check.TreeEntry("160000", "commit", POINTER_SHA, "proprietary"),
        check.TreeEntry("100644", "blob", "b" * 40, "README.md"),
    ]


def test_parse_ls_tree_accepts_an_empty_listing():
    assert check.parse_ls_tree(b"") == []


def test_parse_ls_tree_keeps_a_tab_inside_a_path():
    raw = b"100644 blob " + b"b" * 40 + b"\ta\tb.txt\0"
    assert check.parse_ls_tree(raw)[0].path == "a\tb.txt"


def test_parse_ls_tree_refuses_a_line_with_no_tab():
    with pytest.raises(check.CheckError, match="cannot read"):
        check.parse_ls_tree(b"100644 blob " + b"b" * 40 + b"\0")


def test_parse_ls_tree_refuses_a_line_with_the_wrong_field_count():
    with pytest.raises(check.CheckError, match="cannot read"):
        check.parse_ls_tree(b"100644 blob\tREADME.md\0")


def test_parse_ls_tree_refuses_a_bad_mode_or_kind():
    with pytest.raises(check.CheckError, match="mode or kind"):
        check.parse_ls_tree(b"10064x blob " + b"b" * 40 + b"\tREADME.md\0")
    with pytest.raises(check.CheckError, match="mode or kind"):
        check.parse_ls_tree(b"100644 tag " + b"b" * 40 + b"\tREADME.md\0")


def test_parse_ls_tree_refuses_a_bad_object_id():
    with pytest.raises(check.CheckError, match="object id"):
        check.parse_ls_tree(b"100644 blob ZZZ\tREADME.md\0")


def test_parse_ls_tree_refuses_a_path_that_is_not_utf8():
    with pytest.raises(check.CheckError, match="not UTF-8"):
        check.parse_ls_tree(b"100644 blob " + b"b" * 40 + b"\t\xff\xfe.txt\0")


def test_parse_ls_tree_refuses_too_many_entries(monkeypatch):
    monkeypatch.setattr(check, "MAX_TREE_ENTRIES", 1)
    first = b"100644 blob " + b"b" * 40 + b"\ta"
    second = b"100644 blob " + b"b" * 40 + b"\tb"
    raw = first + b"\0" + second + b"\0"
    with pytest.raises(check.CheckError, match="more than 1 entries"):
        check.parse_ls_tree(raw)


# ---- validated_prefix and scope_entries ----------------------------------------------------------


def test_validated_prefix_accepts_the_root_and_a_folder():
    assert check.validated_prefix("") == ""
    assert check.validated_prefix("open/") == "open/"
    assert check.validated_prefix("a/b/") == "a/b/"


@pytest.mark.parametrize("text", ["open", "/open/", "../open/", "a//b/"])
def test_validated_prefix_refuses_anything_else(text):
    with pytest.raises(check.CheckError, match="cannot use"):
        check.validated_prefix(text)


def test_scope_entries_keeps_everything_at_the_root():
    entries = _good_entries()
    assert check.scope_entries(entries, "") == entries


def test_scope_entries_keeps_only_the_folder_and_makes_paths_relative():
    entries = [
        check.TreeEntry(BLOB_MODE, "blob", "b" * 40, "open/README.md"),
        check.TreeEntry(BLOB_MODE, "blob", "c" * 40, "desktop/x.rs"),
    ]
    scoped = check.scope_entries(entries, "open/")
    assert [entry.path for entry in scoped] == ["README.md"]


# ---- symlink_problem -----------------------------------------------------------------------------


def test_symlink_inside_the_tree_is_fine():
    assert check.symlink_problem("docs/guide.md", b"../README.md") is None


def test_symlink_must_hold_utf8():
    assert check.symlink_problem("a", b"\xff") == "does not hold a UTF-8 target"


def test_symlink_must_not_be_empty():
    assert check.symlink_problem("a", b"") == "has an empty target"


def test_symlink_must_not_be_absolute():
    assert "absolute path" in check.symlink_problem("a", b"/etc/passwd")


def test_symlink_must_not_escape_the_tree():
    assert "outside the tree" in check.symlink_problem("a", b"../../secret")
    assert "outside the tree" in check.symlink_problem("a", b"..")


def test_symlink_must_not_point_into_the_private_submodule():
    assert "private submodule" in check.symlink_problem("notes", b"proprietary/desktop")
    assert "private submodule" in check.symlink_problem("notes", b"proprietary")


# ---- workflow_problems ---------------------------------------------------------------------------


def test_workflow_with_submodules_false_passes():
    raw = b"    with:\n      submodules: false\n"
    assert check.workflow_problems(".github/workflows/ci.yml", raw) == []


def test_workflow_with_no_submodules_key_passes():
    assert check.workflow_problems(".github/workflows/ci.yml", b"steps: []\n") == []


def test_workflow_that_fetches_submodules_is_refused():
    raw = b"    with:\n      submodules: true\n"
    problems = check.workflow_problems(".github/workflows/ci.yml", raw)
    assert len(problems) == 1
    assert "submodules: true" in problems[0]


def test_workflow_with_an_empty_submodules_value_is_refused():
    problems = check.workflow_problems(".github/workflows/ci.yml", b"    submodules:\n")
    assert "(empty)" in problems[0]


def test_workflow_with_a_quoted_false_passes():
    assert check.workflow_problems("w.yml", b"    submodules: 'false'\n") == []


def test_workflow_list_form_key_is_checked():
    problems = check.workflow_problems("w.yml", b"      - submodules: recursive\n")
    assert len(problems) == 1


def test_workflow_that_is_not_utf8_is_refused():
    problems = check.workflow_problems("w.yml", b"\xff\xfe")
    assert "not UTF-8" in problems[0]


def test_workflow_over_the_size_cap_is_refused(monkeypatch):
    monkeypatch.setattr(check, "MAX_WORKFLOW_BYTES", 4)
    assert "too large" in check.workflow_problems("w.yml", b"0123456789")[0]


# ---- changed_pointer_problems --------------------------------------------------------------------


def test_no_changes_to_the_pointer_passes():
    assert check.changed_pointer_problems(["README.md", "src/x.py"]) == []


@pytest.mark.parametrize("name", [".gitmodules", "proprietary", "proprietary/desktop/x.rs"])
def test_a_change_to_the_pointer_or_declaration_is_refused(name):
    problems = check.changed_pointer_problems(["README.md", name])
    assert name in problems[0]


# ---- tree_problems -------------------------------------------------------------------------------


def test_the_good_shape_passes():
    assert check.tree_problems(_good_entries(), _reader({})) == []


def test_a_missing_pointer_is_refused():
    entries = [e for e in _good_entries() if e.path != "proprietary"]
    problems = check.tree_problems(entries, _reader({}))
    assert any("no `proprietary` entry" in p for p in problems)


def test_an_ordinary_folder_at_the_pointer_path_is_refused():
    entries = [check.TreeEntry("040000", "tree", "e" * 40, "proprietary"), *_good_entries()[1:]]
    problems = check.tree_problems(entries, _reader({}))
    assert any("single submodule pointer" in p for p in problems)


def test_a_file_at_the_pointer_path_is_refused():
    entries = [check.TreeEntry(BLOB_MODE, "blob", "f" * 40, "proprietary"), *_good_entries()[1:]]
    problems = check.tree_problems(entries, _reader({}))
    assert any("single submodule pointer" in p for p in problems)


def test_a_path_beneath_the_pointer_is_refused():
    entries = [*_good_entries(), check.TreeEntry(BLOB_MODE, "blob", "f" * 40, "proprietary/desktop/x.rs")]
    problems = check.tree_problems(entries, _reader({}))
    assert any("beneath `proprietary/`" in p and "proprietary/desktop/x.rs" in p for p in problems)


def test_a_stray_open_entry_is_refused():
    entries = [*_good_entries(), check.TreeEntry(BLOB_MODE, "blob", "f" * 40, "open/README.md")]
    problems = check.tree_problems(entries, _reader({}))
    assert any("`open` entry" in p for p in problems)


def test_an_open_file_at_the_root_is_refused():
    entries = [*_good_entries(), check.TreeEntry(BLOB_MODE, "blob", "f" * 40, "open")]
    problems = check.tree_problems(entries, _reader({}))
    assert any("`open` entry" in p for p in problems)


def test_a_missing_gitmodules_is_refused():
    entries = [e for e in _good_entries() if e.path != ".gitmodules"]
    problems = check.tree_problems(entries, _reader({}))
    assert any("no .gitmodules" in p for p in problems)


def test_a_gitmodules_folder_is_refused():
    entries = [e for e in _good_entries() if e.path != ".gitmodules"]
    entries.append(check.TreeEntry("040000", "tree", "e" * 40, ".gitmodules"))
    problems = check.tree_problems(entries, _reader({}))
    assert any("plain file" in p for p in problems)


def test_a_gitmodules_symlink_is_refused_as_not_a_plain_file():
    entries = [e for e in _good_entries() if e.path != ".gitmodules"]
    entries.append(check.TreeEntry("120000", "blob", "b" * 40, ".gitmodules"))
    problems = check.tree_problems(entries, _reader({}))
    assert any("plain file" in p for p in problems)


def test_a_changed_gitmodules_is_refused():
    reader = _reader({"b" * 40: b'[submodule "proprietary"]\n\turl = https://example.invalid/x.git\n'})
    problems = check.tree_problems(_good_entries(), reader)
    assert any("differs from the pinned declaration" in p for p in problems)


def test_a_symlink_that_escapes_is_refused():
    entries = [*_good_entries(), check.TreeEntry("120000", "blob", "e" * 40, "link")]
    problems = check.tree_problems(entries, _reader({"e" * 40: b"../../outside"}))
    assert any(p.startswith("the symlink link ") for p in problems)


def test_a_symlink_that_stays_inside_passes():
    entries = [*_good_entries(), check.TreeEntry("120000", "blob", "e" * 40, "link")]
    assert check.tree_problems(entries, _reader({"e" * 40: b"README.md"})) == []


def test_a_workflow_that_fetches_the_submodule_is_refused():
    reader = _reader({"c" * 40: b"      submodules: true\n"})
    problems = check.tree_problems(_good_entries(), reader)
    assert any("submodules: true" in p for p in problems)


def test_a_symlink_named_like_a_workflow_is_treated_as_a_symlink_only():
    entries = [*_good_entries(), check.TreeEntry("120000", "blob", "e" * 40, ".github/workflows/x.yml")]
    problems = check.tree_problems(entries, _reader({"e" * 40: b"../../../outside"}))
    assert any("symlink" in p for p in problems)
    assert not any("submodules" in p for p in problems)


def test_a_non_workflow_yaml_file_is_not_read_as_a_workflow():
    entries = [*_good_entries(), check.TreeEntry(BLOB_MODE, "blob", "e" * 40, "docs/x.yml")]
    reader = _reader({"e" * 40: b"submodules: true\n"})
    assert check.tree_problems(entries, reader) == []


# ---- artefact_problems ---------------------------------------------------------------------------


def _tar(path, names):
    with tarfile.open(path, "w:gz") as archive:
        for name in names:
            data = b"x"
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return path


def _wheel(path, names):
    with zipfile.ZipFile(path, "w") as archive:
        for name in names:
            archive.writestr(name, b"x")
    return path


def test_a_clean_sdist_passes(tmp_path):
    archive = _tar(tmp_path / "pkg-1.0.tar.gz", ["pkg-1.0/README.md", "pkg-1.0/src/x.py"])
    assert check.artefact_problems(archive) == []


def test_an_sdist_with_a_proprietary_member_is_refused(tmp_path):
    archive = _tar(tmp_path / "pkg-1.0.tar.gz", ["pkg-1.0/proprietary/desktop/x.rs"])
    problems = check.artefact_problems(archive)
    assert "pkg-1.0/proprietary/desktop/x.rs" in problems[0]


def test_a_clean_wheel_passes(tmp_path):
    archive = _wheel(tmp_path / "pkg-1.0-py3-none-any.whl", ["pkg/__init__.py"])
    assert check.artefact_problems(archive) == []


def test_a_wheel_with_a_proprietary_member_is_refused(tmp_path):
    archive = _wheel(tmp_path / "pkg-1.0-py3-none-any.whl", ["pkg/proprietary/x.py"])
    assert check.artefact_problems(archive)


def test_a_proprietary_name_inside_a_file_name_is_not_a_folder(tmp_path):
    archive = _tar(tmp_path / "pkg-1.0.tar.gz", ["pkg-1.0/notproprietary.txt"])
    assert check.artefact_problems(archive) == []


def test_an_archive_that_cannot_be_read_is_a_check_error(tmp_path):
    bad = tmp_path / "pkg-1.0.tar.gz"
    bad.write_bytes(b"not an archive")
    with pytest.raises(check.CheckError, match="could not be read"):
        check.artefact_problems(bad)


def test_a_corrupt_wheel_is_a_check_error(tmp_path):
    bad = tmp_path / "pkg-1.0-py3-none-any.whl"
    bad.write_bytes(b"not a zip")
    with pytest.raises(check.CheckError, match="could not be read"):
        check.artefact_problems(bad)


def test_a_missing_archive_is_a_check_error(tmp_path):
    with pytest.raises(check.CheckError, match="could not be read"):
        check.artefact_problems(tmp_path / "missing.whl")


def test_an_unknown_archive_type_is_a_check_error(tmp_path):
    other = tmp_path / "pkg.zip"
    other.write_bytes(b"x")
    with pytest.raises(check.CheckError, match=r"is not a \.whl or \.tar\.gz"):
        check.artefact_problems(other)


def test_an_archive_over_the_member_cap_is_a_check_error(tmp_path, monkeypatch):
    monkeypatch.setattr(check, "MAX_ARTEFACT_MEMBERS", 1)
    tar_archive = _tar(tmp_path / "pkg.tar.gz", ["a", "b"])
    with pytest.raises(check.CheckError, match="more than 1 members"):
        check.artefact_problems(tar_archive)
    wheel_archive = _wheel(tmp_path / "pkg.whl", ["a", "b"])
    with pytest.raises(check.CheckError, match="more than 1 members"):
        check.artefact_problems(wheel_archive)


# ---- git layer -----------------------------------------------------------------------------------


def test_load_tree_reads_the_committed_root(tmp_path):
    repo = _good_repo(tmp_path)
    prefix, entries = check.load_tree(repo)
    assert prefix == ""
    assert {e.path for e in entries} == {"proprietary", ".gitmodules", "README.md"}


def test_load_tree_scopes_to_the_engine_folder(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _build(
        repo,
        [
            ("160000", "open/proprietary", POINTER_SHA),
            (BLOB_MODE, "open/.gitmodules", check.GITMODULES_PINNED),
            (BLOB_MODE, "desktop/app.rs", b"closed"),
        ],
    )
    engine = repo / "open"
    engine.mkdir()
    prefix, entries = check.load_tree(engine)
    assert prefix == "open/"
    assert {e.path for e in entries} == {"proprietary", ".gitmodules"}
    assert check.tree_problems(entries, lambda sha: check.GITMODULES_PINNED) == []


def test_a_real_repository_with_the_good_shape_passes(tmp_path):
    repo = _good_repo(tmp_path)
    assert _run(repo) == 0


def test_a_real_repository_that_commits_a_closed_file_fails(tmp_path):
    # A gitlink and a file cannot share the `proprietary` path in one index, so a leak is an
    # ordinary folder beneath that path, with no pointer at all.
    repo = tmp_path / "repo"
    repo.mkdir()
    _build(
        repo,
        [
            (BLOB_MODE, ".gitmodules", check.GITMODULES_PINNED),
            (BLOB_MODE, "proprietary/desktop/app.rs", b"closed"),
        ],
    )
    assert _run(repo) == 1


def test_pr_changed_names_reports_a_changed_pointer(tmp_path):
    repo = _good_repo(tmp_path)
    base = _git(repo, "rev-parse", "HEAD").decode().strip()
    content = b'[submodule "x"]\n'
    _git(repo, "update-index", "--add", "--cacheinfo", f"{BLOB_MODE},{_hash(repo, content)},.gitmodules")
    _git(repo, "commit", "-q", "-m", "change")
    assert check.pr_changed_names(repo, "", base) == [".gitmodules"]


def _hash(repo, content):
    return _git(repo, "hash-object", "-w", "--stdin", stdin=content).decode().strip()


def test_pr_changed_names_scopes_to_the_engine_folder(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _build(repo, [(BLOB_MODE, "desktop/app.rs", b"one"), (BLOB_MODE, "open/README.md", b"one")])
    base = _git(repo, "rev-parse", "HEAD").decode().strip()
    _git(repo, "update-index", "--add", "--cacheinfo", f"{BLOB_MODE},{_hash(repo, b'two')},open/.gitmodules")
    _git(repo, "update-index", "--add", "--cacheinfo", f"{BLOB_MODE},{_hash(repo, b'three')},desktop/app.rs")
    _git(repo, "commit", "-q", "-m", "change")
    engine = repo / "open"
    engine.mkdir(exist_ok=True)
    assert check.pr_changed_names(engine, "open/", base) == [".gitmodules"]


def test_pr_changed_names_refuses_a_bad_base(tmp_path):
    repo = _good_repo(tmp_path)
    with pytest.raises(check.CheckError, match="full commit id"):
        check.pr_changed_names(repo, "", "not-a-sha")


def test_pr_changed_names_refuses_an_unknown_base(tmp_path):
    repo = _good_repo(tmp_path)
    with pytest.raises(check.CheckError, match="failed"):
        check.pr_changed_names(repo, "", "e" * 40)


def test_a_pull_request_that_changes_the_pointer_fails(tmp_path):
    repo = _good_repo(tmp_path)
    base = _git(repo, "rev-parse", "HEAD").decode().strip()
    _git(repo, "update-index", "--add", "--cacheinfo", f"160000,{'9' * 40},proprietary")
    _git(repo, "commit", "-q", "-m", "move pointer")
    assert _run(repo, "--pr-base", base) == 1


def test_a_pull_request_that_leaves_the_pointer_alone_passes(tmp_path):
    repo = _good_repo(tmp_path)
    base = _git(repo, "rev-parse", "HEAD").decode().strip()
    _git(repo, "update-index", "--add", "--cacheinfo", f"{BLOB_MODE},{_hash(repo, b'new')},README.md")
    _git(repo, "commit", "-q", "-m", "edit readme")
    assert _run(repo, "--pr-base", base) == 0


def test_a_folder_that_is_not_a_repository_is_a_check_error(tmp_path, capsys):
    assert _run(tmp_path) == 2
    assert "could not run" in capsys.readouterr().err


def test_a_missing_root_folder_is_a_check_error(tmp_path, capsys):
    assert _run(tmp_path / "nope") == 2
    assert "is not a folder" in capsys.readouterr().err


def test_git_missing_is_a_check_error(tmp_path, monkeypatch, capsys):
    def missing(*_args, **_kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(check.subprocess, "run", missing)
    assert _run(tmp_path) == 2
    assert "git is not installed" in capsys.readouterr().err


def test_git_that_hangs_is_a_check_error(tmp_path, monkeypatch, capsys):
    def hang(cmd, **_kwargs):
        raise subprocess.TimeoutExpired(cmd, check.GIT_TIMEOUT_SECONDS)

    monkeypatch.setattr(check.subprocess, "run", hang)
    assert _run(tmp_path) == 2
    assert "did not finish" in capsys.readouterr().err


def test_git_that_cannot_start_is_a_check_error(tmp_path, monkeypatch, capsys):
    def denied(*_args, **_kwargs):
        raise PermissionError("denied")

    monkeypatch.setattr(check.subprocess, "run", denied)
    assert _run(tmp_path) == 2
    assert "could not run" in capsys.readouterr().err


def test_git_that_exits_non_zero_is_a_check_error(tmp_path, monkeypatch, capsys):
    def failed(cmd, **_kwargs):
        return subprocess.CompletedProcess(cmd, 128, stdout=b"", stderr=b"fatal: nope\n")

    monkeypatch.setattr(check.subprocess, "run", failed)
    assert _run(tmp_path) == 2
    assert "fatal: nope" in capsys.readouterr().err


# ---- main ----------------------------------------------------------------------------------------


def test_main_reports_each_problem_and_exits_one(tmp_path, capsys):
    repo = tmp_path / "repo"
    repo.mkdir()
    _build(repo, [(BLOB_MODE, "README.md", b"no pointer here")])
    assert _run(repo) == 1
    err = capsys.readouterr().err
    assert "no `proprietary` entry" in err
    assert "problem(s) found" in err


def test_main_passes_and_says_so(tmp_path, capsys):
    assert _run(_good_repo(tmp_path)) == 0
    assert "every rule holds" in capsys.readouterr().out


def test_main_checks_artefacts(tmp_path, capsys):
    clean = _wheel(tmp_path / "ok.whl", ["pkg/x.py"])
    dirty = _wheel(tmp_path / "bad.whl", ["proprietary/x.py"])
    assert check.main(["--artefact", str(clean)]) == 0
    assert check.main(["--artefact", str(dirty)]) == 1
    assert "beneath a `proprietary` folder" in capsys.readouterr().err


def test_main_refuses_artefact_with_pr_base(tmp_path):
    with pytest.raises(SystemExit) as caught:
        check.main(["--artefact", str(tmp_path / "x.whl"), "--pr-base", "a" * 40])
    assert caught.value.code == 2


def test_main_artefact_that_cannot_be_read_exits_two(tmp_path, capsys):
    assert check.main(["--artefact", str(tmp_path / "missing.whl")]) == 2
    assert "could not run" in capsys.readouterr().err


def test_pr_changed_names_refuses_a_path_that_is_not_utf8(tmp_path, monkeypatch):
    repo = _good_repo(tmp_path)
    monkeypatch.setattr(check, "_git", lambda root, *args, **kwargs: b"\xff.gitmodules\0")
    with pytest.raises(check.CheckError, match="not UTF-8"):
        check.pr_changed_names(repo, "", "a" * 40)


def test_pr_changed_names_ignores_changes_outside_the_engine_folder(tmp_path, monkeypatch):
    repo = _good_repo(tmp_path)
    monkeypatch.setattr(check, "_git", lambda root, *args, **kwargs: b"desktop/app.rs\0open/.gitmodules\0")
    assert check.pr_changed_names(repo, "open/", "a" * 40) == [".gitmodules"]


def test_running_the_file_as_a_script_exits_with_the_check_result(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["check_tree_shape.py", "--root", str(tmp_path / "missing")])
    with pytest.raises(SystemExit) as caught:
        runpy.run_path(str(_CHECK), run_name="__main__")
    assert caught.value.code == 2
