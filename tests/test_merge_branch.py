# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""A merge must never be committed over a dirty tree, a conflict, or a failing suite.

WHAT THESE GUARD HARDEST. A merge that the tests reject is aborted, so a failing branch never lands
in the target. A test run that wrote no report is refused rather than read as a pass. The git
runner is injected, so these tests drive every branch against a scripted git.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "dev"))

import merge_branch as mb  # noqa: E402


def proc(rc=0, out="", err=""):
    return subprocess.CompletedProcess(args=[], returncode=rc, stdout=out, stderr=err)


class FakeGit:
    """Answers each git command from a table; records every command it was asked."""

    def __init__(self, answers, junit=None, pytest_rc=0):
        self.answers = answers
        self.junit = junit          # XML text to write for pytest, or None for no report
        self.pytest_rc = pytest_rc
        self.calls = []

    def __call__(self, cmd, cwd):
        self.calls.append(cmd)
        if cmd[0] == "git":
            key = " ".join(cmd[1:3])
            if key in self.answers:
                return self.answers[key]
            return proc(0)
        out = next(c for c in cmd if c.startswith("--junitxml=")).split("=", 1)[1]
        if self.junit is not None:
            Path(out).write_text(self.junit, encoding="utf-8")
        return proc(self.pytest_rc)


CLEAN = {"status --porcelain": proc(0, ""),
         "rev-parse --verify": proc(0, "abc\n"),
         "rev-parse --abbrev-ref": proc(0, "dev\n")}

PASSING = '<testsuite><testcase classname="t" name="a"/></testsuite>'
FAILING = ('<testsuite><testcase classname="tests.t" name="test_one"><failure/></testcase>'
           '<testcase classname="tests.t" name="test_two"><error/></testcase>'
           '<testcase classname="tests.t" name="test_ok"/></testsuite>')


def fake(answers, junit=PASSING, pytest_rc=0):
    merged = dict(CLEAN)
    merged.update(answers)
    return FakeGit(merged, junit=junit, pytest_rc=pytest_rc)


# ---- preflight ----------------------------------------------------------------------------------

def test_preflight_refuses_a_dirty_tree(tmp_path):
    git = fake({"status --porcelain": proc(0, " M a.py\n")})
    with pytest.raises(mb.MergeError, match="uncommitted changes"):
        mb.merge("feature", workers=2, run=git, workdir=tmp_path)
    assert not any("merge" in c for c in git.calls[1:])


def test_preflight_reports_a_failed_status(tmp_path):
    git = fake({"status --porcelain": proc(128, "", "fatal: not a repo")})
    with pytest.raises(mb.MergeError, match="git status failed"):
        mb.merge("feature", workers=2, run=git, workdir=tmp_path)


def test_preflight_refuses_an_unknown_ref(tmp_path):
    git = fake({"rev-parse --verify": proc(1)})
    with pytest.raises(mb.MergeError, match="does not name a commit"):
        mb.merge("nope", workers=2, run=git, workdir=tmp_path)


def test_failed_branch_lookup_is_refused(tmp_path):
    git = fake({"rev-parse --abbrev-ref": proc(128, "", "fatal")})
    with pytest.raises(mb.MergeError, match="current branch"):
        mb.merge("feature", workers=2, run=git, workdir=tmp_path)


# ---- conflicts ----------------------------------------------------------------------------------

def test_a_conflict_is_left_in_progress_and_its_files_are_listed(tmp_path):
    git = fake({"merge --no-ff": proc(1, "", "CONFLICT"),
                "diff --name-only": proc(0, "src/a.py\nsrc/b.py\n")})
    code, text = mb.merge("feature", workers=2, run=git, workdir=tmp_path)
    assert code == 1 and "conflicts in 2 file(s)" in text and "src/b.py" in text
    assert not any(c[:2] == ["git", "merge"] and "--abort" in c for c in git.calls)


def test_a_failed_merge_with_no_conflicts_is_refused(tmp_path):
    git = fake({"merge --no-ff": proc(128, "", "refusing to merge unrelated histories")})
    with pytest.raises(mb.MergeError, match="without conflicts"):
        mb.merge("feature", workers=2, run=git, workdir=tmp_path)


def test_a_failed_conflict_listing_is_refused(tmp_path):
    git = fake({"merge --no-ff": proc(1, "", "CONFLICT"),
                "diff --name-only": proc(2, "", "boom")})
    with pytest.raises(mb.MergeError, match="could not list the conflicts"):
        mb.merge("feature", workers=2, run=git, workdir=tmp_path)


# ---- tests --------------------------------------------------------------------------------------

def test_a_clean_merge_with_passing_tests_is_committed(tmp_path):
    git = fake({})
    code, text = mb.merge("feature", workers=2, run=git, workdir=tmp_path)
    assert code == 0 and "committed" in text
    assert git.calls[-1] == ["git", "commit", "--no-edit"]


def test_failing_tests_abort_the_merge_and_name_the_tests(tmp_path):
    git = fake({}, junit=FAILING, pytest_rc=1)
    code, text = mb.merge("feature", workers=2, run=git, workdir=tmp_path)
    assert code == 1 and "aborted" in text
    assert "tests.t::test_one" in text and "tests.t::test_two" in text
    assert "test_ok" not in text
    assert git.calls[-1] == ["git", "merge", "--abort"]


def test_a_failed_abort_is_refused_loudly(tmp_path):
    git = fake({"merge --abort": proc(1, "", "cannot abort")}, junit=FAILING, pytest_rc=1)
    with pytest.raises(mb.MergeError, match="could not be aborted"):
        mb.merge("feature", workers=2, run=git, workdir=tmp_path)


def test_a_nonzero_pytest_with_no_failing_case_is_not_trusted_and_aborted(tmp_path):
    git = fake({}, junit=PASSING, pytest_rc=2)
    with pytest.raises(mb.MergeError, match="not trusted, and the merge was aborted"):
        mb.merge("feature", workers=2, run=git, workdir=tmp_path)
    assert not any(c == ["git", "commit", "--no-edit"] for c in git.calls)
    assert git.calls[-1] == ["git", "merge", "--abort"]


def test_an_untrusted_run_whose_abort_fails_says_so(tmp_path):
    git = fake({"merge --abort": proc(1, "", "locked")}, junit=PASSING, pytest_rc=2)
    with pytest.raises(mb.MergeError, match="could not be aborted"):
        mb.merge("feature", workers=2, run=git, workdir=tmp_path)


def test_a_test_run_with_no_report_is_refused(tmp_path):
    git = fake({}, junit=None, pytest_rc=2)
    with pytest.raises(mb.MergeError, match="wrote no JUnit report"):
        mb.merge("feature", workers=2, run=git, workdir=tmp_path)


def test_an_unreadable_report_is_refused(tmp_path):
    git = fake({}, junit="<testsuite><testcase")
    with pytest.raises(mb.MergeError, match="could not be read"):
        mb.merge("feature", workers=2, run=git, workdir=tmp_path)


def test_a_failed_commit_after_a_clean_merge_is_refused(tmp_path):
    git = fake({"commit --no-edit": proc(1, "", "hook rejected")})
    with pytest.raises(mb.MergeError, match="git commit failed"):
        mb.merge("feature", workers=2, run=git, workdir=tmp_path)


def test_failed_tests_list_is_built_from_the_report_only(tmp_path):
    junit = tmp_path / "j.xml"
    junit.write_text(FAILING, encoding="utf-8")
    assert mb.failed_tests(junit) == ["tests.t::test_one", "tests.t::test_two"]


def test_a_testcase_with_no_names_still_lists_as_failed(tmp_path):
    junit = tmp_path / "j.xml"
    junit.write_text("<testsuite><testcase><failure/></testcase></testsuite>", encoding="utf-8")
    assert mb.failed_tests(junit) == ["::"]


def test_failed_tests_refuses_a_missing_report(tmp_path):
    with pytest.raises(mb.MergeError, match="could not be read"):
        mb.failed_tests(tmp_path / "absent.xml")


# ---- runner and main ----------------------------------------------------------------------------

def test_default_run_turns_a_timeout_into_a_refusal(monkeypatch):
    def hang(*a, **k):
        raise subprocess.TimeoutExpired(cmd=["git"], timeout=1)
    monkeypatch.setattr(mb.subprocess, "run", hang)
    with pytest.raises(mb.MergeError, match="did not finish"):
        mb.default_run(["git", "status"], ROOT)


def test_default_run_turns_a_missing_binary_into_a_refusal(monkeypatch):
    def absent(*a, **k):
        raise FileNotFoundError("no git")
    monkeypatch.setattr(mb.subprocess, "run", absent)
    with pytest.raises(mb.MergeError, match="could not be run"):
        mb.default_run(["git", "status"], ROOT)


def test_default_run_returns_the_completed_process():
    result = mb.default_run([sys.executable, "-c", "print('ok')"], ROOT)
    assert result.returncode == 0 and "ok" in result.stdout


def test_detail_falls_back_through_stderr_stdout_and_a_placeholder():
    assert mb._detail(proc(1, "", "err")) == "err"
    assert mb._detail(proc(1, "out", "")) == "out"
    assert mb._detail(proc(1, "", "")) == "no message"


def test_main_refuses_zero_workers(capsys):
    assert mb.main(["feature", "--workers", "0"]) == 2
    assert "at least 1" in capsys.readouterr().err


def test_main_prints_the_result_and_returns_its_code(monkeypatch, capsys):
    monkeypatch.setattr(mb, "merge", lambda *a, **k: (0, "done"))
    assert mb.main(["feature"]) == 0
    assert "done" in capsys.readouterr().out


def test_main_reports_a_merge_error_as_exit_two(monkeypatch, capsys):
    def boom(*a, **k):
        raise mb.MergeError("the working tree has uncommitted changes")
    monkeypatch.setattr(mb, "merge", boom)
    assert mb.main(["feature"]) == 2
    assert "Nothing was committed" in capsys.readouterr().err


def test_parser_default_workers_is_four():
    assert mb.build_parser().parse_args(["feature"]).workers == 4
