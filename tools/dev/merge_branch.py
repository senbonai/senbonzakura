#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Merge a branch into the current branch, and test the result before it is committed.

WHY THIS EXISTS

A "merge X into dev" task was a helper's whole job, and most of that job was mechanical: run the
merge, run the tests, and commit when they pass. The one part that needs judgement is a conflict,
and that is the only part a helper should be handed. This script does the mechanical half and
hands over exactly two things: the conflicted files, and the tests that now fail.

WHAT IT DOES, IN ORDER

  1. Refuses a dirty working tree, because a merge over someone's uncommitted work is how that work
     is lost. Nothing is stashed or reset to get around this.
  2. Confirms the source ref resolves to a commit.
  3. Runs `git merge --no-ff --no-commit`, so the result exists but is not yet a commit.
  4. Conflicts: lists the conflicted files and leaves the merge in progress for a person or an AI
     to resolve. The merge is not aborted, because the resolution is the work that is left.
  5. No conflicts: runs pytest with JUnit output and a deadline. Failing tests abort THIS merge
     (`git merge --abort` undoes only the merge in progress, which the script made) and list the
     failing tests.
  6. Tests pass: commits with git's own merge message. No attribution lines are added.

EXIT CODES
  0  merged and committed
  1  a conflict is waiting for resolution, or tests failed and the merge was aborted
  2  the merge could not be attempted or checked (dirty tree, unknown ref, failed git step,
     unreadable test report). Nothing was committed.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: The longest any git or test step may run, in seconds.
STEP_TIMEOUT = 3600


class MergeError(RuntimeError):
    """The merge could not be attempted or checked. Exit code 2, nothing committed."""


def default_run(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True,
                              timeout=STEP_TIMEOUT, check=False)
    except subprocess.TimeoutExpired as e:
        raise MergeError(f"{cmd[0]} did not finish within {STEP_TIMEOUT}s: {' '.join(cmd)}") from e
    except OSError as e:
        raise MergeError(f"{cmd[0]} could not be run: {e}") from e


def _detail(proc: subprocess.CompletedProcess) -> str:
    return (proc.stderr or proc.stdout or "").strip() or "no message"


def preflight(source: str, run) -> None:
    status = run(["git", "status", "--porcelain"], ROOT)
    if status.returncode != 0:
        raise MergeError(f"git status failed: {_detail(status)}")
    if status.stdout.strip():
        raise MergeError("the working tree has uncommitted changes, so a merge could overwrite them; "
                         "commit or move them first")
    ref = run(["git", "rev-parse", "--verify", "--quiet", f"{source}^{{commit}}"], ROOT)
    if ref.returncode != 0:
        raise MergeError(f"{source!r} does not name a commit in this repository")


def conflicted_files(run) -> list[str]:
    proc = run(["git", "diff", "--name-only", "--diff-filter=U"], ROOT)
    if proc.returncode != 0:
        raise MergeError(f"git could not list the conflicts: {_detail(proc)}")
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def failed_tests(junit: Path) -> list[str]:
    """Names of the test cases that failed or errored, from a JUnit report."""
    try:
        tree = ET.parse(junit)  # noqa: S314 - reads the JUnit report this tool's own test run wrote
    except (OSError, ET.ParseError) as e:
        raise MergeError(f"the test report at {junit} could not be read: {e}") from e
    return [
        f"{case.get('classname', '')}::{case.get('name', '')}"
        for case in tree.iter("testcase")
        if case.find("failure") is not None or case.find("error") is not None
    ]


def run_tests(workers: int, run, workdir: Path) -> tuple[int, list[str]]:
    junit = workdir / "junit.xml"
    cmd = [sys.executable, "-m", "pytest", "-q", "--no-cov", "-n", str(workers),
           "-m", "not journey and not slow and not live", f"--junitxml={junit}"]
    proc = run(cmd, ROOT)
    if not junit.exists():
        raise MergeError(f"pytest wrote no JUnit report (exit {proc.returncode}); the suite did not "
                         f"run. Last output: {(proc.stderr or proc.stdout or '').strip()[-300:] or 'none'}")
    return proc.returncode, failed_tests(junit)


def _abort_merge(run, reason: str) -> None:
    """Undo the merge this script started, and only that. Never a stash or a reset."""
    abort = run(["git", "merge", "--abort"], ROOT)
    if abort.returncode != 0:
        raise MergeError(f"{reason}, and the merge could not be aborted: {_detail(abort)}")


def merge(source: str, *, workers: int, run, workdir: Path) -> tuple[int, str]:
    preflight(source, run)
    head = run(["git", "rev-parse", "--abbrev-ref", "HEAD"], ROOT)
    if head.returncode != 0:
        raise MergeError(f"git could not name the current branch: {_detail(head)}")
    target = head.stdout.strip()

    merged = run(["git", "merge", "--no-ff", "--no-commit", source], ROOT)
    if merged.returncode != 0:
        files = conflicted_files(run)
        if not files:
            raise MergeError(f"git merge {source} failed without conflicts: {_detail(merged)}")
        return 1, (f"merge of {source} into {target} has conflicts in {len(files)} file(s), "
                   f"left in progress for resolution:\n  " + "\n  ".join(files))

    code, failures = run_tests(workers, run, workdir)
    if code != 0 and not failures:
        _abort_merge(run, "the test run failed without naming a failing test, so it is not trusted")
        raise MergeError(f"pytest exited {code} with no failing test in its report; the run is not "
                         f"trusted, and the merge was aborted")
    if failures:
        _abort_merge(run, "tests fail with it applied")
        return 1, (f"merge of {source} into {target} was aborted: {len(failures)} test(s) fail "
                   f"with it applied:\n  " + "\n  ".join(failures))

    commit = run(["git", "commit", "--no-edit"], ROOT)
    if commit.returncode != 0:
        raise MergeError(f"git commit failed after a clean merge: {_detail(commit)}")
    return 0, f"merged {source} into {target} and committed; the suite passed."


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Merge a branch into the current one, test it, and commit only if the tests pass.")
    ap.add_argument("source", help="the branch, tag or commit to merge in")
    ap.add_argument("--workers", type=int, default=4,
                    help="pytest workers (default: 4, as in CI; use 2 on a shared machine)")
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    if a.workers < 1:
        print("merge_branch: --workers must be at least 1.", file=sys.stderr)
        return 2
    try:
        with tempfile.TemporaryDirectory(prefix="merge-branch-") as tmp:
            code, text = merge(a.source, workers=a.workers, run=default_run, workdir=Path(tmp))
        print(text)
    except MergeError as e:
        print(f"merge_branch: {str(e).rstrip('.')}. Nothing was committed.", file=sys.stderr)
        return 2
    else:
        return code


if __name__ == "__main__":   # pragma: no cover
    sys.exit(main())
