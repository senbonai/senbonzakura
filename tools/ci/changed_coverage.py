#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The coverage rule for the files a change touches, as one command rather than prose.

WHY THIS EXISTS

Every coding brief restated the same rule: at least 90% branch coverage on the changed files. Each
helper then worked out its own command for it, per language, and each command measured something
slightly different. This script does the mechanical half once. It asks git which measured files
changed between a base and HEAD, runs the right coverage tool for each language, and fails with the
list of files that fall short.

WHAT IS MEASURED

  Python   src/senbonzakura/*.py, by pytest-cov with branch coverage. The metric is branches taken
           over branches that exist. A file with no branches is measured by its lines instead.
  Rust     rust/**/*.rs, by cargo-llvm-cov. Line coverage, because llvm-cov does not report branch
           coverage on stable Rust. The gate says so in its output.

Tests, tools and documentation are changed files too, and they are listed as outside the measured
set rather than failing the gate. A changed file that IS measured and is missing from the report
fails the gate, because a file that the tool did not see is not a file that was covered.

WHAT IS NOT MEASURED HERE

The mutation sample. `--mutation-budget` hands the same change to `mutation_sample.py` with
`--since BASE`, which tests the changed modules first. It spends its own budget and is off by
default, because a mutation run is hours of machine time and a coverage gate should not cost that.

EXIT CODES
  0  every measured changed file is at or above the floor
  1  at least one measured changed file is below the floor, or is missing from the report
  2  the check itself could not run (no base, a failed test run, a missing tool, an unreadable
     report). Nothing was decided about coverage, and the reason is printed with its path.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: The floor the repository's rule states. Not a ratchet: a changed file must meet it.
FLOOR = 90.0

#: The longest any single coverage or git step may run. Every wait has a timeout.
STEP_TIMEOUT = 3600

PY_PREFIX = "src/senbonzakura/"
RUST_PREFIX = "rust/"
RUST_MANIFEST = "rust/Cargo.toml"


class CheckError(RuntimeError):
    """The check could not run, so no coverage decision was made. Exit code 2."""


@dataclass(frozen=True)
class FileResult:
    path: str
    metric: str
    percent: float | None
    detail: str


def classify(paths: list[str]) -> tuple[list[str], list[str], list[str]]:
    """Split changed paths into (python, rust, not measured). Deleted files never reach here."""
    python, rust, other = [], [], []
    for p in sorted({p for p in paths if p}):
        if p.startswith(PY_PREFIX) and p.endswith(".py"):
            python.append(p)
        elif p.startswith(RUST_PREFIX) and p.endswith(".rs"):
            rust.append(p)
        else:
            other.append(p)
    return python, rust, other


def python_result(report_files: dict, path: str) -> FileResult:
    """Branch coverage for one file from a coverage.py JSON report, or lines when it has no branches."""
    entry = report_files.get(path)
    if entry is None:
        return FileResult(path, "missing", None, "not in the coverage report; the run did not see it")
    summary = entry.get("summary")
    if not isinstance(summary, dict):
        raise CheckError(f"the coverage report has no summary for {path}")
    try:
        branches = int(summary["num_branches"])
        covered_branches = int(summary["covered_branches"])
        statements = int(summary["num_statements"])
        covered_lines = int(summary["covered_lines"])
    except (KeyError, TypeError, ValueError) as e:
        raise CheckError(f"the coverage report's summary for {path} is missing a count: {e}") from e
    if branches > 0:
        pct = 100.0 * covered_branches / branches
        return FileResult(path, "branch", pct, f"{covered_branches}/{branches} branches")
    if statements > 0:
        pct = 100.0 * covered_lines / statements
        return FileResult(path, "line", pct, f"{covered_lines}/{statements} lines (no branches)")
    return FileResult(path, "empty", None, "no statements or branches; nothing to cover")


def rust_result(report_files: dict, path: str) -> FileResult:
    """Line coverage for one file from a cargo-llvm-cov JSON export."""
    entry = report_files.get(path)
    if entry is None:
        return FileResult(path, "missing", None, "not in the llvm-cov report; the run did not see it")
    try:
        lines = entry["summary"]["lines"]
        count = int(lines["count"])
        covered = int(lines["covered"])
    except (KeyError, TypeError, ValueError) as e:
        raise CheckError(f"the llvm-cov report is missing line counts for {path}: {e}") from e
    if count > 0:
        return FileResult(path, "line", 100.0 * covered / count, f"{covered}/{count} lines")
    return FileResult(path, "empty", None, "no executable lines; nothing to cover")


def llvm_files(doc: dict) -> dict:
    """Index an llvm-cov export by repo-relative path."""
    try:
        files = doc["data"][0]["files"]
    except (KeyError, IndexError, TypeError) as e:
        raise CheckError(f"the llvm-cov export has no data.files section: {e}") from e
    index = {}
    for f in files:
        name = str(f.get("filename", ""))
        rel = os.path.relpath(name, ROOT) if os.path.isabs(name) else name
        index[Path(rel).as_posix()] = f
    return index


def evaluate(results: list[FileResult], floor: float = FLOOR) -> list[FileResult]:
    """The results that fail: below the floor, or missing from the report."""
    failing = []
    for r in results:
        if r.metric == "missing":
            failing.append(r)
        elif r.percent is not None and r.percent < floor:
            failing.append(r)
    return failing


def load_json(path: Path, what: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
    except OSError as e:
        raise CheckError(f"could not read the {what} at {path}: {e}") from e
    except ValueError as e:
        raise CheckError(f"the {what} at {path} is not valid JSON: {e}") from e
    if not isinstance(doc, dict):
        raise CheckError(f"the {what} at {path} is not a JSON object")
    return doc


def git_changed(base: str, run) -> list[str]:
    """Files added, copied, modified or renamed between base and HEAD, as repo-relative paths."""
    proc = run(["git", "diff", "--name-only", "--diff-filter=ACMR", f"{base}..HEAD"], ROOT)
    if proc.returncode != 0:
        raise CheckError(f"git could not diff against {base!r}: {(proc.stderr or '').strip() or 'no message'}")
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def default_run(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess:
    """Run one command with a deadline. A command that hangs becomes a refusal, not a wait."""
    try:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True,
                              timeout=STEP_TIMEOUT, check=False)
    except subprocess.TimeoutExpired as e:
        raise CheckError(f"{cmd[0]} did not finish within {STEP_TIMEOUT}s: {' '.join(cmd)}") from e
    except OSError as e:
        raise CheckError(f"{cmd[0]} could not be run: {e}") from e


def run_python_coverage(workdir: Path, workers: int, run) -> dict:
    report = workdir / "coverage.json"
    cmd = [sys.executable, "-m", "pytest", "-q", "--cov=senbonzakura", "--cov-branch",
           f"--cov-report=json:{report}", "--cov-report=", "-n", str(workers),
           "-m", "not journey and not slow"]
    proc = run(cmd, ROOT)
    if proc.returncode != 0:
        raise CheckError(f"the test run failed (pytest exit {proc.returncode}), so its coverage is not "
                         f"trusted. Fix the failing tests first. Last lines: "
                         f"{_tail(proc.stdout or proc.stderr)}")
    return load_json(report, "coverage report")


def run_rust_coverage(workdir: Path, run) -> dict:
    if shutil.which("cargo") is None:
        raise CheckError("cargo is not on PATH, so the Rust files cannot be measured here")
    report = workdir / "llvm-cov.json"
    cmd = ["cargo", "llvm-cov", "--manifest-path", RUST_MANIFEST, "--json",
           "--output-path", str(report)]
    proc = run(cmd, ROOT)
    if proc.returncode != 0:
        raise CheckError(f"cargo llvm-cov failed (exit {proc.returncode}). Last lines: "
                         f"{_tail(proc.stderr or proc.stdout)}")
    return load_json(report, "llvm-cov export")


def _tail(text: str | None, lines: int = 6) -> str:
    rows = (text or "").strip().splitlines()
    return " | ".join(rows[-lines:]) if rows else "no output"


def build_table(results: list[FileResult], failing: list[FileResult]) -> str:
    rows = ["status metric   percent   file                                   detail"]
    failing_paths = {r.path for r in failing}
    for r in results:
        pct = "   n/a" if r.percent is None else f"{r.percent:6.2f}%"
        status = "FAIL" if r.path in failing_paths else "ok  "
        rows.append(f"{status} {r.metric:<8} {pct}  {r.path:<38} {r.detail}")
    return "\n".join(rows)


def check(base: str, *, workers: int, run=default_run, workdir: Path) -> tuple[int, str]:
    changed = git_changed(base, run)
    python, rust, other = classify(changed)
    lines = [f"changed-coverage: {len(python)} Python and {len(rust)} Rust measured file(s) "
             f"against {base}; {len(other)} other changed file(s) are outside the measured set."]
    if not python and not rust:
        lines.append("changed-coverage: nothing measured changed, so there is nothing to gate.")
        return 0, "\n".join(lines)

    results: list[FileResult] = []
    if python:
        report = run_python_coverage(workdir, workers, run)
        files = report.get("files")
        if not isinstance(files, dict):
            raise CheckError("the coverage report has no files section")
        results += [python_result(files, p) for p in python]
    if rust:
        index = llvm_files(run_rust_coverage(workdir, run))
        results += [rust_result(index, p) for p in rust]

    failing = evaluate(results, FLOOR)
    lines.append(build_table(results, failing))
    if rust:
        lines.append("note: Rust files are measured by line coverage, not branch coverage.")
    if failing:
        lines.append(f"changed-coverage: {len(failing)} file(s) below {FLOOR:g}% or missing from the "
                     f"report: " + ", ".join(r.path for r in failing))
        return 1, "\n".join(lines)
    lines.append(f"changed-coverage: every measured changed file is at or above {FLOOR:g}%.")
    return 0, "\n".join(lines)


def run_mutation(base: str, budget: int, run) -> int:
    script = ROOT / "tools" / "ci" / "mutation_sample.py"
    proc = run([sys.executable, str(script), "--since", base, "--budget-seconds", str(budget)], ROOT)
    return proc.returncode


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Coverage for the files a change touches: branch for Python, line for Rust.")
    ap.add_argument("--base", default="dev",
                    help="the git ref the change is measured from (default: dev)")
    ap.add_argument("--workers", type=int, default=4,
                    help="pytest workers (default: 4, as in CI; use 2 on a shared machine)")
    ap.add_argument("--mutation-budget", type=int, default=0,
                    help="seconds for a mutation sample of the changed modules; 0 (default) skips it")
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    if a.workers < 1:
        print("changed-coverage: --workers must be at least 1.", file=sys.stderr)
        return 2
    if a.mutation_budget < 0:
        print("changed-coverage: --mutation-budget cannot be negative.", file=sys.stderr)
        return 2
    try:
        with tempfile.TemporaryDirectory(prefix="changed-coverage-") as tmp:
            code, text = check(a.base, workers=a.workers, workdir=Path(tmp), run=default_run)
        print(text)
        if code == 0 and a.mutation_budget > 0:
            mut = run_mutation(a.base, a.mutation_budget, default_run)
            if mut != 0:
                print(f"changed-coverage: the mutation sample exited {mut}; see its output above.",
                      file=sys.stderr)
                return 1
        return code
    except CheckError as e:
        print(f"changed-coverage: {e}. Nothing was decided about coverage.", file=sys.stderr)
        return 2


if __name__ == "__main__":   # pragma: no cover
    sys.exit(main())
