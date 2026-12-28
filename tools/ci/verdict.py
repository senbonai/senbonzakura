#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Run a verification plan and say, in one word, what it verified.

WHY THIS EXISTS

A run that collected no tests exits 5 and looks, to a glance, like a run that passed. A type check
or a compile that succeeded was read as "verified" by an agent that never ran the tests. A coverage
check that could not start printed a warning and went on. Each of these is a check that verified
nothing, and each was reported as done. This runner makes the difference impossible to miss: every
step is classified, and the final line is one of three words.

THE THREE STATES

  VERIFIED         every step ran and passed.
  NOT VERIFIED     a step ran and failed.
  INCONCLUSIVE     a step was skipped, blocked, timed out, collected no tests, reported nothing to
                   check, or only compiled or type checked. Nothing was shown wrong, and nothing was
                   shown right.

A failure outranks an inconclusive step: if one step failed, the answer is NOT VERIFIED whatever the
others did. A plan with no steps is INCONCLUSIVE, because nothing ran.

EXIT CODES

  0  VERIFIED
  1  NOT VERIFIED
  3  INCONCLUSIVE (including a plan that could not be read, which means nothing ran)

USAGE

  tools/ci/verdict.py --plan plan.json
  tools/ci/verdict.py --changed-coverage dev
  tools/ci/verdict.py --plan plan.json --changed-coverage dev --log-dir DIR

A plan is a JSON list of steps. Each step has a `label` and an `argv` (a list, never a shell string),
and may set `timeout` (seconds, default 3600), `compile_only` (true when the step only compiles or
type checks), `inconclusive_codes` (exit codes that mean "could not decide"), `empty_markers` (text
in the output that means "nothing was checked") and `failed_markers` (text that means "a test failed",
even under an exit code the step otherwise calls inconclusive). Unknown keys are refused.

The full output of every step is written to a log file in the log folder, and the verdict prints the
path, so a reader can see exactly what ran.

WHAT THE PYTEST RULE IS

Any argv that runs pytest is read for "collected no tests": exit 5, "no tests ran", or "collected 0
items". Each of those is INCONCLUSIVE, whatever the step's own codes say.

THE COVERAGE STEP

`--changed-coverage BASE` adds tools/ci/changed_coverage.py, the 90% rule for the files a change
touches. Its exit 2 means it could not measure (missing data, a blocked tool), which is INCONCLUSIVE.
Its exit 1 means a measured file is below the floor, which is NOT VERIFIED. A run with no measured
files changed reports nothing to gate, which is INCONCLUSIVE, not a pass.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

VERIFIED = "VERIFIED"
NOT_VERIFIED = "NOT VERIFIED"
INCONCLUSIVE = "INCONCLUSIVE"
EXIT_CODES = {VERIFIED: 0, NOT_VERIFIED: 1, INCONCLUSIVE: 3}

PASS = "pass"  # noqa: S105 - a verdict word, not a credential
FAIL = "fail"
UNDECIDED = "inconclusive"

#: The longest any step may run. Every wait has a timeout.
DEFAULT_TIMEOUT = 3600

#: pytest's exit code for "no tests were collected".
PYTEST_NO_TESTS_EXIT = 5
PYTEST_NO_TESTS_MARKERS = ("no tests ran", "collected 0 items")

COVERAGE_SCRIPT = ROOT / "tools" / "ci" / "changed_coverage.py"
COVERAGE_FAILED_MARKERS = ("the test run failed", "cargo llvm-cov failed")
COVERAGE_EMPTY_MARKERS = ("nothing measured changed",)
COVERAGE_COULD_NOT_RUN = 2

PLAN_KEYS = {"label", "argv", "timeout", "compile_only", "inconclusive_codes",
             "empty_markers", "failed_markers"}


class PlanError(ValueError):
    """The plan could not be read, so no step ran. The reason names the file and the entry."""


class VerdictError(RuntimeError):
    """The run could not write its own record, so its result cannot be trusted. Nothing was decided."""


@dataclass(frozen=True)
class Step:
    label: str
    argv: tuple[str, ...]
    timeout: int = DEFAULT_TIMEOUT
    compile_only: bool = False
    inconclusive_codes: frozenset[int] = frozenset()
    empty_markers: tuple[str, ...] = ()
    failed_markers: tuple[str, ...] = ()


@dataclass(frozen=True)
class Run:
    """What happened when a step ran. `error` is set when it could not start or did not finish."""

    returncode: int | None
    output: str
    error: str = ""


@dataclass(frozen=True)
class Outcome:
    state: str
    reason: str


def is_pytest(argv: tuple[str, ...]) -> bool:
    return "pytest" in argv or any(a.endswith("/pytest") for a in argv)


def classify(step: Step, run: Run) -> Outcome:
    """Decide one step's state from what it did. The order is the rule: a failure is named before
    any excuse for it, and a step that collected nothing is never a pass.
    """
    if run.error:
        return Outcome(UNDECIDED, f"blocked: {run.error}")
    rc = run.returncode
    if rc is None:
        return Outcome(UNDECIDED, "blocked: the step reported no exit code")
    if rc != 0 and any(m in run.output for m in step.failed_markers):
        return Outcome(FAIL, f"exit {rc}, and the output says a check failed")
    if rc in step.inconclusive_codes:
        return Outcome(UNDECIDED, f"exit {rc} means the step could not decide")
    if is_pytest(step.argv):
        if rc == PYTEST_NO_TESTS_EXIT:
            return Outcome(UNDECIDED, "collected no tests (pytest exit 5)")
        for marker in PYTEST_NO_TESTS_MARKERS:
            if marker in run.output:
                return Outcome(UNDECIDED, f"collected no tests ({marker!r} in the output)")
    for marker in step.empty_markers:
        if marker in run.output:
            return Outcome(UNDECIDED, f"nothing was checked ({marker!r} in the output)")
    if rc != 0:
        return Outcome(FAIL, f"exit {rc}")
    if step.compile_only:
        return Outcome(UNDECIDED, "only compiled or type checked; nothing was run")
    return Outcome(PASS, "exit 0")


def combine(states: list[str]) -> str:
    """One word for the whole run. An empty run verified nothing."""
    if not states:
        return INCONCLUSIVE
    if FAIL in states:
        return NOT_VERIFIED
    if UNDECIDED in states:
        return INCONCLUSIVE
    return VERIFIED


def default_run(argv: tuple[str, ...], timeout: int) -> Run:
    """Run one step with a deadline. A step that hangs or cannot start becomes a reason, not a wait."""
    try:
        proc = subprocess.run(list(argv), cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return Run(None, "", f"did not finish within {timeout}s and was stopped")
    except OSError as e:
        return Run(None, "", f"could not start {argv[0]}: {e}")
    return Run(proc.returncode, proc.stdout or "")


def slug(label: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "-", label).strip("-")[:60]
    return cleaned or "step"


def write_log(log_dir: Path, index: int, step: Step, run: Run) -> Path:
    path = log_dir / f"{index:02d}-{slug(step.label)}.log"
    body = (f"step: {step.label}\ncommand: {' '.join(step.argv)}\n"
            f"exit: {run.returncode}\nerror: {run.error or 'none'}\n----\n{run.output}")
    try:
        path.write_text(body, encoding="utf-8")
    except OSError as e:
        raise VerdictError(f"could not write the log for {step.label!r} at {path}: {e}") from e
    return path


def execute(steps: list[Step], log_dir: Path, runner=default_run) -> tuple[str, list[str]]:
    """Run every step in order, log each one, and return the verdict word with a line per step."""
    lines, states = [], []
    for index, step in enumerate(steps, 1):
        run = runner(step.argv, step.timeout)
        outcome = classify(step, run)
        log = write_log(log_dir, index, step, run)
        tag = {PASS: "PASS", FAIL: "FAIL", UNDECIDED: "INCONCLUSIVE"}[outcome.state]
        lines.append(f"verdict: [{tag}] {step.label}: {outcome.reason} (log: {log})")
        states.append(outcome.state)
    return combine(states), lines


def _step_from(entry: object, path: Path, index: int) -> Step:
    where = f"step {index} in {path}"
    if not isinstance(entry, dict):
        raise PlanError(f"{where} is not a JSON object")
    unknown = sorted(set(entry) - PLAN_KEYS)
    if unknown:
        raise PlanError(f"{where} has keys this runner does not know: {', '.join(unknown)}")
    label = entry.get("label")
    if not isinstance(label, str) or not label.strip():
        raise PlanError(f"{where} has no label")
    argv = entry.get("argv")
    if not isinstance(argv, list) or not argv or not all(isinstance(a, str) and a for a in argv):
        raise PlanError(f"{label!r} in {path} needs argv, a non-empty list of strings")
    timeout = entry.get("timeout", DEFAULT_TIMEOUT)
    if not isinstance(timeout, int) or isinstance(timeout, bool) or timeout < 1:
        raise PlanError(f"{label!r} in {path} has a timeout that is not a whole number of seconds")
    compile_only = entry.get("compile_only", False)
    if not isinstance(compile_only, bool):
        raise PlanError(f"{label!r} in {path} has compile_only that is not true or false")
    codes = entry.get("inconclusive_codes", [])
    if not isinstance(codes, list) or not all(isinstance(c, int) and not isinstance(c, bool) for c in codes):
        raise PlanError(f"{label!r} in {path} has inconclusive_codes that is not a list of integers")
    markers = entry.get("empty_markers", [])
    failed = entry.get("failed_markers", [])
    for key, value in (("empty_markers", markers), ("failed_markers", failed)):
        if not isinstance(value, list) or not all(isinstance(m, str) and m for m in value):
            raise PlanError(f"{label!r} in {path} has {key} that is not a list of non-empty strings")
    return Step(label=label, argv=tuple(argv), timeout=timeout, compile_only=compile_only,
                inconclusive_codes=frozenset(codes), empty_markers=tuple(markers),
                failed_markers=tuple(failed))


def load_plan(path: Path) -> list[Step]:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except OSError as e:
        raise PlanError(f"could not read the plan at {path}: {e}") from e
    except ValueError as e:
        raise PlanError(f"the plan at {path} is not valid JSON: {e}") from e
    if not isinstance(doc, list) or not doc:
        raise PlanError(f"the plan at {path} must be a non-empty JSON list of steps")
    return [_step_from(entry, path, i) for i, entry in enumerate(doc)]


def changed_coverage_step(base: str) -> Step:
    return Step(label=f"changed coverage against {base}",
                argv=(sys.executable, str(COVERAGE_SCRIPT), "--base", base),
                inconclusive_codes=frozenset({COVERAGE_COULD_NOT_RUN}),
                empty_markers=COVERAGE_EMPTY_MARKERS,
                failed_markers=COVERAGE_FAILED_MARKERS)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Run a verification plan and print one verdict word.")
    ap.add_argument("--plan", help="a JSON list of steps to run, in order")
    ap.add_argument("--changed-coverage", metavar="BASE",
                    help="add the 90%% changed-file coverage step, measured from BASE")
    ap.add_argument("--log-dir",
                    help="where each step's full output is kept (default: a new temporary folder)")
    return ap


def main(argv: list[str] | None = None, runner=default_run) -> int:
    a = build_parser().parse_args(argv)
    log_dir = Path(a.log_dir) if a.log_dir else Path(tempfile.mkdtemp(prefix="verdict-"))
    try:
        steps: list[Step] = []
        if a.plan:
            steps += load_plan(Path(a.plan))
        if a.changed_coverage:
            steps.append(changed_coverage_step(a.changed_coverage))
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise VerdictError(f"could not create the log folder {log_dir}: {e}") from e
        if not steps:
            state, lines = INCONCLUSIVE, ["verdict: no steps were given, so nothing ran"]
        else:
            state, lines = execute(steps, log_dir, runner)
    except (PlanError, VerdictError) as e:
        state, lines = INCONCLUSIVE, [f"verdict: {e}"]
    for line in lines:
        print(line)
    print(f"verdict: logs are in {log_dir}")
    print(state)
    return EXIT_CODES[state]


if __name__ == "__main__":   # pragma: no cover
    sys.exit(main())
