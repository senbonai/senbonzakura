# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Lint and the tests run in separate jobs, and every job in the CI workflow has a timeout.

WHAT PROMPTED IT, 2026-12-28

Ruff ran as a step inside every test row. A lint finding stopped those rows before pytest started,
so the failing run showed no test result at all, and a test failure could not show a lint result
either. The lint job was split out on 2026-12-27 (commit 0fa021df), but nothing stopped the two
sharing a job again.

SO THIS READS THE PARSED WORKFLOW, as the gates test does. A step counts as lint when its command
invokes ruff or its name says lint, and as a test step when its command invokes pytest. A job with
both fails. Every job must also declare a timeout, because a job with none runs for the platform's
six hours before anyone is told it hung.
"""
from __future__ import annotations

import pathlib
import re

import pytest

yaml = pytest.importorskip("yaml", reason="PyYAML is needed to read the workflow as data")

ROOT = pathlib.Path(__file__).resolve().parents[1]
CI = ROOT / ".github" / "workflows" / "ci.yml"

LINT_COMMAND = re.compile(r"\bruff\b")
TEST_COMMAND = re.compile(r"\bpytest\b")


def _runs_lint(step):
    """A step is lint if it invokes ruff or is named as lint. Either alone is enough."""
    return bool(LINT_COMMAND.search(str(step.get("run") or ""))) or "lint" in str(step.get("name") or "").lower()


def _runs_tests(step):
    return bool(TEST_COMMAND.search(str(step.get("run") or "")))


def _shared_jobs(jobs):
    """Names of jobs that run lint and the tests in one job, which is the shape that hides results."""
    shared = []
    for name, job in jobs.items():
        steps = job.get("steps") or []
        if any(_runs_lint(s) for s in steps) and any(_runs_tests(s) for s in steps):
            shared.append(name)
    return sorted(shared)


def _jobs_without_timeout(jobs):
    """Names of jobs that do not declare a positive whole number of minutes."""
    return sorted(
        name for name, job in jobs.items()
        if not isinstance(job.get("timeout-minutes"), int) or job["timeout-minutes"] <= 0
    )


@pytest.fixture(scope="module")
def workflow():
    if not CI.is_file():
        pytest.fail(f"{CI} is missing, so nothing about its jobs can be checked")
    return yaml.safe_load(CI.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def jobs(workflow):
    parsed = (workflow or {}).get("jobs") or {}
    assert parsed, f"no jobs parsed out of {CI.name}; the assertions below would be vacuous"
    return parsed


def test_lint_and_the_tests_do_not_share_a_job(jobs):
    assert _shared_jobs(jobs) == [], (
        "these jobs run lint and the tests together, so a lint failure hides the test result "
        f"and the reverse: {_shared_jobs(jobs)}"
    )


def test_the_tests_are_really_in_jobs_this_check_can_see(jobs):
    """Without this, the sharing check above passes on a workflow whose test step was renamed."""
    running_tests = [n for n, j in jobs.items() if any(_runs_tests(s) for s in (j.get("steps") or []))]
    assert running_tests, "no job runs pytest, so the separation check above is checking nothing"


def test_lint_is_its_own_job_that_runs_ruff(jobs):
    lint_jobs = [n for n, j in jobs.items() if any(_runs_lint(s) for s in (j.get("steps") or []))]
    assert lint_jobs, "no job runs ruff, so lint is not checked at all"
    for name in lint_jobs:
        assert not any(_runs_tests(s) for s in jobs[name].get("steps") or []), name


def test_lint_runs_on_every_push_and_pull_request(workflow, jobs):
    """A lint job gated to one event, or allowed to fail, would let a finding through unseen."""
    triggers = workflow.get("on", workflow.get(True)) or {}
    assert "push" in triggers and "pull_request" in triggers, f"triggers are {sorted(triggers)}"
    lint_jobs = [n for n, j in jobs.items() if any(_runs_lint(s) for s in (j.get("steps") or []))]
    for name in lint_jobs:
        job = jobs[name]
        assert not job.get("if"), f"lint job {name} is gated by a condition: {job['if']}"
        assert not job.get("continue-on-error"), f"lint job {name} is allowed to fail silently"


def test_every_job_declares_a_timeout(jobs):
    assert _jobs_without_timeout(jobs) == [], (
        f"these jobs have no timeout-minutes, so a hang runs to the platform limit: {_jobs_without_timeout(jobs)}"
    )


def test_a_job_that_runs_lint_and_tests_is_caught():
    """The sharing check must fail on the shape it exists to stop, or the real test proves nothing."""
    shared = {"both": {"steps": [
        {"name": "Lint", "run": "ruff check src/"},
        {"name": "Test", "run": "pytest -n 4"},
    ]}}
    assert _shared_jobs(shared) == ["both"]


def test_a_lint_step_named_only_by_its_name_is_caught():
    shared = {"both": {"steps": [
        {"name": "Lint the tree", "run": "make check"},
        {"name": "Test", "run": "pytest -q"},
    ]}}
    assert _shared_jobs(shared) == ["both"]


def test_separate_lint_and_test_jobs_are_not_caught():
    separate = {
        "lint": {"steps": [{"name": "Lint", "run": "ruff check src/"}]},
        "test": {"steps": [{"name": "Test", "run": "pytest -n 4"}]},
    }
    assert _shared_jobs(separate) == []


def test_a_job_with_only_a_step_that_mentions_neither_is_not_caught():
    assert _shared_jobs({"other": {"steps": [{"name": "Build", "run": "make"}]}}) == []


def test_a_job_with_no_steps_is_not_caught():
    assert _shared_jobs({"empty": {}}) == []


def test_a_missing_or_nonpositive_timeout_is_caught():
    jobs = {
        "none": {"steps": []},
        "zero": {"timeout-minutes": 0},
        "text": {"timeout-minutes": "ten"},
        "fine": {"timeout-minutes": 5},
    }
    assert _jobs_without_timeout(jobs) == ["none", "text", "zero"]
