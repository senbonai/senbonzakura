# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The verification runner must say INCONCLUSIVE for anything that verified nothing, and never PASS it.

WHAT THESE GUARD HARDEST. A pytest run that collected no tests is exit 5 and must never read as a
pass. A step that only compiled or type checked must never read as verified. A coverage check that
could not measure must never read as covered. A failure must outrank every inconclusive step. Each
state has a planted case, and the real subprocess cases run a real interpreter and a real pytest.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "ci"))

import verdict as vd  # noqa: E402

PY = sys.executable


def step(**kw) -> vd.Step:
    base = dict(label="planted", argv=("tool", "--check"))
    base.update(kw)
    return vd.Step(**base)


def ran(rc: int | None, output: str = "", error: str = "") -> vd.Run:
    return vd.Run(rc, output, error)


# ── classify: one planted case per state, and every branch of the rule ────────────────────────────

@pytest.mark.parametrize(("st", "run", "want"), [
    (step(), ran(0, "all good"), vd.PASS),
    (step(), ran(1, "assert failed"), vd.FAIL),
    (step(), ran(None, "", "could not start tool: missing"), vd.UNDECIDED),
    (step(), ran(None, "", "did not finish within 5s and was stopped"), vd.UNDECIDED),
])
def test_a_plain_step_passes_fails_or_is_blocked(st, run, want):
    assert vd.classify(st, run).state == want


def test_a_run_with_no_exit_code_and_no_error_is_blocked_not_passed():
    out = vd.classify(step(), ran(None))
    assert out.state == vd.UNDECIDED
    assert "no exit code" in out.reason


def test_a_blocked_step_says_why():
    assert vd.classify(step(), ran(None, "", "could not start tool: nope")).reason == \
        "blocked: could not start tool: nope"


def test_pytest_exit_five_is_inconclusive_never_a_pass():
    st = step(argv=(PY, "-m", "pytest", "-q"))
    out = vd.classify(st, ran(5, "no tests ran in 0.01s"))
    assert out.state == vd.UNDECIDED
    assert "exit 5" in out.reason


@pytest.mark.parametrize("text", ["no tests ran in 0.00s", "collected 0 items"])
def test_pytest_reporting_no_tests_is_inconclusive_even_at_exit_zero(text):
    st = step(argv=("uv", "run", "pytest", "tests/x.py"))
    out = vd.classify(st, ran(0, text))
    assert out.state == vd.UNDECIDED
    assert "collected no tests" in out.reason


def test_a_pytest_path_ending_in_slash_pytest_is_still_read_as_pytest():
    st = step(argv=("/opt/venv/bin/pytest", "-q"))
    assert vd.classify(st, ran(5)).state == vd.UNDECIDED


def test_pytest_that_ran_tests_and_passed_is_a_pass():
    st = step(argv=(PY, "-m", "pytest", "-q"))
    assert vd.classify(st, ran(0, "3 passed in 0.10s")).state == vd.PASS


def test_a_non_pytest_exit_five_is_just_a_failure():
    assert vd.classify(step(argv=("tool",)), ran(5)).state == vd.FAIL


def test_a_failed_marker_under_a_nonzero_exit_is_a_failure_even_if_the_code_is_inconclusive():
    st = step(inconclusive_codes=frozenset({2}), failed_markers=("the test run failed",))
    out = vd.classify(st, ran(2, "the test run failed (pytest exit 1)"))
    assert out.state == vd.FAIL


def test_a_failed_marker_under_exit_zero_does_not_fail_the_step():
    st = step(failed_markers=("the test run failed",))
    assert vd.classify(st, ran(0, "the test run failed")).state == vd.PASS


def test_an_inconclusive_code_is_inconclusive():
    st = step(inconclusive_codes=frozenset({2}))
    out = vd.classify(st, ran(2, "git could not diff"))
    assert out.state == vd.UNDECIDED
    assert "exit 2" in out.reason


def test_an_empty_marker_is_inconclusive_even_at_exit_zero():
    st = step(empty_markers=("nothing measured changed",))
    out = vd.classify(st, ran(0, "nothing measured changed, so there is nothing to gate."))
    assert out.state == vd.UNDECIDED
    assert "nothing was checked" in out.reason


def test_a_compile_only_step_that_passes_is_still_inconclusive():
    st = step(argv=("cargo", "check"), compile_only=True)
    out = vd.classify(st, ran(0, "Finished"))
    assert out.state == vd.UNDECIDED
    assert "only compiled" in out.reason


def test_a_compile_only_step_that_fails_is_a_failure():
    st = step(argv=("cargo", "check"), compile_only=True)
    assert vd.classify(st, ran(101, "error[E0425]")).state == vd.FAIL


# ── combine: failure outranks everything, an empty run verified nothing ───────────────────────────

@pytest.mark.parametrize(("states", "want"), [
    ([], vd.INCONCLUSIVE),
    ([vd.PASS], vd.VERIFIED),
    ([vd.PASS, vd.UNDECIDED], vd.INCONCLUSIVE),
    ([vd.UNDECIDED, vd.FAIL], vd.NOT_VERIFIED),
    ([vd.PASS, vd.FAIL, vd.PASS], vd.NOT_VERIFIED),
])
def test_the_whole_run_takes_one_word(states, want):
    assert vd.combine(states) == want


def test_the_exit_codes_are_zero_one_and_three():
    assert vd.EXIT_CODES == {vd.VERIFIED: 0, vd.NOT_VERIFIED: 1, vd.INCONCLUSIVE: 3}


# ── default_run: real processes, a real timeout, a real missing binary ────────────────────────────

def test_default_run_captures_a_real_pass():
    run = vd.default_run((PY, "-c", "print('hello')"), 60)
    assert run.returncode == 0 and "hello" in run.output and run.error == ""


def test_default_run_reports_a_real_failure_code():
    assert vd.default_run((PY, "-c", "import sys; sys.exit(4)"), 60).returncode == 4


def test_default_run_stops_a_hung_step_and_says_so():
    run = vd.default_run((PY, "-c", "import time; time.sleep(30)"), 1)
    assert run.returncode is None
    assert "did not finish within 1s" in run.error


def test_default_run_names_a_binary_that_does_not_exist():
    run = vd.default_run(("/nonexistent/senbonzakura-verdict-probe",), 60)
    assert run.returncode is None
    assert "could not start /nonexistent/senbonzakura-verdict-probe" in run.error


# ── slug and logs ─────────────────────────────────────────────────────────────────────────────────

def test_slug_keeps_words_and_drops_punctuation():
    assert vd.slug("changed coverage against dev!") == "changed-coverage-against-dev"


def test_slug_of_nothing_is_step():
    assert vd.slug("!!!") == "step"


def test_slug_is_capped_at_sixty_characters():
    assert len(vd.slug("a" * 200)) == 60


def test_write_log_keeps_the_full_output(tmp_path):
    path = vd.write_log(tmp_path, 3, step(label="unit run"), ran(1, "line one\nline two"))
    text = path.read_text(encoding="utf-8")
    assert path.name == "03-unit-run.log"
    assert "exit: 1" in text and "line one\nline two" in text


def test_write_log_refuses_a_folder_that_does_not_exist(tmp_path):
    missing = tmp_path / "absent"
    with pytest.raises(vd.VerdictError, match="could not write the log"):
        vd.write_log(missing, 1, step(), ran(0))


# ── plan loading: every refusal names the file, and an unknown key is refused ─────────────────────

def write_plan(tmp_path: Path, doc) -> Path:
    path = tmp_path / "plan.json"
    path.write_text(doc if isinstance(doc, str) else json.dumps(doc), encoding="utf-8")
    return path


def test_a_valid_plan_loads_every_field(tmp_path):
    plan = write_plan(tmp_path, [{
        "label": "unit", "argv": [PY, "-c", "pass"], "timeout": 9, "compile_only": False,
        "inconclusive_codes": [2], "empty_markers": ["nothing"], "failed_markers": ["boom"],
    }])
    (loaded,) = vd.load_plan(plan)
    assert loaded == vd.Step(label="unit", argv=(PY, "-c", "pass"), timeout=9, compile_only=False,
                             inconclusive_codes=frozenset({2}), empty_markers=("nothing",),
                             failed_markers=("boom",))


def test_a_minimal_plan_takes_the_defaults(tmp_path):
    (loaded,) = vd.load_plan(write_plan(tmp_path, [{"label": "x", "argv": ["tool"]}]))
    assert loaded.timeout == vd.DEFAULT_TIMEOUT
    assert loaded.compile_only is False and loaded.inconclusive_codes == frozenset()


@pytest.mark.parametrize(("doc", "why"), [
    ("not json", "not valid JSON"),
    ({"label": "x"}, "must be a non-empty JSON list"),
    ([], "must be a non-empty JSON list"),
    (["just a string"], "is not a JSON object"),
    ([{"argv": ["t"]}], "has no label"),
    ([{"label": "  ", "argv": ["t"]}], "has no label"),
    ([{"label": "x"}], "needs argv"),
    ([{"label": "x", "argv": []}], "needs argv"),
    ([{"label": "x", "argv": "tool --check"}], "needs argv"),
    ([{"label": "x", "argv": ["t", ""]}], "needs argv"),
    ([{"label": "x", "argv": ["t"], "timeout": 0}], "timeout"),
    ([{"label": "x", "argv": ["t"], "timeout": True}], "timeout"),
    ([{"label": "x", "argv": ["t"], "timeout": "9"}], "timeout"),
    ([{"label": "x", "argv": ["t"], "compile_only": "yes"}], "compile_only"),
    ([{"label": "x", "argv": ["t"], "inconclusive_codes": [True]}], "inconclusive_codes"),
    ([{"label": "x", "argv": ["t"], "inconclusive_codes": "2"}], "inconclusive_codes"),
    ([{"label": "x", "argv": ["t"], "empty_markers": [""]}], "empty_markers"),
    ([{"label": "x", "argv": ["t"], "failed_markers": "boom"}], "failed_markers"),
    ([{"label": "x", "argv": ["t"], "colour": "red"}], "keys this runner does not know: colour"),
])
def test_a_bad_plan_is_refused_with_the_reason(tmp_path, doc, why):
    with pytest.raises(vd.PlanError, match=why):
        vd.load_plan(write_plan(tmp_path, doc))


def test_a_plan_that_is_not_there_is_refused(tmp_path):
    with pytest.raises(vd.PlanError, match="could not read the plan"):
        vd.load_plan(tmp_path / "missing.json")


# ── the coverage step is the dormant 90% gate, wired in ───────────────────────────────────────────

def test_the_changed_coverage_step_runs_the_coverage_script_from_the_base():
    st = vd.changed_coverage_step("dev")
    assert st.argv == (sys.executable, str(vd.COVERAGE_SCRIPT), "--base", "dev")
    assert vd.COVERAGE_SCRIPT.is_file()
    assert 2 in st.inconclusive_codes
    assert "the test run failed" in st.failed_markers


def test_the_coverage_step_is_inconclusive_when_it_could_not_measure():
    st = vd.changed_coverage_step("dev")
    out = vd.classify(st, ran(2, "changed-coverage: git could not diff against 'dev'"))
    assert out.state == vd.UNDECIDED


def test_the_coverage_step_fails_when_a_measured_file_is_below_the_floor():
    st = vd.changed_coverage_step("dev")
    assert vd.classify(st, ran(1, "FAIL line src/x.py")).state == vd.FAIL


def test_the_coverage_step_is_inconclusive_when_nothing_measured_changed():
    st = vd.changed_coverage_step("dev")
    out = vd.classify(st, ran(0, "changed-coverage: nothing measured changed, so there is nothing to gate."))
    assert out.state == vd.UNDECIDED


def test_the_coverage_step_passes_when_every_measured_file_meets_the_floor():
    st = vd.changed_coverage_step("dev")
    out = vd.classify(st, ran(0, "changed-coverage: every measured changed file is at or above 90%."))
    assert out.state == vd.PASS


# ── execute: every step is logged, and the word is the combination ────────────────────────────────

def test_execute_logs_each_step_and_combines_the_states(tmp_path):
    runs = iter([ran(0, "ok"), ran(5, "no tests ran")])
    steps = [step(label="first"), step(label="second", argv=(PY, "-m", "pytest", "-q"))]
    word, lines = vd.execute(steps, tmp_path, runner=lambda argv, timeout: next(runs))
    assert word == vd.INCONCLUSIVE
    assert lines[0].startswith("verdict: [PASS] first: exit 0")
    assert lines[1].startswith("verdict: [INCONCLUSIVE] second: collected no tests")
    assert (tmp_path / "01-first.log").is_file() and (tmp_path / "02-second.log").is_file()


def test_execute_reports_a_failure_as_not_verified(tmp_path):
    word, lines = vd.execute([step(label="bad")], tmp_path, runner=lambda a, t: ran(1, "boom"))
    assert word == vd.NOT_VERIFIED
    assert lines[0].startswith("verdict: [FAIL] bad: exit 1")


def test_execute_stops_with_an_error_when_a_log_cannot_be_written(tmp_path):
    with pytest.raises(vd.VerdictError, match="could not write the log"):
        vd.execute([step()], tmp_path / "absent", runner=lambda a, t: ran(0))


# ── main: the last line is exactly one word, and the exit code matches it ─────────────────────────

def last_line(capsys) -> str:
    return capsys.readouterr().out.rstrip("\n").splitlines()[-1]


def test_main_with_no_steps_is_inconclusive_because_nothing_ran(tmp_path, capsys):
    code = vd.main(["--log-dir", str(tmp_path)])
    assert code == 3
    assert last_line(capsys) == "INCONCLUSIVE"


def test_main_with_a_passing_plan_is_verified_and_exits_zero(tmp_path, capsys):
    plan = write_plan(tmp_path, [{"label": "ok", "argv": [PY, "-c", "print(1)"]}])
    code = vd.main(["--plan", str(plan), "--log-dir", str(tmp_path / "logs")])
    out = capsys.readouterr().out
    assert code == 0
    assert out.rstrip("\n").splitlines()[-1] == "VERIFIED"
    assert "[PASS] ok: exit 0" in out


def test_main_with_a_failing_plan_is_not_verified_and_exits_one(tmp_path, capsys):
    plan = write_plan(tmp_path, [{"label": "bad", "argv": [PY, "-c", "import sys; sys.exit(7)"]}])
    assert vd.main(["--plan", str(plan), "--log-dir", str(tmp_path / "logs")]) == 1
    assert last_line(capsys) == "NOT VERIFIED"


def test_main_with_a_real_pytest_that_collects_nothing_is_inconclusive(tmp_path, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()
    plan = write_plan(tmp_path, [{"label": "no tests", "argv": [PY, "-m", "pytest", "-q", str(empty)]}])
    code = vd.main(["--plan", str(plan), "--log-dir", str(tmp_path / "logs")])
    out = capsys.readouterr().out
    assert code == 3
    assert "[INCONCLUSIVE] no tests" in out
    assert out.rstrip("\n").splitlines()[-1] == "INCONCLUSIVE"


def test_main_with_a_real_hung_step_is_inconclusive(tmp_path, capsys):
    plan = write_plan(tmp_path, [{"label": "hang", "argv": [PY, "-c", "import time; time.sleep(30)"],
                                  "timeout": 1}])
    assert vd.main(["--plan", str(plan), "--log-dir", str(tmp_path / "logs")]) == 3
    assert last_line(capsys) == "INCONCLUSIVE"


def test_main_with_a_compile_only_step_is_inconclusive(tmp_path, capsys):
    plan = write_plan(tmp_path, [{"label": "check", "argv": [PY, "-c", "pass"], "compile_only": True}])
    assert vd.main(["--plan", str(plan), "--log-dir", str(tmp_path / "logs")]) == 3
    assert last_line(capsys) == "INCONCLUSIVE"


def test_main_with_an_unreadable_plan_says_why_and_is_inconclusive(tmp_path, capsys):
    code = vd.main(["--plan", str(tmp_path / "missing.json"), "--log-dir", str(tmp_path / "logs")])
    out = capsys.readouterr().out
    assert code == 3
    assert "could not read the plan" in out
    assert out.rstrip("\n").splitlines()[-1] == "INCONCLUSIVE"


def test_main_refuses_a_log_folder_it_cannot_create(tmp_path, capsys):
    blocker = tmp_path / "file"
    blocker.write_text("not a folder", encoding="utf-8")
    code = vd.main(["--log-dir", str(blocker / "logs")])
    out = capsys.readouterr().out
    assert code == 3
    assert "could not create the log folder" in out
    assert out.rstrip("\n").splitlines()[-1] == "INCONCLUSIVE"


def test_main_defaults_the_log_folder_to_a_new_temporary_one(capsys):
    code = vd.main([], runner=lambda a, t: ran(0))
    out = capsys.readouterr().out
    assert code == 3
    assert "verdict: logs are in " in out


def test_main_runs_the_changed_coverage_step_it_is_given(tmp_path, capsys):
    seen = []

    def fake(argv, timeout):
        seen.append(argv)
        return ran(2, "changed-coverage: git could not diff against 'dev'")

    code = vd.main(["--changed-coverage", "dev", "--log-dir", str(tmp_path)], runner=fake)
    out = capsys.readouterr().out
    assert code == 3
    assert seen and seen[0][1].endswith("changed_coverage.py") and seen[0][-1] == "dev"
    assert "[INCONCLUSIVE] changed coverage against dev" in out
    assert out.rstrip("\n").splitlines()[-1] == "INCONCLUSIVE"


def test_main_takes_the_plan_and_the_coverage_step_together(tmp_path, capsys):
    plan = write_plan(tmp_path, [{"label": "ok", "argv": ["tool"]}])
    calls = []

    def fake(argv, timeout):
        calls.append(argv[0])
        return ran(0, "ok")

    code = vd.main(["--plan", str(plan), "--changed-coverage", "dev", "--log-dir", str(tmp_path / "l")],
                   runner=fake)
    assert calls == ["tool", sys.executable]
    assert code == 0
    assert last_line(capsys) == "VERIFIED"


def test_main_counts_two_passing_steps_as_verified(tmp_path, capsys):
    plan = write_plan(tmp_path, [{"label": "a", "argv": ["tool"]}, {"label": "b", "argv": ["tool"]}])
    assert vd.main(["--plan", str(plan), "--log-dir", str(tmp_path / "l")],
                   runner=lambda a, t: ran(0, "ok")) == 0
    assert last_line(capsys) == "VERIFIED"


def test_main_judges_a_failure_above_an_inconclusive_step(tmp_path, capsys):
    plan = write_plan(tmp_path, [{"label": "a", "argv": ["tool"], "compile_only": True},
                                 {"label": "b", "argv": ["tool"]}])
    results = iter([ran(0, "built"), ran(3, "assertion")])
    assert vd.main(["--plan", str(plan), "--log-dir", str(tmp_path / "l")],
                   runner=lambda a, t: next(results)) == 1
    assert last_line(capsys) == "NOT VERIFIED"
