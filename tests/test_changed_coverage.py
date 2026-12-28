# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The changed-file coverage gate must fail loudly and must never call a file covered by mistake.

WHAT THESE GUARD HARDEST. A file the run did not see is a failure, not a pass, because a missing
file is what an unmeasured change looks like. A test run that failed is refused before its coverage
is read, because coverage from a failing run is not evidence. Every command runs with a deadline.
The runner is injected, so these tests never start a real pytest or cargo.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "ci"))

import changed_coverage as cc  # noqa: E402


def proc(rc=0, out="", err=""):
    return subprocess.CompletedProcess(args=[], returncode=rc, stdout=out, stderr=err)


def py_entry(branches, covered_branches, statements=10, covered_lines=10):
    return {"summary": {"num_branches": branches, "covered_branches": covered_branches,
                        "num_statements": statements, "covered_lines": covered_lines}}


# ---- classify -----------------------------------------------------------------------------------

def test_classify_splits_python_rust_and_other_and_dedupes():
    py, rs, other = cc.classify([
        "src/senbonzakura/a.py", "src/senbonzakura/a.py", "rust/crates/x/src/lib.rs",
        "tests/test_a.py", "tools/ci/x.py", "src/senbonzakura/data.json",
    ])
    assert py == ["src/senbonzakura/a.py"]
    assert rs == ["rust/crates/x/src/lib.rs"]
    assert other == ["src/senbonzakura/data.json", "tests/test_a.py", "tools/ci/x.py"]


def test_classify_empty_input_measures_nothing():
    assert cc.classify([]) == ([], [], [])


# ---- python_result ------------------------------------------------------------------------------

def test_python_branch_metric_is_branches_taken_over_branches_that_exist():
    r = cc.python_result({"src/senbonzakura/a.py": py_entry(4, 3)}, "src/senbonzakura/a.py")
    assert r.metric == "branch" and r.percent == pytest.approx(75.0)
    assert r.detail == "3/4 branches"


def test_python_file_without_branches_falls_back_to_lines():
    r = cc.python_result({"src/senbonzakura/a.py": py_entry(0, 0, 8, 6)}, "src/senbonzakura/a.py")
    assert r.metric == "line" and r.percent == pytest.approx(75.0)
    assert "no branches" in r.detail


def test_python_file_with_nothing_to_cover_is_empty_not_a_failure():
    r = cc.python_result({"src/senbonzakura/a.py": py_entry(0, 0, 0, 0)}, "src/senbonzakura/a.py")
    assert r.metric == "empty" and r.percent is None


def test_python_file_missing_from_report_is_missing():
    r = cc.python_result({}, "src/senbonzakura/a.py")
    assert r.metric == "missing" and r.percent is None
    assert "did not see it" in r.detail


def test_python_summary_that_is_not_a_mapping_is_refused():
    with pytest.raises(cc.CheckError, match="has no summary"):
        cc.python_result({"src/senbonzakura/a.py": {"summary": "oops"}}, "src/senbonzakura/a.py")


def test_python_summary_without_a_count_is_refused_with_its_key():
    with pytest.raises(cc.CheckError, match="missing a count"):
        cc.python_result({"src/senbonzakura/a.py": {"summary": {"num_branches": 2}}},
                         "src/senbonzakura/a.py")


def test_python_summary_with_a_non_numeric_count_is_refused():
    bad = {"summary": {"num_branches": "x", "covered_branches": 1,
                       "num_statements": 1, "covered_lines": 1}}
    with pytest.raises(cc.CheckError, match="missing a count"):
        cc.python_result({"src/senbonzakura/a.py": bad}, "src/senbonzakura/a.py")


# ---- rust_result and llvm_files -----------------------------------------------------------------

def rust_entry(count, covered):
    return {"summary": {"lines": {"count": count, "covered": covered}}}


def test_rust_line_metric():
    r = cc.rust_result({"rust/a.rs": rust_entry(10, 9)}, "rust/a.rs")
    assert r.metric == "line" and r.percent == pytest.approx(90.0)


def test_rust_file_with_no_executable_lines_is_empty():
    r = cc.rust_result({"rust/a.rs": rust_entry(0, 0)}, "rust/a.rs")
    assert r.metric == "empty"


def test_rust_file_missing_from_export_is_missing():
    r = cc.rust_result({}, "rust/a.rs")
    assert r.metric == "missing"


def test_rust_export_without_line_counts_is_refused():
    with pytest.raises(cc.CheckError, match="missing line counts"):
        cc.rust_result({"rust/a.rs": {"summary": {}}}, "rust/a.rs")


def test_llvm_files_reads_absolute_and_relative_names():
    doc = {"data": [{"files": [
        {"filename": str(ROOT / "rust" / "a.rs"), "summary": {}},
        {"filename": "rust/b.rs", "summary": {}},
    ]}]}
    index = cc.llvm_files(doc)
    assert set(index) == {"rust/a.rs", "rust/b.rs"}


@pytest.mark.parametrize("doc", [{}, {"data": []}, {"data": [{}]}, []])
def test_llvm_export_without_files_is_refused(doc):
    with pytest.raises(cc.CheckError, match=r"no data.files"):
        cc.llvm_files(doc)


# ---- evaluate and table -------------------------------------------------------------------------

def test_evaluate_fails_below_floor_and_missing_and_skips_empty():
    results = [
        cc.FileResult("a", "branch", 95.0, ""),
        cc.FileResult("b", "branch", 89.9, ""),
        cc.FileResult("c", "missing", None, ""),
        cc.FileResult("d", "empty", None, ""),
    ]
    assert [r.path for r in cc.evaluate(results)] == ["b", "c"]


def test_build_table_marks_only_failing_rows():
    ok = cc.FileResult("a", "branch", 95.0, "x")
    bad = cc.FileResult("b", "branch", 10.0, "y")
    nothing = cc.FileResult("c", "empty", None, "z")
    table = cc.build_table([ok, bad, nothing], [bad])
    rows = table.splitlines()
    assert rows[1].startswith("ok") and rows[2].startswith("FAIL") and "n/a" in rows[3]


# ---- load_json and the command wrappers ---------------------------------------------------------

def test_load_json_reads_an_object(tmp_path):
    p = tmp_path / "r.json"
    p.write_text(json.dumps({"files": {}}), encoding="utf-8")
    assert cc.load_json(p, "report") == {"files": {}}


def test_load_json_refuses_a_missing_file(tmp_path):
    with pytest.raises(cc.CheckError, match="could not read the report"):
        cc.load_json(tmp_path / "absent.json", "report")


def test_load_json_refuses_invalid_json(tmp_path):
    p = tmp_path / "r.json"
    p.write_text("{not json", encoding="utf-8")
    with pytest.raises(cc.CheckError, match="not valid JSON"):
        cc.load_json(p, "report")


def test_load_json_refuses_a_non_object(tmp_path):
    p = tmp_path / "r.json"
    p.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(cc.CheckError, match="not a JSON object"):
        cc.load_json(p, "report")


def test_git_changed_refuses_an_unknown_base():
    run = lambda cmd, cwd: proc(128, "", "fatal: bad revision")  # noqa: E731
    with pytest.raises(cc.CheckError, match="could not diff against 'nope'"):
        cc.git_changed("nope", run)


def test_git_changed_refusal_without_a_message_says_so():
    run = lambda cmd, cwd: proc(1, "", "")  # noqa: E731
    with pytest.raises(cc.CheckError, match="no message"):
        cc.git_changed("dev", run)


def test_git_changed_lists_paths_and_ignores_blank_lines():
    run = lambda cmd, cwd: proc(0, "a.py\n\n b.rs \n")  # noqa: E731
    assert cc.git_changed("dev", run) == ["a.py", "b.rs"]


def test_default_run_turns_a_timeout_into_a_refusal(monkeypatch):
    def hang(*a, **k):
        raise subprocess.TimeoutExpired(cmd=["pytest"], timeout=1)
    monkeypatch.setattr(cc.subprocess, "run", hang)
    with pytest.raises(cc.CheckError, match="did not finish"):
        cc.default_run(["pytest"], ROOT)


def test_default_run_turns_a_missing_binary_into_a_refusal(monkeypatch):
    def absent(*a, **k):
        raise FileNotFoundError("no such file")
    monkeypatch.setattr(cc.subprocess, "run", absent)
    with pytest.raises(cc.CheckError, match="could not be run"):
        cc.default_run(["nope"], ROOT)


def test_default_run_returns_the_completed_process():
    result = cc.default_run([sys.executable, "-c", "print('ok')"], ROOT)
    assert result.returncode == 0 and "ok" in result.stdout


def _write_py_report(cmd, files):
    report = next(c for c in cmd if c.startswith("--cov-report=json:")).split(":", 1)[1]
    Path(report).write_text(json.dumps({"files": files}), encoding="utf-8")


def test_run_python_coverage_refuses_a_failed_test_run(tmp_path):
    run = lambda cmd, cwd: proc(1, "F\n1 failed", "")  # noqa: E731
    with pytest.raises(cc.CheckError, match="test run failed"):
        cc.run_python_coverage(tmp_path, 2, run)


def test_run_python_coverage_reads_the_report_it_asked_for(tmp_path):
    def run(cmd, cwd):
        _write_py_report(cmd, {"src/senbonzakura/a.py": py_entry(2, 2)})
        return proc(0)
    doc = cc.run_python_coverage(tmp_path, 2, run)
    assert "src/senbonzakura/a.py" in doc["files"]


def test_run_rust_coverage_refuses_when_cargo_is_absent(tmp_path, monkeypatch):
    monkeypatch.setattr(cc.shutil, "which", lambda name: None)
    with pytest.raises(cc.CheckError, match="cargo is not on PATH"):
        cc.run_rust_coverage(tmp_path, lambda cmd, cwd: proc(0))


def test_run_rust_coverage_refuses_a_failed_llvm_cov(tmp_path, monkeypatch):
    monkeypatch.setattr(cc.shutil, "which", lambda name: "/usr/bin/cargo")
    with pytest.raises(cc.CheckError, match="cargo llvm-cov failed"):
        cc.run_rust_coverage(tmp_path, lambda cmd, cwd: proc(101, "", "error: no llvm-tools"))


def test_run_rust_coverage_reads_the_export(tmp_path, monkeypatch):
    monkeypatch.setattr(cc.shutil, "which", lambda name: "/usr/bin/cargo")

    def run(cmd, cwd):
        out = cmd[cmd.index("--output-path") + 1]
        Path(out).write_text(json.dumps({"data": [{"files": []}]}), encoding="utf-8")
        return proc(0)
    assert cc.run_rust_coverage(tmp_path, run)["data"] == [{"files": []}]


def test_tail_handles_empty_and_long_output():
    assert cc._tail("") == "no output"
    assert cc._tail(None) == "no output"
    long = "\n".join(str(i) for i in range(10))
    assert cc._tail(long).endswith("6 | 7 | 8 | 9")


# ---- check ---------------------------------------------------------------------------------------

def test_check_with_nothing_measured_passes_without_running_anything(tmp_path):
    calls = []

    def run(cmd, cwd):
        calls.append(cmd)
        return proc(0, "tests/test_a.py\n")
    code, text = cc.check("dev", workers=2, run=run, workdir=tmp_path)
    assert code == 0 and "nothing to gate" in text
    assert len(calls) == 1


def test_check_passes_when_every_changed_python_file_meets_the_floor(tmp_path):
    def run(cmd, cwd):
        if cmd[0] == "git":
            return proc(0, "src/senbonzakura/a.py\n")
        _write_py_report(cmd, {"src/senbonzakura/a.py": py_entry(10, 9)})
        return proc(0)
    code, text = cc.check("dev", workers=2, run=run, workdir=tmp_path)
    assert code == 0 and "at or above 90%" in text


def test_check_fails_and_names_a_file_below_the_floor(tmp_path):
    def run(cmd, cwd):
        if cmd[0] == "git":
            return proc(0, "src/senbonzakura/a.py\nsrc/senbonzakura/b.py\n")
        _write_py_report(cmd, {"src/senbonzakura/a.py": py_entry(10, 9),
                               "src/senbonzakura/b.py": py_entry(10, 5)})
        return proc(0)
    code, text = cc.check("dev", workers=2, run=run, workdir=tmp_path)
    assert code == 1
    assert "src/senbonzakura/b.py" in text.split("below")[1]


def test_check_fails_a_changed_python_file_the_run_did_not_see(tmp_path):
    def run(cmd, cwd):
        if cmd[0] == "git":
            return proc(0, "src/senbonzakura/new.py\n")
        _write_py_report(cmd, {})
        return proc(0)
    code, text = cc.check("dev", workers=2, run=run, workdir=tmp_path)
    assert code == 1 and "missing from the report" in text


def test_check_refuses_a_report_with_no_files_section(tmp_path):
    def run(cmd, cwd):
        if cmd[0] == "git":
            return proc(0, "src/senbonzakura/a.py\n")
        report = next(c for c in cmd if c.startswith("--cov-report=json:")).split(":", 1)[1]
        Path(report).write_text(json.dumps({"other": 1}), encoding="utf-8")
        return proc(0)
    with pytest.raises(cc.CheckError, match="no files section"):
        cc.check("dev", workers=2, run=run, workdir=tmp_path)


def test_check_measures_rust_by_line_and_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(cc.shutil, "which", lambda name: "/usr/bin/cargo")

    def run(cmd, cwd):
        if cmd[0] == "git":
            return proc(0, "rust/crates/x/src/lib.rs\n")
        out = cmd[cmd.index("--output-path") + 1]
        doc = {"data": [{"files": [{"filename": "rust/crates/x/src/lib.rs",
                                    "summary": {"lines": {"count": 10, "covered": 10}}}]}]}
        Path(out).write_text(json.dumps(doc), encoding="utf-8")
        return proc(0)
    code, text = cc.check("dev", workers=2, run=run, workdir=tmp_path)
    assert code == 0 and "line coverage, not branch" in text


def test_check_runs_both_languages_when_both_changed(tmp_path, monkeypatch):
    monkeypatch.setattr(cc.shutil, "which", lambda name: "/usr/bin/cargo")

    def run(cmd, cwd):
        if cmd[0] == "git":
            return proc(0, "src/senbonzakura/a.py\nrust/a.rs\n")
        if cmd[0] == "cargo":
            out = cmd[cmd.index("--output-path") + 1]
            doc = {"data": [{"files": [{"filename": "rust/a.rs",
                                        "summary": {"lines": {"count": 4, "covered": 2}}}]}]}
            Path(out).write_text(json.dumps(doc), encoding="utf-8")
            return proc(0)
        _write_py_report(cmd, {"src/senbonzakura/a.py": py_entry(2, 2)})
        return proc(0)
    code, text = cc.check("dev", workers=2, run=run, workdir=tmp_path)
    assert code == 1 and "rust/a.rs" in text.split("below")[1]


# ---- mutation and main --------------------------------------------------------------------------

def test_run_mutation_passes_the_base_and_budget_to_the_sampler():
    seen = {}

    def run(cmd, cwd):
        seen["cmd"] = cmd
        return proc(3)
    assert cc.run_mutation("dev", 120, run) == 3
    assert seen["cmd"][-4:] == ["--since", "dev", "--budget-seconds", "120"]


def test_parser_defaults_are_the_documented_ones():
    a = cc.build_parser().parse_args([])
    assert (a.base, a.workers, a.mutation_budget) == ("dev", 4, 0)


def test_main_refuses_zero_workers(capsys):
    assert cc.main(["--workers", "0"]) == 2
    assert "at least 1" in capsys.readouterr().err


def test_main_refuses_a_negative_mutation_budget(capsys):
    assert cc.main(["--mutation-budget", "-1"]) == 2
    assert "cannot be negative" in capsys.readouterr().err


def test_main_reports_a_check_error_as_exit_two(monkeypatch, capsys):
    monkeypatch.setattr(cc, "default_run", lambda cmd, cwd: proc(128, "", "fatal"))
    assert cc.main(["--base", "nope"]) == 2
    assert "could not diff" in capsys.readouterr().err


def test_main_returns_the_check_code_and_prints_the_report(monkeypatch, capsys):
    monkeypatch.setattr(cc, "check", lambda *a, **k: (0, "all good"))
    assert cc.main([]) == 0
    assert "all good" in capsys.readouterr().out


def test_main_runs_the_mutation_sample_only_when_coverage_passes(monkeypatch, capsys):
    monkeypatch.setattr(cc, "check", lambda *a, **k: (0, "fine"))
    monkeypatch.setattr(cc, "run_mutation", lambda base, budget, run: 0)
    assert cc.main(["--mutation-budget", "60"]) == 0


def test_main_fails_when_the_mutation_sample_fails(monkeypatch, capsys):
    monkeypatch.setattr(cc, "check", lambda *a, **k: (0, "fine"))
    monkeypatch.setattr(cc, "run_mutation", lambda base, budget, run: 5)
    assert cc.main(["--mutation-budget", "60"]) == 1
    assert "mutation sample exited 5" in capsys.readouterr().err


def test_main_skips_the_mutation_sample_when_coverage_fails(monkeypatch):
    monkeypatch.setattr(cc, "check", lambda *a, **k: (1, "below"))

    def must_not_run(*a, **k):
        raise AssertionError("the mutation sample ran after a coverage failure")
    monkeypatch.setattr(cc, "run_mutation", must_not_run)
    assert cc.main(["--mutation-budget", "60"]) == 1
