# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The plan index check reads the rows of its table, and nothing else in the index document.

A check that fires on a correct document teaches people to ignore it, so a file the prose mentions
but the table does not name must not count as a dead row.
"""
from __future__ import annotations

import importlib.util
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _tool():
    spec = importlib.util.spec_from_file_location(
        "check_plan_index", ROOT / "tools" / "dev" / "check_plan_index.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_backticked_name_in_prose_is_not_a_dead_row(tmp_path):
    index = ("Open items live in `OPEN.md` at the repository root.\n\n"
             "| Plan | Answers |\n|---|---|\n| `real.md` | it |\n")
    (tmp_path / "real.md").write_text("plan", encoding="utf-8")
    assert _tool().stale_index_entries(index, tmp_path) == []


def test_a_table_row_naming_a_missing_file_is_reported(tmp_path):
    index = "| Plan | Answers |\n|---|---|\n| `gone.md` | it |\n"
    assert _tool().stale_index_entries(index, tmp_path) == ["gone.md"]


def test_a_leading_zero_claims_the_same_number_as_its_plain_form():
    tool = _tool()
    files = [pathlib.Path("09-a.md"), pathlib.Path("9-b.md")]
    assert tool.duplicate_numbers(files) == {"9": ["09-a.md", "9-b.md"]}


def test_the_readme_and_dated_plans_are_handled_as_documented(tmp_path):
    tool = _tool()
    for name in ("README.md", "12-the-plan.md", "2026-12-26-dated.md"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    files = tool.plan_files(tmp_path)
    assert [p.name for p in files] == ["12-the-plan.md", "2026-12-26-dated.md"]
    assert tool.duplicate_numbers(files) == {}
    assert tool.missing_from_index("| `12-the-plan.md` |", files) == ["2026-12-26-dated.md"]


def test_no_plan_tree_is_reported_as_not_checked_not_as_a_pass(tmp_path, capsys):
    code = _tool().main(["--plans", str(tmp_path / "absent")])
    out = capsys.readouterr().out
    assert code == 0 and "NOTHING WAS CHECKED" in out


def test_an_empty_plan_tree_is_reported_as_not_checked(tmp_path, capsys):
    (tmp_path / "README.md").write_text("| Plan |\n", encoding="utf-8")
    code = _tool().main(["--plans", str(tmp_path)])
    assert code == 0 and "holds no plan files" in capsys.readouterr().out


def test_an_unindexed_plan_a_shared_number_and_a_dead_row_each_fail(tmp_path, capsys):
    (tmp_path / "12-a.md").write_text("x", encoding="utf-8")
    (tmp_path / "12-b.md").write_text("x", encoding="utf-8")
    (tmp_path / "13-c.md").write_text("x", encoding="utf-8")
    (tmp_path / "README.md").write_text(
        "| Plan | Answers |\n|---|---|\n| `12-a.md` | a |\n| `gone.md` | x |\n", encoding="utf-8")
    code = _tool().main(["--plans", str(tmp_path)])
    out = capsys.readouterr().out
    assert code == 1
    assert "13-c.md" in out and "claimed twice" in out and "gone.md" in out


def test_a_fully_indexed_tree_passes(tmp_path, capsys):
    (tmp_path / "12-a.md").write_text("x", encoding="utf-8")
    (tmp_path / "README.md").write_text("| `12-a.md` | a |\n", encoding="utf-8")
    code = _tool().main(["--plans", str(tmp_path)])
    assert code == 0 and "all indexed" in capsys.readouterr().out
