# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The search study sits beside `--out`, so uploading the model folder never publishes it."""
import argparse
import os
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from senbonzakura import cli, crashsafe, interactive

NAME = crashsafe.STUDY_DB_NAME


def _args(out, **over):
    base = dict(out=str(out), resume=False, study_db=None, no_persist_study=False,
                search="pareto", track=str(Path(out).parent / "track"))
    base.update(over)
    return argparse.Namespace(**base)


def _study(path, name="senbon-pareto"):
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE studies (study_name TEXT)")
        conn.execute("INSERT INTO studies VALUES (?)", (name,))
    return path


@pytest.mark.parametrize("given", ["model", "model" + os.sep, os.path.join("a", "..", "model")],
                         ids=["bare", "trailing-separator", "through-a-parent"])
def test_the_default_sits_beside_the_output_folder(given):
    assert crashsafe.study_beside(given) == f"model.{NAME}"
    assert crashsafe.study_db_path(None, False, "track", given) == f"model.{NAME}"


@pytest.mark.parametrize("given", [".", "..", ""])
def test_a_folder_named_by_a_dot_still_gets_a_file_outside_it(tmp_path, monkeypatch, given):
    run = tmp_path / "a" / "b"
    run.mkdir(parents=True)
    monkeypatch.chdir(run)
    db = Path(crashsafe.study_beside(given))
    folder = Path(given or ".").resolve()
    assert db.name == f"{folder.name}.{NAME}"
    assert db.parent == folder.parent


def test_a_study_an_earlier_build_left_inside_the_folder_is_still_used(tmp_path):
    out = tmp_path / "model"
    out.mkdir()
    inside = _study(out / NAME)
    assert crashsafe.study_db_path(None, False, tmp_path / "track", out) == str(inside)


def test_a_study_left_behind_is_refused_before_the_model_loads(tmp_path):
    out = tmp_path / "model"
    db = _study(tmp_path / f"model.{NAME}")
    with pytest.raises(SystemExit) as refused:
        cli._preflight_output(_args(out))
    assert str(db) in str(refused.value)
    assert "--resume" in str(refused.value)


@pytest.mark.parametrize("over", [{"resume": True}, {"search": "scalar"}, {"no_persist_study": True},
                                  {"inspect": 3}, {"bench_only": True}])
def test_a_run_that_would_not_collide_is_let_through(tmp_path, over):
    _study(tmp_path / f"model.{NAME}")
    cli._preflight_output(_args(tmp_path / "model", **over))


def test_a_file_that_holds_no_study_is_let_through(tmp_path):
    (tmp_path / f"model.{NAME}").write_bytes(b"not a database, just some bytes to fail on")
    cli._preflight_output(_args(tmp_path / "model"))


def test_an_unreadable_database_still_counts_as_there_for_the_resume_note(tmp_path):
    db = tmp_path / NAME
    db.write_bytes(b"not a database, just some bytes to fail on")
    assert cli._study_is_there(db, "senbon-pareto") is True


@pytest.mark.parametrize("where", ["beside", "inside"])
def test_the_guided_mode_finds_a_paused_run(tmp_path, where):
    out = tmp_path / "model"
    out.mkdir()
    _study(tmp_path / f"model.{NAME}" if where == "beside" else out / NAME)
    assert [p for p, _what, _record in interactive.resumable_runs(tmp_path)] == [str(out)]
    assert interactive._what_survived(str(out)) == [interactive.RECOVERABLE[0][1]]


def test_a_folder_with_no_study_is_not_a_paused_run(tmp_path):
    (tmp_path / "model").mkdir()
    assert interactive.resumable_runs(tmp_path) == []
    assert interactive._what_survived(str(tmp_path / "model")) == []


def test_a_run_with_no_track_resolved_yet_still_gets_a_path(tmp_path):
    out = tmp_path / "model"
    assert crashsafe.study_db_path(None, False, None, out) == f"{out}.{NAME}"
    cli._preflight_output(_args(out, track=None))
