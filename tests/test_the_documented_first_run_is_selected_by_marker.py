# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The documented developer setup is chosen by a marker, and a page that moves cannot change the choice.

WHAT PROMPTED IT, 2026-10-13

The documented-first-run CI job selected the install command by content: the one ```sh block that
contained an install line. A second route added a second block that looked alike, and the job
stopped with "found 2". Stopping was right. The easy repair, taking the first match, would have
passed silently after a reorder and checked a different route than the one the job names.

WHAT CHANGED, 2026-12-17

There is no public command line tool, so the quickstart has nothing for a reader to run. The
documented first run is the developer setup in CONTRIBUTING.md, run from the checkout. The quickstart
carries no marker and the job does not read it.

These tests pin the marker rule against the real document and against fixtures that move, repeat or
drop the marker, so a future page change cannot change which commands run without a failure.
"""
from __future__ import annotations

import importlib.util
import pathlib

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
HARNESS = REPO / "tools" / "ci" / "first_run_commands.py"


def _load():
    spec = importlib.util.spec_from_file_location("first_run_commands", HARNESS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


first_run = _load()

INSTALL = "<!-- documented-first-run: install -->"
OTHER_ROUTE = "```sh\npython3 -m venv ~/senbonzakura\n~/senbonzakura/bin/uv sync\n```\n"
INSTALL_BLOCK = "```sh\nuv sync --locked --extra cpu --extra dev\nuv run python -m pytest\n```\n"


def _tree(tmp_path, contributing):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "CONTRIBUTING.md").write_text(contributing, encoding="utf-8")
    return root


def _real_block():
    text = (REPO / "CONTRIBUTING.md").read_text(encoding="utf-8")
    return first_run.marked_block(text, first_run.INSTALL_MARKER, first_run.CONTRIBUTING)


def test_the_real_contributing_block_is_the_developer_setup():
    body = _real_block()
    assert "uv sync --locked --extra cpu --extra dev" in body, body
    assert "uv run python -m pytest" in body, body
    assert "pip" not in body, "the job runs the uv route, not pip"
    assert "senbonzakura track build" not in body, "there is no public command line tool to run"


def test_the_real_block_installs_the_cpu_build_locked_and_never_both_builds():
    """The first line is the install the job runs. It must pin the lock and take the CPU torch build only."""
    first = _real_block().strip().splitlines()[0]
    assert first == "uv sync --locked --extra cpu --extra dev", first
    assert "--extra cuda" not in _real_block(), "the CUDA build must not join the CPU build in CI"


def test_the_real_document_writes_install_sh(tmp_path):
    out = tmp_path / "out"
    install = first_run.build(first_run.ROOT, out)
    assert (out / "install.sh").read_text(encoding="utf-8") == install


def test_the_quickstart_is_not_read_so_it_needs_no_marker(tmp_path):
    """A page with no marker that a reader can run must not stop the developer setup."""
    root = _tree(tmp_path, INSTALL + "\n" + INSTALL_BLOCK)
    (root / "docs" / "guide").mkdir(parents=True)
    (root / "docs" / "guide" / "quickstart.md").write_text("No marker here.\n", encoding="utf-8")
    assert first_run.build(root, tmp_path / "out") == "uv sync --locked --extra cpu --extra dev\nuv run python -m pytest\n"


def test_the_block_runs_exactly_as_written(tmp_path):
    """Nothing is rewritten, so the job tests the commands a contributor actually types."""
    root = _tree(tmp_path, INSTALL + "\n" + INSTALL_BLOCK)
    install = first_run.build(root, tmp_path / "out")
    assert install == "uv sync --locked --extra cpu --extra dev\nuv run python -m pytest\n"


def test_the_marker_decides_which_block_runs_not_its_position(tmp_path):
    """The other route comes first here. A first-match rule would run it, and this must not."""
    root = _tree(tmp_path, OTHER_ROUTE + "\n" + INSTALL + "\n" + INSTALL_BLOCK)
    install = first_run.build(root, tmp_path / "out")
    assert "bin/uv" not in install
    assert install.startswith("uv sync --locked")


def test_a_missing_marker_refuses_rather_than_guessing(tmp_path):
    root = _tree(tmp_path, INSTALL_BLOCK + "\n" + OTHER_ROUTE)
    with pytest.raises(first_run.FirstRunError, match=r"has 0 .* markers and needs exactly one"):
        first_run.build(root, tmp_path / "out")
    assert not (tmp_path / "out").exists(), "nothing is written when the selection is refused"


def test_a_repeated_marker_refuses_rather_than_guessing(tmp_path):
    root = _tree(tmp_path, INSTALL + "\n" + INSTALL_BLOCK + "\n" + INSTALL + "\n" + OTHER_ROUTE)
    with pytest.raises(first_run.FirstRunError, match=r"has 2 .* markers"):
        first_run.build(root, tmp_path / "out")


def test_a_marker_not_directly_above_a_block_refuses(tmp_path):
    """A paragraph between the marker and the fence means the marker names nothing."""
    root = _tree(tmp_path, INSTALL + "\n\nSome prose that a reader would see.\n\n" + INSTALL_BLOCK)
    with pytest.raises(first_run.FirstRunError, match=r"not directly followed by a ```sh block"):
        first_run.build(root, tmp_path / "out")


def test_an_unreadable_document_refuses_with_its_name(tmp_path):
    with pytest.raises(first_run.FirstRunError, match=r"cannot read CONTRIBUTING.md"):
        first_run.build(tmp_path / "absent", tmp_path / "out")


def test_the_cli_exits_nonzero_and_says_why(tmp_path, capsys):
    root = _tree(tmp_path, INSTALL_BLOCK)
    assert first_run.main(["--root", str(root), "--out", str(tmp_path / "out")]) == 1
    err = capsys.readouterr().err
    assert err.startswith("first-run: "), err
    assert "documented-first-run: install" in err


def test_the_cli_prints_what_it_will_run_on_success(tmp_path, capsys):
    assert first_run.main(["--out", str(tmp_path / "out")]) == 0
    out = capsys.readouterr().out
    assert "--- install ---" in out
    assert "uv sync --locked --extra cpu --extra dev" in out
