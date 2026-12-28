# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""`tools/ci/repin_readme.py`: the figure pins move to one commit, and nothing else moves.

The badge job rewrites the README after it commits the redrawn figures. If this rewrite touched
any other line, the job would commit a README nobody reviewed, so the rewrite is tested on its own.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "ci" / "repin_readme.py"

OLD = "1" * 40
NEW = "2" * 40
BASE = "https://raw.githubusercontent.com/senbonai/senbonzakura/"

README_TEXT = (
    '<img alt="Tests" src="https://img.shields.io/badge/tests-15414-5E2D91">\n'
    f'<source srcset="{BASE}{OLD}/assets/readme/stats-dark.svg">\n'
    f'<img src="{BASE}{OLD}/assets/readme/stats-light.svg" width="880">\n'
    f'<img src="{BASE}{OLD}/assets/brand/readme-banner.png">\n'
    '<a href="https://github.com/senbonai/senbonzakura">the repository</a>\n'
)


def _module():
    spec = importlib.util.spec_from_file_location("repin_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_only_the_figure_pins_move_to_the_new_commit():
    out = _module().repin(README_TEXT, NEW)
    assert out == README_TEXT.replace(f"{BASE}{OLD}/assets/readme/", f"{BASE}{NEW}/assets/readme/")


def test_the_banner_pin_and_the_badges_are_left_alone():
    out = _module().repin(README_TEXT, NEW)
    assert f"{BASE}{OLD}/assets/brand/readme-banner.png" in out
    assert "img.shields.io/badge/tests-15414" in out


def test_a_second_run_with_the_same_commit_changes_nothing():
    mod = _module()
    once = mod.repin(README_TEXT, NEW)
    assert mod.repin(once, NEW) == once


@pytest.mark.parametrize("sha", ["", "main", "2" * 39, "2" * 41, "G" * 40, "A" * 40])
def test_a_sha_that_is_not_a_full_commit_id_is_refused(sha):
    with pytest.raises(ValueError):
        _module().repin(README_TEXT, sha)


def test_main_reports_a_refused_sha_and_leaves_the_file_alone(tmp_path, capsys):
    readme = tmp_path / "README.md"
    readme.write_text(README_TEXT, encoding="utf-8")
    assert _module().main(["--sha", "main", "--readme", str(readme)]) == 2
    assert readme.read_text(encoding="utf-8") == README_TEXT
    assert "not a full 40-character commit id" in capsys.readouterr().out


def test_main_rewrites_the_file_and_says_so(tmp_path, capsys):
    readme = tmp_path / "README.md"
    readme.write_text(README_TEXT, encoding="utf-8")
    assert _module().main(["--sha", NEW, "--readme", str(readme)]) == 0
    assert NEW in readme.read_text(encoding="utf-8")
    assert "now name" in capsys.readouterr().out
    assert _module().main(["--sha", NEW, "--readme", str(readme)]) == 0
    assert "already name" in capsys.readouterr().out


def test_main_reports_an_unreadable_readme(tmp_path, capsys):
    assert _module().main(["--sha", NEW, "--readme", str(tmp_path / "missing.md")]) == 2
    assert "cannot read or write" in capsys.readouterr().out
