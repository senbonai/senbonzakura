# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Tests for the --relicense mode of the licence header tool.

Each branch of the swap has its own test: the happy path, a file without the id, the skipped
trees, a refused double id, an id past the header, a second run, unreadable and non-UTF-8 input,
CRLF endings, file modes, symlinks, and the temp file cleanup when the rename fails.

These tests only need the standard library and pytest, so they run with --noconftest.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "add_license_headers", ROOT / "tools" / "packaging" / "add_license_headers.py"
)
alh = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = alh
_SPEC.loader.exec_module(alh)

OLD_ID = "AGPL-3.0-or-later"
NEW_ID = "PolyForm-Noncommercial-1.0.0"
HASH_OLD = "# SPDX-License-Identifier: AGPL-3.0-or-later\n"
HASH_NEW = "# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0\n"


def _put(path: pathlib.Path, data: str | bytes) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
    return path


def _names_in(root: pathlib.Path) -> list[str]:
    return sorted(p.name for p in root.rglob("*") if p.is_file())


def test_a_hash_comment_id_is_swapped_and_the_rest_of_the_file_is_untouched(tmp_path):
    body = "#!/usr/bin/env python3\n" + HASH_OLD + "# Copyright (C) 2026 X\n\nprint(1)\n"
    f = _put(tmp_path / "src" / "tool.py", body)
    readme = _put(tmp_path / "README.md", HASH_OLD)  # not a source extension, never read
    report = alh.relicense(tmp_path)
    assert report.changed == [f]
    assert report.refused == []
    assert f.read_text(encoding="utf-8") == body.replace(OLD_ID, NEW_ID)
    assert readme.read_text(encoding="utf-8") == HASH_OLD


def test_a_slash_comment_id_in_a_rust_file_is_swapped(tmp_path):
    f = _put(tmp_path / "lib.rs", "// SPDX-License-Identifier: AGPL-3.0-or-later\nfn main() {}\n")
    report = alh.relicense(tmp_path)
    assert report.changed == [f]
    assert f.read_text(encoding="utf-8") == "// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0\nfn main() {}\n"


def test_a_file_without_the_id_is_counted_and_left_alone(tmp_path):
    body = "# no licence line here\nx = 1\n"
    f = _put(tmp_path / "plain.py", body)
    empty = _put(tmp_path / "empty.py", b"")
    report = alh.relicense(tmp_path)
    assert report.changed == []
    assert report.unchanged == 2
    assert f.read_text(encoding="utf-8") == body
    assert empty.read_bytes() == b""


@pytest.mark.parametrize("skipped", ["vendor", "node_modules", "target", "build"])
def test_vendored_and_build_trees_are_never_read(tmp_path, skipped):
    # Invalid UTF-8 inside a skipped tree would be refused if it were read, so a clean report proves the skip.
    bad = _put(tmp_path / skipped / "nested" / "x.py", b"# SPDX-License-Identifier: AGPL-3.0-or-later\n\xff\n")
    ours = _put(tmp_path / "ours.py", HASH_OLD)
    report = alh.relicense(tmp_path)
    assert report.refused == []
    assert report.changed == [ours]
    assert bad.read_bytes() == b"# SPDX-License-Identifier: AGPL-3.0-or-later\n\xff\n"


def test_two_ids_in_one_header_refuse_the_whole_run_and_name_the_lines(tmp_path):
    good = _put(tmp_path / "a.py", HASH_OLD + "x = 1\n")
    twice = _put(tmp_path / "b.py", HASH_OLD + "# note\n" + HASH_OLD)
    report = alh.relicense(tmp_path)
    assert [p for p, _ in report.refused] == [twice]
    assert "header lines 1, 3" in report.refused[0][1]
    assert good.read_text(encoding="utf-8") == HASH_OLD + "x = 1\n", "a refused run must write nothing"


def test_an_id_past_line_twelve_is_not_touched(tmp_path):
    body = "\n" * 12 + HASH_OLD
    f = _put(tmp_path / "late.py", body)
    report = alh.relicense(tmp_path)
    assert report.changed == []
    assert report.near_misses == []
    assert f.read_text(encoding="utf-8") == body


def test_an_id_on_line_twelve_is_still_swapped(tmp_path):
    body = "\n" * 11 + HASH_OLD
    f = _put(tmp_path / "edge.py", body)
    assert alh.relicense(tmp_path).changed == [f]
    assert f.read_text(encoding="utf-8") == "\n" * 11 + HASH_NEW


def test_an_id_with_trailing_text_is_left_alone_and_reported(tmp_path):
    f = _put(tmp_path / "trailing.py", "# SPDX-License-Identifier: AGPL-3.0-or-later  \n")
    g = _put(tmp_path / "prose.py", "# Licence: see AGPL-3.0-or-later for the terms\n")
    report = alh.relicense(tmp_path)
    assert report.changed == []
    assert sorted(report.near_misses) == sorted([f, g])
    assert report.unchanged == 0, "a near miss is reported once, not also counted as unchanged"
    assert f.read_text(encoding="utf-8").endswith("  \n")


def test_a_second_run_changes_nothing(tmp_path):
    f = _put(tmp_path / "once.py", HASH_OLD + "x = 1\n")
    assert alh.relicense(tmp_path).changed == [f]
    after_first = f.read_bytes()
    second = alh.relicense(tmp_path)
    assert second.changed == []
    assert second.unchanged == 1
    assert f.read_bytes() == after_first


def test_an_unreadable_file_is_reported_and_nothing_is_written(tmp_path, monkeypatch):
    good = _put(tmp_path / "a.py", HASH_OLD)
    _put(tmp_path / "b.py", HASH_OLD)
    real_read = pathlib.Path.read_bytes

    def denied(self):
        if self.name == "b.py":
            raise PermissionError(13, "Permission denied")
        return real_read(self)

    monkeypatch.setattr(pathlib.Path, "read_bytes", denied)
    report = alh.relicense(tmp_path)
    assert [(p.name, r) for p, r in report.refused] == [("b.py", "cannot read the file: Permission denied")]
    assert good.read_text(encoding="utf-8") == HASH_OLD


def test_a_non_utf8_file_is_reported_and_names_the_byte(tmp_path):
    bad = _put(tmp_path / "latin.py", b"# SPDX-License-Identifier: AGPL-3.0-or-later\n\xe9\n")
    report = alh.relicense(tmp_path)
    assert [p for p, _ in report.refused] == [bad]
    assert report.refused[0][1].startswith("not valid UTF-8 (byte ")
    assert bad.read_bytes().startswith(b"# SPDX-License-Identifier: AGPL-3.0-or-later\n")


def test_crlf_line_endings_survive_the_swap(tmp_path):
    f = _put(tmp_path / "win.py", b"# SPDX-License-Identifier: AGPL-3.0-or-later\r\nx = 1\r\n")
    assert alh.relicense(tmp_path).changed == [f]
    assert f.read_bytes() == b"# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0\r\nx = 1\r\n"


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="Windows keeps no execute bit, so there is no mode to survive the rewrite",
)
def test_the_file_mode_survives_the_rewrite(tmp_path):
    f = _put(tmp_path / "run.sh", "#!/bin/sh\n# SPDX-License-Identifier: AGPL-3.0-or-later\necho hi\n")
    f.chmod(0o755)
    alh.relicense(tmp_path)
    assert f.stat().st_mode & 0o777 == 0o755
    assert "PolyForm" in f.read_text(encoding="utf-8")


def test_an_interrupted_rename_leaves_no_temp_file_and_no_partial_write(tmp_path, monkeypatch):
    f = _put(tmp_path / "keep.py", HASH_OLD + "x = 1\n")

    def refuse_rename(src, dst):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(alh.os, "replace", refuse_rename)
    with pytest.raises(OSError, match="No space left"):
        alh.relicense(tmp_path)
    assert f.read_text(encoding="utf-8") == HASH_OLD + "x = 1\n"
    assert _names_in(tmp_path) == ["keep.py"]


def test_a_symlinked_file_and_a_symlinked_folder_are_recorded_and_not_followed(tmp_path):
    real = _put(tmp_path / "elsewhere" / "real.py", HASH_OLD)
    (tmp_path / "link.py").symlink_to(real)
    (tmp_path / "alias").symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    report = alh.relicense(tmp_path)
    assert report.changed == [real]
    assert sorted(p.name for p in report.links_skipped) == ["alias", "link.py"]


def test_a_missing_folder_is_reported_by_the_command(tmp_path, capsys):
    code = alh.main(["--relicense", "--root", str(tmp_path / "missing")])
    assert code == 1
    assert "is not a folder" in capsys.readouterr().err


def test_a_dry_run_writes_nothing_and_lists_what_would_change(tmp_path, capsys):
    f = _put(tmp_path / "dry.py", HASH_OLD)
    assert alh.main(["--relicense", "--dry-run", "--root", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert f"would change {f}" in out
    assert "relicense: would change 1, unchanged 0, left alone 0, symlinks skipped 0" in out
    assert f.read_text(encoding="utf-8") == HASH_OLD


def test_a_real_run_prints_the_summary_and_writes(tmp_path, capsys):
    f = _put(tmp_path / "real.py", HASH_OLD)
    assert alh.main(["--relicense", "--root", str(tmp_path)]) == 0
    assert "relicense: changed 1, unchanged 0, left alone 0, symlinks skipped 0" in capsys.readouterr().out
    assert f.read_text(encoding="utf-8") == HASH_NEW


def test_the_command_reports_every_side_channel_and_exits_one_on_refusal(tmp_path, capsys):
    _put(tmp_path / "near.py", "# Licence: AGPL-3.0-or-later\n")
    _put(tmp_path / "twice.py", HASH_OLD + HASH_OLD)
    (tmp_path / "link.py").symlink_to(tmp_path / "near.py")
    code = alh.main(["--relicense", "--root", str(tmp_path)])
    err = capsys.readouterr().err
    assert code == 1
    assert "left alone, old id is in the first 12 lines" in err
    assert "skipped symlink (not followed)" in err
    assert "refused" in err and "twice.py" in err
    assert "nothing was written" in err


@pytest.mark.parametrize(
    "argv",
    [
        ["--relicense", "--check"],
        ["--dry-run"],
        ["--root", "somewhere"],
    ],
)
def test_flags_that_do_not_belong_together_are_refused_as_usage_errors(argv):
    with pytest.raises(SystemExit) as exc:
        alh.main(argv)
    assert exc.value.code == 2


def test_the_default_check_mode_is_unchanged_by_the_new_flags(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "src" / "senbonzakura").mkdir(parents=True)
    _put(tmp_path / "src" / "senbonzakura" / "bare.py", "x = 1\n")
    assert alh.main(["--check"]) == 1


def test_the_default_check_mode_passes_when_every_file_has_a_header(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    _put(tmp_path / "src" / "senbonzakura" / "ok.py", HASH_OLD + "# Copyright (C) 2026 X\nx = 1\n")
    assert alh.main(["--check"]) == 0
    assert "all present" in capsys.readouterr().out


def test_the_default_add_mode_writes_headers_into_missing_files(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    bare = _put(tmp_path / "tools" / "bare.py", "x = 1\n")
    assert alh.main([]) == 0
    assert "added to 1 of 1 file(s)" in capsys.readouterr().out
    assert bare.read_text(encoding="utf-8").startswith("# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0\n")


def test_the_default_mode_refuses_to_run_outside_a_repository(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert alh.main([]) == 1
    assert "run this from the repository root" in capsys.readouterr().err


def test_relicense_on_a_folder_with_no_targets_reports_zero(tmp_path, capsys):
    assert alh.main(["--relicense", "--dry-run", "--root", str(tmp_path)]) == 0
    assert "relicense: would change 0, unchanged 0, left alone 0, symlinks skipped 0" in capsys.readouterr().out
