# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""`--track default` means the bundled track for every command, not only for `score`.

`attribute --track default` read the word as a folder and said "there is no track at default" (found
2026-12-23), while `score` and the manifest reader accepted the alias.
"""
from __future__ import annotations

import pytest

from senbonzakura import measuringset, track


def test_the_default_alias_reads_the_bundled_track(monkeypatch, tmp_path):
    monkeypatch.setattr(measuringset, "ensure", lambda: tmp_path)
    with pytest.raises(SystemExit) as e:  # the folder resolved, so the fault is its empty manifest, not "default"
        track.load_partitions("default")
    assert "there is no track at" not in str(e.value) and str(tmp_path) in str(e.value)


def test_a_missing_bundled_track_says_why(monkeypatch):
    def refuse():
        raise measuringset.MeasuringSetError("no measuring set was found")
    monkeypatch.setattr(measuringset, "ensure", refuse)
    with pytest.raises(SystemExit, match="no measuring set was found"):
        track.load_partitions("default")


def test_a_folder_called_anything_else_is_still_a_path(tmp_path):
    with pytest.raises(SystemExit, match="there is no track at"):
        track.load_partitions(tmp_path / "absent")
