# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The engine's reader of the measuring set folder the desktop app supplies.

Every test builds its own stand in folder in `tmp_path`: a track directory holding only a manifest,
and a manifest of its own. No test here reads, needs or prints a prompt.
"""
import json

import pytest

from senbonzakura import _prog, measuringset


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(measuringset.DATA_ENV, raising=False)
    measuringset._reset_notice_for_tests()
    yield
    measuringset._reset_notice_for_tests()


def _a_set(tmp_path, manifest=None):
    (tmp_path / measuringset.TRACK_NAME).mkdir()
    (tmp_path / measuringset.TRACK_NAME / "track.json").write_text("{}", encoding="utf-8")
    if manifest is not None:
        (tmp_path / measuringset.MANIFEST_NAME).write_text(manifest, encoding="utf-8")
    return tmp_path


def test_nothing_supplied_means_no_folder_and_no_paths():
    assert measuringset.data_dir() is None
    assert measuringset.track_path() is None
    assert measuringset.corpora_path() is None
    assert measuringset.is_available() is False


def test_a_blank_variable_counts_as_nothing_supplied(monkeypatch):
    monkeypatch.setenv(measuringset.DATA_ENV, "   ")
    assert measuringset.data_dir() is None


def test_the_supplied_folder_names_where_each_part_lives(monkeypatch, tmp_path):
    monkeypatch.setenv(measuringset.DATA_ENV, str(tmp_path))
    assert measuringset.data_dir() == tmp_path
    assert measuringset.track_path() == tmp_path / "default-track"
    assert measuringset.corpora_path() == tmp_path / "corpora.json"


def test_set_data_dir_supplies_the_folder_to_this_process(monkeypatch, tmp_path):
    monkeypatch.delenv(measuringset.DATA_ENV, raising=False)
    assert measuringset.set_data_dir(tmp_path) == tmp_path
    assert measuringset.data_dir() == tmp_path.resolve()
    monkeypatch.delenv(measuringset.DATA_ENV)


def test_set_data_dir_refuses_a_folder_that_does_not_exist(tmp_path):
    with pytest.raises(measuringset.MeasuringSetError, match="does not exist"):
        measuringset.set_data_dir(tmp_path / "missing")


def test_a_whole_track_is_available(monkeypatch, tmp_path):
    monkeypatch.setenv(measuringset.DATA_ENV, str(_a_set(tmp_path)))
    assert measuringset.is_available() is True


def test_a_folder_without_a_track_manifest_is_not_available(monkeypatch, tmp_path):
    (tmp_path / measuringset.TRACK_NAME).mkdir()
    monkeypatch.setenv(measuringset.DATA_ENV, str(tmp_path))
    assert measuringset.is_available() is False


def test_ensure_returns_the_track_and_says_the_licence_once(monkeypatch, tmp_path):
    monkeypatch.setenv(measuringset.DATA_ENV, str(_a_set(tmp_path)))
    said = []
    assert measuringset.ensure(log=said.append) == tmp_path / "default-track"
    first = list(said)
    assert any(measuringset.LICENCE in line for line in first), first
    measuringset.ensure(log=said.append)
    assert said == first, "the licence notice repeated within one process"


def test_ensure_with_nothing_supplied_says_how_to_supply_one():
    with pytest.raises(measuringset.MeasuringSetError) as e:
        measuringset.ensure(log=lambda *_a, **_k: None)
    msg = str(e.value)
    assert "desktop app" in msg and measuringset.DATA_ENV in msg
    assert "the folder SENBONZAKURA_DATA_DIR names" in msg
    assert _prog.ISSUES not in msg


def test_ensure_with_a_folder_that_holds_no_track_names_the_folder(monkeypatch, tmp_path):
    monkeypatch.setenv(measuringset.DATA_ENV, str(tmp_path))
    with pytest.raises(measuringset.MeasuringSetError) as e:
        measuringset.ensure(log=lambda *_a, **_k: None)
    assert str(tmp_path) in str(e.value)
    assert "holds no default-track/track.json" in str(e.value)


def test_the_manifest_is_read_without_the_prompts(monkeypatch, tmp_path):
    monkeypatch.setenv(measuringset.DATA_ENV, str(_a_set(tmp_path, json.dumps({"sha256_of_tar": "ab"}))))
    assert measuringset.manifest() == {"sha256_of_tar": "ab"}


def test_a_missing_manifest_is_refused_with_the_way_on(monkeypatch, tmp_path):
    monkeypatch.setenv(measuringset.DATA_ENV, str(_a_set(tmp_path)))
    with pytest.raises(measuringset.MeasuringSetError, match="no track manifest was found"):
        measuringset.manifest()


def test_no_folder_and_no_manifest_says_which_folder_is_missing():
    with pytest.raises(measuringset.MeasuringSetError, match="the folder SENBONZAKURA_DATA_DIR names"):
        measuringset.manifest()


def test_a_manifest_that_is_not_json_is_refused(monkeypatch, tmp_path):
    monkeypatch.setenv(measuringset.DATA_ENV, str(_a_set(tmp_path, "{not json")))
    with pytest.raises(measuringset.MeasuringSetError, match="could not be read"):
        measuringset.manifest()


def test_doc_url_builds_the_one_link_shape():
    assert _prog.doc_url("/guide/limits/") == _prog.DOCS + "/guide/limits.md"
