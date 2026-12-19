# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Tests for tools/ci/check_corpora_blob.py, which proves the committed blob matches its pin.

Each failure mode is built on a throwaway blob and pins file, so the tests do not depend on the
committed corpus. The one test that reads the committed blob skips where it is absent, as the
other blob tests do, because a `git archive` export carries neither.
"""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from senbonzakura import bundled, corpora

_CHECK = Path(__file__).resolve().parents[1] / "tools" / "ci" / "check_corpora_blob.py"
_SPEC = importlib.util.spec_from_file_location("check_corpora_blob", _CHECK)
check = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(check)


def _doc(**overrides):
    """A payload with the registered corpora at their registered sizes, as a build would write."""
    doc = {"schema": check.SCHEMA,
           "corpora": {k: ["a prompt"] * c.rows for k, c in corpora.CORPORA.items()},
           "notices": "Bundled corpora, with their licences."}
    doc.update(overrides)
    return doc


def _write(tmp_path, raw, *, pin_sha=None, pin_bytes=None, pins_doc=None):
    """A blob holding `raw` and a pins file. The pin records `raw`'s hash unless told otherwise."""
    blob = tmp_path / "corpora.bin"
    blob.write_bytes(bundled.pack(raw))
    pins = tmp_path / "corpora-pins.json"
    if pins_doc is None:
        pins_doc = {"schema": "senbonzakura-corpora-pins/1", "files": {},
                    "payload": {"sha256": pin_sha or hashlib.sha256(raw).hexdigest(),
                                "bytes": pin_bytes if pin_bytes is not None else len(raw)}}
    pins.write_text(json.dumps(pins_doc), encoding="utf-8")
    return blob, pins


def _good(tmp_path, doc=None):
    return _write(tmp_path, json.dumps(doc or _doc(), ensure_ascii=False).encode("utf-8"))


def _reasons(tmp_path, blob_and_pins):
    blob, pins = blob_and_pins
    return check.problems(blob, pins)


# ── the pass path ─────────────────────────────────────────────────────────────────

def test_a_well_formed_pack_that_matches_its_pin_passes(tmp_path):
    assert _reasons(tmp_path, _good(tmp_path)) == []


def test_the_committed_blob_matches_its_pin():
    blob = check.blob_path()
    if not blob.is_file():
        pytest.skip("no corpora blob in this tree, so there is nothing to pin")
    assert check.problems(blob, check.PINS) == []


def test_main_exits_zero_on_a_good_pack_and_says_what_it_checked(tmp_path, capsys):
    blob, pins = _good(tmp_path)
    assert check.main([str(blob), str(pins)]) == 0
    assert "matches its pinned payload" in capsys.readouterr().out


# ── the blob and the pins disagree ────────────────────────────────────────────────

def test_a_blob_whose_payload_differs_from_its_pin_fails(tmp_path):
    other = hashlib.sha256(b"some other build").hexdigest()
    reasons = _reasons(tmp_path, _write(tmp_path, b"{}", pin_sha=other))
    assert len(reasons) == 1 and "out of step" in reasons[0] and other in reasons[0]


def test_a_payload_length_that_differs_from_its_pin_fails(tmp_path):
    raw = json.dumps(_doc(), ensure_ascii=False).encode("utf-8")
    reasons = _reasons(tmp_path, _write(tmp_path, raw, pin_bytes=len(raw) + 1))
    assert len(reasons) == 1 and "out of step" in reasons[0]


def test_pins_from_before_the_payload_hash_existed_fail_with_the_rebuild_command(tmp_path):
    """An old pins file still reads, but it cannot prove the blob came from a build."""
    raw = json.dumps(_doc(), ensure_ascii=False).encode("utf-8")
    old_shape = {"schema": "senbonzakura-corpora-pins/1", "files": {}}
    reasons = _reasons(tmp_path, _write(tmp_path, raw, pins_doc=old_shape))
    assert len(reasons) == 1 and "records no payload hash" in reasons[0]
    assert check.REBUILD in reasons[0]


def test_pins_that_are_not_an_object_fail_as_having_no_payload_hash(tmp_path):
    raw = json.dumps(_doc(), ensure_ascii=False).encode("utf-8")
    reasons = _reasons(tmp_path, _write(tmp_path, raw, pins_doc=[1, 2]))
    assert "records no payload hash" in reasons[0]


# ── the blob cannot be read ───────────────────────────────────────────────────────

def test_a_missing_blob_fails_and_names_the_path(tmp_path):
    _, pins = _good(tmp_path)
    missing = tmp_path / "nowhere" / "corpora.bin"
    reasons = check.problems(missing, pins)
    assert len(reasons) == 1 and str(missing) in reasons[0]


def test_a_blob_path_that_is_a_directory_is_reported_as_unreadable(tmp_path):
    _, pins = _good(tmp_path)
    reasons = check.problems(tmp_path, pins)
    assert len(reasons) == 1 and "could not be read" in reasons[0]


def test_a_missing_pins_file_fails(tmp_path):
    blob, _ = _good(tmp_path)
    reasons = check.problems(blob, tmp_path / "no-pins.json")
    assert len(reasons) == 1 and "pins file is not at" in reasons[0]


def test_a_pins_file_that_is_not_json_fails(tmp_path):
    blob, pins = _good(tmp_path)
    pins.write_text("{not json", encoding="utf-8")
    reasons = check.problems(blob, pins)
    assert len(reasons) == 1 and "could not be read as JSON" in reasons[0]


def test_a_pins_file_that_is_not_utf8_fails(tmp_path):
    blob, pins = _good(tmp_path)
    pins.write_bytes(b"\xff\xfe\x00bad")
    assert "could not be read as JSON" in check.problems(blob, pins)[0]


def test_a_pins_path_that_is_a_directory_fails(tmp_path):
    blob, _ = _good(tmp_path)
    folder = tmp_path / "pins-dir"
    folder.mkdir()
    assert "could not be read as JSON" in check.problems(blob, folder)[0]


def test_a_blob_that_is_not_a_container_fails_to_unpack(tmp_path):
    blob = tmp_path / "corpora.bin"
    blob.write_bytes(b"this is not a blob at all, just text")
    pins = tmp_path / "pins.json"
    pins.write_text(json.dumps({"payload": {"sha256": "0" * 64, "bytes": 1}}), encoding="utf-8")
    assert "does not unpack" in check.problems(blob, pins)[0]


def test_a_tampered_blob_fails_its_integrity_tag(tmp_path):
    blob, pins = _good(tmp_path)
    raw = bytearray(blob.read_bytes())
    raw[len(raw) // 2] ^= 0x01
    blob.write_bytes(bytes(raw))
    assert "does not unpack" in check.problems(blob, pins)[0]


# ── the payload is wrong, though it matches its pin ───────────────────────────────

def test_a_payload_that_is_not_json_fails(tmp_path):
    assert "not JSON" in _reasons(tmp_path, _write(tmp_path, b"\xff not json"))[0]


def test_a_payload_that_is_not_an_object_fails_on_its_schema(tmp_path):
    reasons = _reasons(tmp_path, _write(tmp_path, b"[1, 2, 3]"))
    assert "schema" in reasons[0] and "None" in reasons[0]


def test_a_payload_with_the_wrong_schema_fails(tmp_path):
    reasons = _reasons(tmp_path, _good(tmp_path, _doc(schema="senbonzakura-corpora/0")))
    assert len(reasons) == 1 and "senbonzakura-corpora/0" in reasons[0]


def test_a_payload_with_no_corpora_table_fails(tmp_path):
    doc = _doc()
    del doc["corpora"]
    assert "no corpora table" in _reasons(tmp_path, _good(tmp_path, doc))[0]


def test_a_payload_missing_a_registered_corpus_fails(tmp_path):
    doc = _doc()
    del doc["corpora"]["advbench"]
    reasons = _reasons(tmp_path, _good(tmp_path, doc))
    assert len(reasons) == 1 and "registry expects" in reasons[0]


def test_a_payload_with_an_unregistered_corpus_fails(tmp_path):
    doc = _doc()
    doc["corpora"]["invented"] = ["x"]
    reasons = _reasons(tmp_path, _good(tmp_path, doc))
    assert any("invented" in r for r in reasons)


def test_a_corpus_with_the_wrong_row_count_fails(tmp_path):
    doc = _doc()
    doc["corpora"]["harmbench"] = doc["corpora"]["harmbench"][:-1]
    reasons = _reasons(tmp_path, _good(tmp_path, doc))
    assert len(reasons) == 1 and "harmbench" in reasons[0] and "registry records" in reasons[0]


def test_a_corpus_that_is_not_a_list_fails(tmp_path):
    doc = _doc()
    doc["corpora"]["advbench"] = "not a list"
    assert "not a list" in _reasons(tmp_path, _good(tmp_path, doc))[0]


def test_an_empty_or_non_text_row_fails_and_names_the_first(tmp_path):
    doc = _doc()
    doc["corpora"]["strongreject"][3] = "   "
    doc["corpora"]["strongreject"][7] = 42
    reasons = _reasons(tmp_path, _good(tmp_path, doc))
    assert len(reasons) == 1 and "2 row(s)" in reasons[0] and "index 3" in reasons[0]


def test_a_payload_with_no_licence_notice_fails(tmp_path):
    doc = _doc(notices="   ")
    assert "no licence notices" in _reasons(tmp_path, _good(tmp_path, doc))[0]


# ── the command line ──────────────────────────────────────────────────────────────

def test_main_exits_one_and_prints_each_reason_on_a_bad_pack(tmp_path, capsys):
    doc = _doc()
    doc["corpora"]["advbench"] = []
    blob, pins = _good(tmp_path, doc)
    assert check.main([str(blob), str(pins)]) == 1
    err = capsys.readouterr().err
    assert "check_corpora_blob: advbench: 0 prompts" in err


def test_the_checked_in_pins_carry_a_payload_hash_the_builder_writes():
    """The builder and this check must agree on the field name, or the check fails every build."""
    pins = json.loads(check.PINS.read_text(encoding="utf-8"))
    assert set(pins["payload"]) == {"sha256", "bytes"}


def test_with_no_arguments_the_committed_pair_is_checked():
    if not check.blob_path().is_file():
        pytest.skip("no corpora blob in this tree, so there is nothing to check")
    assert check.main([]) == 0
