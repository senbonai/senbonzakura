# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The less travelled readings of the retention guard (tools/ci/check_prompt_artefacts.py).

`test_prompt_artefact_guard.py` covers the key walk and the JSON path. These cover the rest of the
dispatcher: tensor headers, binary datasets, bundled sets, notebooks, text that is not UTF-8, the
staged-blob path when git cannot answer, and the path resolution that decides where a file sits in
the tree. The set of bundled sets is empty in the open tree on purpose, so the mechanism is tested
by recording a set for the length of one test, never by shipping one.
"""
import hashlib
import importlib.util
import json
import struct
import subprocess
import sys
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "check_prompt_artefacts_edges",
    Path(__file__).resolve().parent.parent / "tools" / "ci" / "check_prompt_artefacts.py")
guard = importlib.util.module_from_spec(_SPEC)
sys.modules["check_prompt_artefacts_edges"] = guard
_SPEC.loader.exec_module(guard)

ROOT = Path(guard._own_root())


def _tensor(header_obj, tail=b"\0" * 8):
    body = json.dumps(header_obj).encode()
    return struct.pack("<Q", len(body)) + body + tail


# ── path resolution ────────────────────────────────────────────────────────────────────────────
def test_the_own_root_is_none_when_this_file_cannot_be_resolved(monkeypatch):
    class Unresolvable:
        def __init__(self, *_):
            pass

        def resolve(self):
            raise OSError("no such device")

    monkeypatch.setattr(guard, "Path", Unresolvable)
    assert guard._own_root() is None


def test_a_path_that_cannot_be_resolved_has_no_place_in_the_tree():
    class Unresolvable:
        def resolve(self):
            raise OSError("loop")

    assert guard.repo_relative(Unresolvable()) is None


def test_a_path_inside_this_tree_is_named_relative_to_it():
    assert guard.repo_relative(ROOT / "docs" / "a.md") == "docs/a.md"


def test_without_a_known_root_and_outside_git_a_path_has_no_place(tmp_path, monkeypatch):
    monkeypatch.setattr(guard, "_own_root", lambda: None)
    monkeypatch.setattr(guard, "_repo_root", lambda _dir: None)
    assert guard.repo_relative(tmp_path / "a.json") is None


def test_a_path_outside_this_tree_but_inside_another_work_tree_uses_that_tree(tmp_path, monkeypatch):
    monkeypatch.setattr(guard, "_repo_root", lambda _dir: str(tmp_path))
    assert guard.repo_relative(tmp_path / "x" / "a.json") == "x/a.json"


def test_a_path_the_other_tree_does_not_contain_has_no_place(tmp_path, monkeypatch):
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.setattr(guard, "_repo_root", lambda _dir: str(other))
    assert guard.repo_relative(tmp_path / "a.json") is None


# ── tensor files ───────────────────────────────────────────────────────────────────────────────
def test_a_tensor_file_shorter_than_its_length_prefix_is_refused():
    found = guard.tensor_file_findings(Path("m.safetensors"), b"abc")
    assert found and "shorter than a safetensors header" in found[0]


def test_a_tensor_header_past_the_limit_is_refused_unparsed():
    raw = struct.pack("<Q", guard.MAX_TENSOR_HEADER_BYTES + 1) + b"x"
    found = guard.tensor_file_findings(Path("m.safetensors"), raw)
    assert found and "past the" in found[0]


def test_a_tensor_header_longer_than_the_file_is_refused():
    found = guard.tensor_file_findings(Path("m.safetensors"), struct.pack("<Q", 50) + b"{}")
    assert found and "longer than the file" in found[0]


@pytest.mark.parametrize("body", [b"\xff\xfe\xfd", b"{not json"])
def test_a_tensor_header_that_is_not_json_is_refused(body):
    raw = struct.pack("<Q", len(body)) + body
    found = guard.tensor_file_findings(Path("m.safetensors"), raw)
    assert found and "not readable JSON" in found[0]


@pytest.mark.parametrize("header", [{"w": {"dtype": "F32"}}, {"__metadata__": {}}, {"__metadata__": "x"}, [1, 2]])
def test_a_tensor_header_with_no_metadata_is_clean(header):
    assert guard.tensor_file_findings(Path("m.safetensors"), _tensor(header)) == []


def test_tensor_metadata_gets_the_same_reading_as_any_json():
    raw = _tensor({"__metadata__": {"prompt": "x"}})
    found = guard.tensor_file_findings(Path("m.safetensors"), raw)
    assert found and "prompt" in found[0] and "__metadata__" in found[0]


# ── binary datasets and bundled sets ───────────────────────────────────────────────────────────
def test_a_recorded_binary_dataset_clears_only_with_its_bytes(monkeypatch):
    raw = b"toy rows"
    monkeypatch.setitem(guard.KNOWN_BINARY_DATASETS, "examples/x/ds.arrow", hashlib.sha256(raw).hexdigest())
    path = ROOT / "examples" / "x" / "ds.arrow"
    assert guard.binary_dataset_findings(path, raw) == []
    changed = guard.binary_dataset_findings(path, raw + b"!")
    assert changed and "CHANGED" in changed[0]


def test_an_unknown_binary_dataset_is_refused():
    found = guard.binary_dataset_findings(ROOT / "elsewhere" / "ds.parquet", b"x")
    assert found and "does not know" in found[0]


def test_a_recorded_bundled_set_clears_only_with_its_bytes(monkeypatch):
    raw = b"packed"
    monkeypatch.setitem(guard.SHIPPED_BUNDLED_SETS, "data/set.bin", hashlib.sha256(raw).hexdigest())
    path = ROOT / "data" / "set.bin"
    assert guard.handler_for(path) == guard.BUNDLED_SET
    assert guard.scan_bytes(path, raw) == []
    changed = guard.scan_bytes(path, raw + b"!")
    assert changed and "CHANGED" in changed[0]


def test_an_unrecorded_bin_is_refused_because_the_open_tree_records_no_set():
    assert guard.SHIPPED_BUNDLED_SETS == {}
    assert guard.handler_for(ROOT / "data" / "set.bin") == guard.UNRECORDED


# ── markdown ───────────────────────────────────────────────────────────────────────────────────
def test_a_file_that_is_not_markdown_is_not_documentation_markdown():
    assert guard.is_documentation_markdown(ROOT / "docs" / "a.json") is False


def test_markdown_outside_a_work_tree_is_cleared(monkeypatch):
    monkeypatch.setattr(guard, "repo_relative", lambda _path: None)
    assert guard.is_documentation_markdown(Path("loose/a.md")) is True


# ── the dispatcher, one kind at a time ─────────────────────────────────────────────────────────
def test_scan_bytes_routes_each_kind_to_its_own_reading():
    assert guard.scan_bytes(Path("a.png"), b"") == []
    assert "no recorded reading" in guard.scan_bytes(Path("a.zzz"), b"")[0]
    assert "does not know" in guard.scan_bytes(ROOT / "x" / "a.arrow", b"x")[0]
    assert "shorter than a safetensors header" in guard.scan_bytes(Path("a.safetensors"), b"")[0]
    assert "plaintext file" in guard.scan_bytes(ROOT / "nowhere" / "a.txt", b"x")[0]
    assert "not valid JSON" in guard.scan_bytes(Path("a.ipynb"), b"{")[0]
    assert guard.scan_bytes(Path("a.ipynb"), json.dumps({"cells": [{"outputs": []}]}).encode()) == []


@pytest.mark.parametrize("raw", [b"[]", b"{}", b'{"cells": 3}', b'"text"'])
def test_a_notebook_without_a_cells_array_is_refused(raw):
    found = guard.notebook_findings(Path("a.ipynb"), raw)
    assert found and "no cells array" in found[0]


def test_a_notebook_with_many_saved_outputs_names_the_first_ten_and_counts_the_rest():
    cells = [{"outputs": [{"text": "x"}]} for _ in range(12)]
    found = guard.notebook_findings(Path("a.ipynb"), json.dumps({"cells": cells}).encode())
    assert found and "and 2 more" in found[0]


@pytest.mark.parametrize("name", ["head-to-head/results/n.md", "page.html"])
def test_text_that_is_not_utf8_cannot_be_cleared(name):
    found = guard.scan_bytes(Path(name), b"\xff\xfe\xfd")
    assert found and "not readable as UTF-8" in found[0]


def test_a_results_note_and_a_page_are_read_as_text():
    assert guard.scan_bytes(Path("head-to-head/results/n.md"), b"plain words\n") == []
    assert guard.scan_bytes(Path("page.html"), b"<p>hello</p>") == []
    assert "<pre>" in guard.scan_bytes(Path("page.html"), b"<pre>x</pre>")[0]


def test_a_foreign_schema_file_is_not_read_for_field_names():
    assert guard.scan_bytes(Path("dataset_info.json"), json.dumps({"prompt": "x"}).encode()) == []


def test_a_bad_line_in_jsonl_is_reported_and_the_rest_still_read():
    raw = b'{"auc": 1}\n{oops\n{"prompt": "x"}\n'
    found = guard.scan_bytes(Path("r.jsonl"), raw)
    assert any(":2:" in f and "not valid JSON" in f for f in found)
    assert any(":3:" in f and "prompt" in f for f in found)


# ── corpus shape ───────────────────────────────────────────────────────────────────────────────
def test_records_whose_other_fields_are_short_are_not_a_corpus():
    rows = [{"id": i, "tag": "ok", "note": ("a long free text note that goes on and on " if i < 2 else "x")}
            for i in range(guard.MIN_CORPUS_ROWS)]
    assert list(guard.corpus_runs({"rows": rows})) == []


def test_records_that_all_carry_free_text_are_a_corpus():
    text = "a long free text note that goes on and on"
    rows = [{"id": i, "note": text} for i in range(guard.MIN_CORPUS_ROWS)]
    found = guard.corpus_shape_findings({"rows": rows}, "doc")
    assert found and "records carrying free text" in found[0]


# ── the staged path ────────────────────────────────────────────────────────────────────────────
def test_a_staged_file_of_an_ignored_kind_is_not_read():
    assert guard.scan_staged(Path("a.png")) == []


def test_a_staged_file_of_an_unrecorded_kind_is_refused_before_it_is_read():
    found = guard.scan_staged(Path("a.zzz"))
    assert found and "no recorded reading" in found[0]


def test_a_staged_blob_git_cannot_find_is_a_finding(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    subprocess.run(["git", "init", "-q"], check=True, timeout=60)
    found = guard.scan_staged(Path("r.json"))
    assert found and "could not be read from the index" in found[0]


def test_a_staged_blob_read_when_git_is_missing_is_a_finding(monkeypatch):
    def boom(*_a, **_k):
        raise OSError("no git")

    monkeypatch.setattr(guard.subprocess, "run", boom)
    found = guard.scan_staged(Path("r.json"))
    assert found and "no git" in found[0]


def test_a_staged_blob_is_read_from_the_index_not_the_disk(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    subprocess.run(["git", "init", "-q"], check=True, timeout=60)
    (tmp_path / "r.json").write_text('{"prompt": "x"}')
    subprocess.run(["git", "add", "r.json"], check=True, timeout=60)
    (tmp_path / "r.json").write_text('{"auc": 1}')
    found = guard.scan_staged(Path("r.json"))
    assert found and "prompt" in found[0]
