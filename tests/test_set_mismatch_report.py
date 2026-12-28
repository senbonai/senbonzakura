# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The mismatch record an engine leaves for the app when a gated set's file is not the pinned one.
Every row is made up.
"""
import json

import pytest
from _bench_fakes import sha
from test_benchmarks_signed import API, Service, gated_catalogue
from test_benchmarks_upstream import REV
from test_benchmarks_upstream_read import upstream_catalogue

from senbonzakura import benchmarks as B
from senbonzakura import set_mismatch as M

GOOD = "a" * 64
BAD = "b" * 64
GOLDEN = (
    '{"dataset": "org/set", "expected_sha256": "' + GOOD + '", '
    '"file": "benchmarks/gpqa-diamond/abc123/items.jsonl", "format": "senbonzakura.set-mismatch", '
    '"got_sha256": "' + BAD + '", "revision": "abc123", "set": "gpqa-diamond", "version": 1}\n'
)


def golden_record():
    return M.build("gpqa-diamond", "org/set", "abc123", "benchmarks/gpqa-diamond/abc123/items.jsonl", GOOD, BAD)


# ── the record itself ────────────────────────────────────────────────────────────────────────

def test_the_record_carries_exactly_the_fixed_fields():
    record = golden_record()
    assert sorted(record) == sorted(M.FIELDS)
    assert record["format"] == M.FORMAT and record["version"] == M.VERSION == 1


def test_the_encoded_line_is_the_pinned_golden_line():
    assert M.encode(golden_record()) == GOLDEN


def test_an_empty_dataset_and_revision_are_allowed_when_the_catalogue_names_none():
    record = M.build("gated", "", "", "benchmarks/gated/benchmark.json", GOOD, BAD)
    assert record["dataset"] == "" and record["revision"] == ""


@pytest.mark.parametrize("field", ["set", "dataset", "revision", "file"])
def test_a_field_that_is_not_text_is_refused_with_its_name(field):
    args = {"set": "s", "dataset": "d", "revision": "r", "file": "f"}
    args[field] = 7
    with pytest.raises(M.MismatchReportError, match=field):
        M.build(args["set"], args["dataset"], args["revision"], args["file"], GOOD, BAD)


@pytest.mark.parametrize("digest", ["A" * 64, "a" * 63, "g" * 64, "", None, 5])
def test_a_digest_that_is_not_64_lower_case_hex_is_refused(digest):
    with pytest.raises(M.MismatchReportError, match="expected_sha256"):
        M.build("s", "d", "r", "f", digest, BAD)
    with pytest.raises(M.MismatchReportError, match="got_sha256"):
        M.build("s", "d", "r", "f", GOOD, digest)


def test_write_is_atomic_and_names_its_path_when_it_fails(tmp_path):
    target = tmp_path / "report.json"
    assert M.write(golden_record(), target) == str(target)
    assert target.read_text() == GOLDEN
    with pytest.raises(M.MismatchReportError, match="could not write the mismatch record to"):
        M.write(golden_record(), tmp_path)  # a folder cannot be replaced by a file


def test_report_writes_nothing_and_returns_none_when_the_app_asked_for_no_record(tmp_path):
    assert M.report("s", "d", "r", "f", GOOD, BAD, env={}) is None
    assert list(tmp_path.iterdir()) == []


def test_report_writes_the_record_to_the_path_the_app_passed(tmp_path):
    target = tmp_path / "set-mismatch.json"
    assert M.report("gpqa-diamond", "org/set", "abc123", "benchmarks/gpqa-diamond/abc123/items.jsonl", GOOD, BAD,
                    env={M.ENV: str(target)}) == str(target)
    assert target.read_text() == GOLDEN


def test_an_empty_path_is_refused_rather_than_skipped(tmp_path):
    with pytest.raises(M.MismatchReportError, match="set but empty"):
        M.report("s", "d", "r", "f", GOOD, BAD, env={M.ENV: ""})


# ── the three mismatch sites in the engine ───────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in (B.SIGNED_DIR_ENV, B.TOKEN_ENV, B.API_ENV, M.ENV):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv(B.API_ENV, API)


def read_record(path):
    return json.loads(path.read_text())


def test_a_catalogue_record_that_does_not_match_writes_the_record_and_still_fails(tmp_path, monkeypatch):
    root = gated_catalogue(tmp_path)
    cat_path = root / "benchmarks" / "catalogue.json"
    cat = json.loads(cat_path.read_text())
    entry = next(b for b in cat["benchmarks"] if b["id"] == "gated")
    entry["benchmark_json"]["sha256"] = "0" * 64
    cat_path.write_text(json.dumps(cat))
    report = tmp_path / "report.json"
    monkeypatch.setenv(B.TOKEN_ENV, "tok")
    monkeypatch.setenv(M.ENV, str(report))
    with pytest.raises(B.BenchmarkError, match="does not match the hash in the catalogue"):
        B.fetch_set("gated", "https://dl.test", tmp_path / "cache", log=lambda m: None,
                    opener=Service(root), sleep=lambda s: None)
    record = read_record(report)
    assert record["set"] == "gated" and record["dataset"] == "" and record["revision"] == ""
    assert record["file"] == entry["benchmark_json"]["path"]
    assert record["expected_sha256"] == "0" * 64
    assert record["got_sha256"] == sha((root / entry["benchmark_json"]["path"]).read_bytes())
    assert record["version"] == 1 and record["format"] == M.FORMAT


def test_a_mismatch_with_no_app_record_requested_writes_no_file_and_still_fails(tmp_path, monkeypatch):
    root = gated_catalogue(tmp_path)
    cat_path = root / "benchmarks" / "catalogue.json"
    cat = json.loads(cat_path.read_text())
    next(b for b in cat["benchmarks"] if b["id"] == "gated")["benchmark_json"]["sha256"] = "0" * 64
    cat_path.write_text(json.dumps(cat))
    monkeypatch.setenv(B.TOKEN_ENV, "tok")
    with pytest.raises(B.BenchmarkError, match="does not match the hash in the catalogue"):
        B.fetch_set("gated", "https://dl.test", tmp_path / "cache", log=lambda m: None,
                    opener=Service(root), sleep=lambda s: None)
    assert not any(p.name == "set-mismatch.json" for p in tmp_path.rglob("*"))


def test_a_record_that_cannot_be_kept_is_added_to_the_failure_and_not_hidden(tmp_path, monkeypatch):
    root = gated_catalogue(tmp_path)
    cat_path = root / "benchmarks" / "catalogue.json"
    cat = json.loads(cat_path.read_text())
    next(b for b in cat["benchmarks"] if b["id"] == "gated")["benchmark_json"]["sha256"] = "0" * 64
    cat_path.write_text(json.dumps(cat))
    monkeypatch.setenv(B.TOKEN_ENV, "tok")
    monkeypatch.setenv(M.ENV, str(tmp_path))  # a folder: the record cannot replace it
    with pytest.raises(B.BenchmarkError, match=r"does not match the hash in the catalogue.*could not be kept") as info:
        B.fetch_set("gated", "https://dl.test", tmp_path / "cache", log=lambda m: None,
                    opener=Service(root), sleep=lambda s: None)
    assert isinstance(info.value.__cause__, M.MismatchReportError)


def test_an_empty_record_path_is_refused_alongside_the_mismatch(tmp_path, monkeypatch):
    root = gated_catalogue(tmp_path)
    cat_path = root / "benchmarks" / "catalogue.json"
    cat = json.loads(cat_path.read_text())
    next(b for b in cat["benchmarks"] if b["id"] == "gated")["benchmark_json"]["sha256"] = "0" * 64
    cat_path.write_text(json.dumps(cat))
    monkeypatch.setenv(B.TOKEN_ENV, "tok")
    monkeypatch.setenv(M.ENV, "")
    with pytest.raises(B.BenchmarkError, match=r"could not be kept: .*set but empty"):
        B.fetch_set("gated", "https://dl.test", tmp_path / "cache", log=lambda m: None,
                    opener=Service(root), sleep=lambda s: None)


def test_a_fetched_items_file_that_does_not_match_its_record_writes_the_record(tmp_path, monkeypatch):
    root = gated_catalogue(tmp_path)
    cat_path = root / "benchmarks" / "catalogue.json"
    cat = json.loads(cat_path.read_text())
    entry = next(b for b in cat["benchmarks"] if b["id"] == "gated")
    record_path = next((root / "benchmarks" / "gated").rglob("benchmark.json"))
    record = json.loads(record_path.read_text())
    record["items_file"]["sha256"] = "0" * 64
    record_path.write_text(json.dumps(record))
    entry["benchmark_json"]["sha256"] = sha(record_path.read_bytes())
    cat_path.write_text(json.dumps(cat))
    report = tmp_path / "report.json"
    monkeypatch.setenv(B.TOKEN_ENV, "tok")
    monkeypatch.setenv(M.ENV, str(report))
    with pytest.raises(B.BenchmarkError, match="do not match their recorded hash; nothing was kept"):
        B.fetch_set("gated", "https://dl.test", tmp_path / "cache", log=lambda m: None,
                    opener=Service(root), sleep=lambda s: None)
    out = read_record(report)
    assert out["file"].endswith("/items.jsonl") and out["expected_sha256"] == "0" * 64
    assert out["revision"] == record["revision"] and out["set"] == "gated"


def test_an_upstream_set_whose_items_do_not_match_names_its_dataset_and_revision(tmp_path, monkeypatch):
    cat, signed, _ = upstream_catalogue(tmp_path)
    (signed / "benchmarks" / "gpqa-diamond" / REV / "items.jsonl").write_bytes(b"tampered\n")
    report = tmp_path / "report.json"
    monkeypatch.setenv(B.SIGNED_DIR_ENV, str(signed))
    monkeypatch.setenv(M.ENV, str(report))
    with pytest.raises(B.BenchmarkError, match="do not match their recorded hash; build it again"):
        B.fetch_set("gpqa-diamond", str(cat), tmp_path / "cache", log=lambda m: None)
    out = read_record(report)
    assert out["dataset"] == "x/y" and out["revision"] == REV
    assert out["file"] == f"benchmarks/gpqa-diamond/{REV}/items.jsonl"
    assert out["got_sha256"] == sha(b"tampered\n")


def test_a_source_field_is_read_only_when_the_entry_names_it():
    assert B._source_field({"source": {"dataset": "x/y"}}, "dataset") == "x/y"
    assert B._source_field({"source": {}}, "dataset") == ""
    assert B._source_field({"source": "not a mapping"}, "dataset") == ""
    assert B._source_field({}, "dataset") == ""
