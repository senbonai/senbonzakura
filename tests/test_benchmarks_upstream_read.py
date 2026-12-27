# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Reading a gated set the app built from the person's own download, through fetch_set. Every row is made up."""
import json

import pytest
from test_benchmarks_upstream import REV, gpqa_row, write_gpqa

from senbonzakura import benchmarks as B
from senbonzakura import benchmarks_upstream as U


def upstream_catalogue(tmp_path, built=True):
    raw, signed = tmp_path / "raw", tmp_path / "signed"
    write_gpqa(raw, [gpqa_row(1), gpqa_row(2)])
    if built:
        U.build("gpqa-diamond", str(raw), REV, str(signed))
    cat = tmp_path / "cat" / "benchmarks"
    cat.mkdir(parents=True)
    entry = {
        "id": "gpqa-diamond", "access": "huggingface",
        "source": {"dataset": "x/y", "revision": REV, "files": ["gpqa_diamond.csv"]},
    }
    (cat / "catalogue.json").write_text(json.dumps({"format": 1, "benchmarks": [entry]}))
    return tmp_path / "cat", signed, entry


def test_fetch_set_reads_a_huggingface_set_from_the_apps_folder(tmp_path, monkeypatch):
    cat, signed, _ = upstream_catalogue(tmp_path)
    monkeypatch.setenv(B.SIGNED_DIR_ENV, str(signed))
    logs = []
    record, path = B.fetch_set("gpqa-diamond", str(cat), tmp_path / "cache", log=logs.append)
    assert record["items"] == 2 and len(B.read_items(path)) == 2 and "revision" in logs[0]


def test_fetch_set_says_what_is_wrong_with_an_upstream_set(tmp_path, monkeypatch):
    cat, signed, entry = upstream_catalogue(tmp_path)
    cache = tmp_path / "cache"
    monkeypatch.delenv(B.SIGNED_DIR_ENV, raising=False)
    with pytest.raises(B.SignInNeeded, match="hasn't been downloaded"):
        B.fetch_set("gpqa-diamond", str(cat), cache)
    monkeypatch.setenv(B.SIGNED_DIR_ENV, str(signed))
    folder = signed / "benchmarks" / "gpqa-diamond" / REV
    good_record = (folder / "benchmark.json").read_bytes()
    good_items = (folder / "items.jsonl").read_bytes()

    def catalogue(source):
        catalogue_doc = {"format": 1, "benchmarks": [{**entry, "source": source}]}
        (cat / "benchmarks" / "catalogue.json").write_text(json.dumps(catalogue_doc))
    catalogue({})
    with pytest.raises(B.BenchmarkError, match="names no revision"):
        B.fetch_set("gpqa-diamond", str(cat), cache)
    catalogue(entry["source"])
    (folder / "benchmark.json").write_bytes(b"{")
    with pytest.raises(B.BenchmarkError, match="not valid JSON"):
        B.fetch_set("gpqa-diamond", str(cat), cache)
    (folder / "benchmark.json").write_text(json.dumps({"format": 1, "revision": "f" * 40}))
    with pytest.raises(B.BenchmarkError, match="isn't the one the catalogue names"):
        B.fetch_set("gpqa-diamond", str(cat), cache)
    (folder / "benchmark.json").write_text(json.dumps({"format": 1, "revision": REV}))
    with pytest.raises(B.BenchmarkError, match="names no hash"):
        B.fetch_set("gpqa-diamond", str(cat), cache)
    (folder / "benchmark.json").write_bytes(good_record)
    (folder / "items.jsonl").write_bytes(good_items + b"\n")
    with pytest.raises(B.BenchmarkError, match="do not match their recorded hash"):
        B.fetch_set("gpqa-diamond", str(cat), cache)
