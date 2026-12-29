# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The Rust draw must choose the same items as the Python draw, for every seed and size the engine uses.

Both paths run through `benchmarks.choose`: the Python one with the switch unset, the Rust one with
`SENBONZAKURA_BENCH_ITEMS=rust`. Every difference is listed and fails the test. The fixtures are made up
here; the repository holds no benchmark catalogue file, so the one items file it does hold is hashed on
both sides as a real file.
"""
import hashlib
from pathlib import Path

import pytest

from senbonzakura import _native
from senbonzakura import benchmarks as B
from senbonzakura import benchmarks_items as BI
from senbonzakura.benchmarks_items import ITEMS_ENV

REPO = Path(__file__).resolve().parents[1]
#: Seeds the engine can receive: `--seed` is a whole number, and 0 is its default.
SEEDS = [0, 1, 2, 7, 42, 1234, 2**31 - 1, 2**31, 2**32 + 5, 2**40 + 3, 2**64 - 1, 2**100 + 17]
LENGTHS = [1, 2, 5, 6, 20, 21, 22, 50, 85, 86, 200, 1000]
COUNTS = [1, 2, 3, 5, 6, 10, 20, 50, 85, 100]


def _python_choose(monkeypatch, items, n, skip, seed):
    monkeypatch.delenv(ITEMS_ENV, raising=False)
    return B.choose(items, n, skip, seed)


def _rust_choose(monkeypatch, items, n, skip, seed):
    monkeypatch.setenv(ITEMS_ENV, "rust")
    # Prove the native path is the one running, so a parity pass cannot be the Python draw agreeing with itself.
    assert BI.use_rust() is True
    return B.choose(items, n, skip, seed)


def _ids(rows):
    return [r["id"] for r in rows]


def test_choose_matches_python_item_for_item_over_seeds_and_sizes(monkeypatch):
    differences = []
    compared = 0
    for length in LENGTHS:
        items = [{"id": f"q{i}", "prompt": f"p{i}"} for i in range(length)]
        for seed in SEEDS:
            for n in [*COUNTS, length - 1, length, 0]:
                for skip in (0, 3, -2):
                    try:
                        want = _python_choose(monkeypatch, items, n, skip, seed)
                    except B.BenchmarkError as e:
                        want = ("refused", str(e))
                    try:
                        got = _rust_choose(monkeypatch, items, n, skip, seed)
                    except B.BenchmarkError as e:
                        got = ("refused", str(e))
                    compared += 1
                    if isinstance(want, tuple) or isinstance(got, tuple):
                        if want != got:
                            differences.append((length, seed, n, skip, want, got))
                    elif _ids(want) != _ids(got):
                        differences.append((length, seed, n, skip, _ids(want), _ids(got)))
    assert compared == len(LENGTHS) * len(SEEDS) * (len(COUNTS) + 3) * 3
    assert differences == []


def test_choose_refuses_the_same_way_when_skip_leaves_nothing(monkeypatch):
    items = [{"id": "a"}, {"id": "b"}]
    with pytest.raises(B.BenchmarkError, match="--skip 2 leaves nothing"):
        _python_choose(monkeypatch, items, 0, 2, 0)
    with pytest.raises(B.BenchmarkError, match="--skip 2 leaves nothing"):
        _rust_choose(monkeypatch, items, 0, 2, 0)


@pytest.mark.parametrize("data", [b"", b"abc", b"a" * 55, b"a" * 56, b"a" * 64, bytes(range(256)) * 9])
def test_sha256_matches_hashlib(data):
    assert _native.bench_sha256_hex(data) == hashlib.sha256(data).hexdigest()


def test_items_digest_matches_python_for_mixed_id_types(monkeypatch):
    items = [{"id": 1}, {"id": "two"}, {"id": 3.5}, {"id": "ünï"}, {"id": None}]
    assert B.items_digest(items) == _native.bench_items_digest([str(it["id"]) for it in items])


def test_items_digest_of_nothing_matches_python():
    assert B.items_digest([]) == _native.bench_items_digest([])


def _repo_items_files():
    return sorted(p for p in REPO.rglob("items.jsonl") if ".git" not in p.parts and "node_modules" not in p.parts)


def test_repository_items_files_are_found():
    # The repository holds at least one real items file; if none is found the walk itself is wrong.
    assert _repo_items_files(), "no items.jsonl found under the repository"


@pytest.mark.parametrize("path", _repo_items_files(), ids=lambda p: p.relative_to(REPO).as_posix())
def test_repository_file_hashes_match_hashlib(path):
    data = path.read_bytes()
    assert _native.bench_sha256_hex(data) == hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize("n", [-1, -7])
def test_a_negative_count_raises_the_same_exception_on_both_paths(monkeypatch, n):
    items = [{"id": f"q{i}"} for i in range(10)]
    with pytest.raises(ValueError) as python:
        _python_choose(monkeypatch, items, n, 0, 0)
    with pytest.raises(ValueError) as rust:
        _rust_choose(monkeypatch, items, n, 0, 0)
    assert type(python.value) is type(rust.value) is ValueError
    assert str(python.value) == str(rust.value)
