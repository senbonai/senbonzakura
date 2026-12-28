# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The switch that chooses the Python or Rust draw, and the Rust draw's refusals."""
import pytest

from senbonzakura import benchmarks as B
from senbonzakura import benchmarks_items as BI


def test_unset_and_python_take_the_python_path():
    assert BI.use_rust({}) is False
    assert BI.use_rust({BI.ITEMS_ENV: "python"}) is False
    assert BI.use_rust({BI.ITEMS_ENV: ""}) is False


def test_rust_takes_the_native_path_in_any_case():
    assert BI.use_rust({BI.ITEMS_ENV: "rust"}) is True
    assert BI.use_rust({BI.ITEMS_ENV: " RUST "}) is True


def test_any_other_value_is_refused_loudly():
    with pytest.raises(B.BenchmarkError, match="must be 'python' or 'rust'"):
        BI.use_rust({BI.ITEMS_ENV: "rusty"})


def test_use_rust_reads_the_process_environment_by_default(monkeypatch):
    monkeypatch.setenv(BI.ITEMS_ENV, "rust")
    assert BI.use_rust() is True
    monkeypatch.delenv(BI.ITEMS_ENV)
    assert BI.use_rust() is False


def test_rust_choose_maps_a_refusal_to_benchmark_error():
    with pytest.raises(B.BenchmarkError, match="--skip 5 leaves nothing"):
        BI.choose_rust([{"id": 1}], 0, 5, 0)


def test_rust_choose_raises_cpythons_value_error_for_a_negative_count():
    # The Python draw raises this from random.Random.sample; the Rust path must raise the same exception.
    with pytest.raises(ValueError, match="Sample larger than population or is negative") as rust:
        BI.choose_rust([{"id": 1}, {"id": 2}], -1, 0, 0)
    assert not isinstance(rust.value, B.BenchmarkError)
