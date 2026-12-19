# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The stock-model edit: the route, the format check, the provenance and the measured difference.

Weights are never loaded here, so these tests need no torch and no GPU. The GGUF header is replaced by a
stand-in dictionary, which is what `gguf_io.read_header` returns for a real file.
"""
from __future__ import annotations

import pytest

from senbonzakura import gguf_io, stock_edit


@pytest.fixture
def on(monkeypatch):
    """The switch is OFF in this build. The plan tests turn it on for themselves."""
    monkeypatch.setattr(stock_edit, "EDIT_ENABLED", True)


def _stock(tmp_path, name="model-Q4_K_M.gguf"):
    path = tmp_path / name
    path.write_bytes(b"stand-in weights")
    return path


def _out(tmp_path):
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    return out


def _header(monkeypatch, **fields):
    head = {"architecture": "llama", "file_type": "Q4_K_M"}
    head.update(fields)
    monkeypatch.setattr(gguf_io, "read_header", lambda path, **_: head)


# ── the switch ──────────────────────────────────────────────────────────────────────────────────


def test_editing_is_switched_off_by_default_and_a_plan_says_so(tmp_path):
    assert stock_edit.EDIT_ENABLED is False
    with pytest.raises(stock_edit.EditRefusedError, match="switched off in this build"):
        stock_edit.plan(_stock(tmp_path), _out(tmp_path), base_repo="org/base")


# ── the plan: what is refused before any work ───────────────────────────────────────────────────


def test_a_plan_names_the_stock_base_format_and_the_edited_copy(on, tmp_path, monkeypatch):
    _header(monkeypatch)
    edit = stock_edit.plan(_stock(tmp_path), _out(tmp_path), base_repo="Qwen/Qwen3-4B")
    assert edit.quant == "Q4_K_M"
    assert edit.architecture == "llama"
    assert edit.base_repo == "Qwen/Qwen3-4B"
    assert edit.target == tmp_path / "out" / "model-Q4_K_M-edit.gguf"


def test_a_stock_file_that_is_not_there_is_refused(on, tmp_path, monkeypatch):
    _header(monkeypatch)
    with pytest.raises(stock_edit.EditRefusedError, match="is not a file"):
        stock_edit.plan(tmp_path / "gone.gguf", _out(tmp_path), base_repo="org/base")


def test_a_stock_file_that_is_not_a_gguf_is_refused(on, tmp_path, monkeypatch):
    _header(monkeypatch)
    path = tmp_path / "model.safetensors"
    path.write_bytes(b"x")
    with pytest.raises(stock_edit.EditRefusedError, match="is not a GGUF file"):
        stock_edit.plan(path, _out(tmp_path), base_repo="org/base")


def test_an_output_folder_that_is_not_a_folder_is_refused(on, tmp_path, monkeypatch):
    _header(monkeypatch)
    with pytest.raises(stock_edit.EditRefusedError, match="is not a folder"):
        stock_edit.plan(_stock(tmp_path), tmp_path / "missing", base_repo="org/base")


def test_a_header_this_reader_cannot_parse_is_refused_with_its_reason(on, tmp_path, monkeypatch):
    def broken(path, **_):
        raise gguf_io.GGUFError("bad magic")

    monkeypatch.setattr(gguf_io, "read_header", broken)
    with pytest.raises(stock_edit.EditRefusedError, match="not a GGUF this reader can parse") as caught:
        stock_edit.plan(_stock(tmp_path), _out(tmp_path), base_repo="org/base")
    assert isinstance(caught.value.__cause__, gguf_io.GGUFError)


@pytest.mark.parametrize("file_type", ["F16", "BF16", None, "Q9_Z"])
def test_a_format_the_edit_cannot_write_back_is_refused(on, tmp_path, monkeypatch, file_type):
    _header(monkeypatch, file_type=file_type)
    with pytest.raises(stock_edit.EditRefusedError, match="an edit cannot write back"):
        stock_edit.plan(_stock(tmp_path), _out(tmp_path), base_repo="org/base")


@pytest.mark.parametrize("architecture", [None, ""])
def test_a_header_that_names_no_architecture_is_refused(on, tmp_path, monkeypatch, architecture):
    _header(monkeypatch, architecture=architecture)
    with pytest.raises(stock_edit.EditRefusedError, match="names no architecture"):
        stock_edit.plan(_stock(tmp_path), _out(tmp_path), base_repo="org/base")


@pytest.mark.parametrize("base", ["noslash", "a/b/c", "../etc/passwd", "org/..", "", "org/ba se", "/leading"])
def test_a_base_that_is_not_a_repository_name_is_refused(on, tmp_path, monkeypatch, base):
    _header(monkeypatch)
    with pytest.raises(stock_edit.EditRefusedError, match="is not a repository name"):
        stock_edit.plan(_stock(tmp_path), _out(tmp_path), base_repo=base)


def test_a_base_that_is_not_even_a_string_is_refused(on, tmp_path, monkeypatch):
    _header(monkeypatch)
    with pytest.raises(stock_edit.EditRefusedError, match="is not a repository name"):
        stock_edit.plan(_stock(tmp_path), _out(tmp_path), base_repo=None)


def test_an_edited_copy_already_there_is_refused_and_left_alone(on, tmp_path, monkeypatch):
    _header(monkeypatch)
    out = _out(tmp_path)
    (out / "model-Q4_K_M-edit.gguf").write_bytes(b"earlier edit")
    with pytest.raises(stock_edit.EditRefusedError, match="left alone"):
        stock_edit.plan(_stock(tmp_path), out, base_repo="org/base")
    assert (out / "model-Q4_K_M-edit.gguf").read_bytes() == b"earlier edit"


# ── provenance ──────────────────────────────────────────────────────────────────────────────────


def test_the_provenance_record_says_where_the_base_came_from(on, tmp_path, monkeypatch):
    _header(monkeypatch)
    record = stock_edit.provenance(stock_edit.plan(_stock(tmp_path), _out(tmp_path), base_repo="Qwen/Qwen3-4B"))
    assert record == {
        "architecture": "llama",
        "base": "Qwen/Qwen3-4B",
        "edit_bits": 4,
        "format": "Q4_K_M",
        "kind": "stock-edit",
        "stock": "model-Q4_K_M.gguf",
    }
    assert list(record) == sorted(record)


# ── the measured difference ─────────────────────────────────────────────────────────────────────


def test_the_difference_is_measured_per_metric_and_says_equality_is_not_claimed():
    report = stock_edit.difference({"refusal": 0.8, "kl": 0.1}, {"refusal": 0.6, "kl": 0.15},
                                   ("refusal", "kl"))
    assert "NOT claimed" in report["claim"]
    rows = {r["metric"]: r for r in report["rows"]}
    assert rows["refusal"]["difference"] == pytest.approx(-0.2)
    assert rows["kl"]["difference"] == pytest.approx(0.05)
    assert rows["refusal"]["stock"] == 0.8 and rows["refusal"]["edited"] == 0.6


def test_the_report_keeps_the_order_the_metrics_were_named_in():
    report = stock_edit.difference({"a": 1, "b": 2}, {"a": 1, "b": 2}, ("b", "a"))
    assert [r["metric"] for r in report["rows"]] == ["b", "a"]


def test_no_metric_named_is_refused():
    with pytest.raises(stock_edit.EditRefusedError, match="no metric was named"):
        stock_edit.difference({"a": 1}, {"a": 1}, ())


def test_a_metric_named_twice_is_refused_rather_than_reported_twice():
    with pytest.raises(stock_edit.EditRefusedError, match="named twice"):
        stock_edit.difference({"a": 1}, {"a": 1}, ("a", "a"))


def test_a_metric_missing_from_either_side_is_refused_rather_than_guessed():
    with pytest.raises(stock_edit.EditRefusedError, match="missing from one of the two"):
        stock_edit.difference({"a": 1}, {"b": 1}, ("a",))


@pytest.mark.parametrize("bad", ["0.5", None, True, float("nan"), float("inf")])
def test_a_figure_that_is_not_a_finite_number_is_refused_on_either_side(bad):
    with pytest.raises(stock_edit.EditRefusedError, match="not a finite number"):
        stock_edit.difference({"a": bad}, {"a": 1.0}, ("a",))
    with pytest.raises(stock_edit.EditRefusedError, match="not a finite number"):
        stock_edit.difference({"a": 1.0}, {"a": bad}, ("a",))
