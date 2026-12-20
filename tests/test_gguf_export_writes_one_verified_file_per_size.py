# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The GGUF export job.

The llama tools need a built binary and a checkpoint, so the quantiser and the verifier are stood in for here.
The stand-ins write and read a plain file whose bytes name the size, which is enough to hold the job's own
rules: what is refused before any work, what is kept, what is refused after a write, and what is cleaned up.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from senbonzakura import gguf_export, gguf_io, quantise


def _source(tmp_path, name="model-f16.gguf"):
    src = tmp_path / name
    src.write_bytes(b"source weights")
    return src


def _out(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    return out


class _Quantiser:
    """Writes the staged file as the llama tool would, and records each call."""

    def __init__(self, status=0, error=None):
        self.calls = []
        self.status = status
        self.error = error

    def __call__(self, argv, log):
        self.calls.append(list(argv))
        if self.error is not None:
            raise self.error
        Path(argv[1]).write_bytes(argv[argv.index("--type") + 1].encode())
        return self.status


def _verifier(path, expect_quant=None):
    data = Path(path).read_bytes()
    if data != (expect_quant or "").encode():
        raise gguf_io.GGUFError(f"{Path(path).name} is not {expect_quant}")


def _no_log(_message):
    return None


# ── the size list and the default ──────────────────────────────────────────────────────────────


def test_the_default_is_q4_k_m_alone_and_extra_sizes_are_off():
    assert gguf_export.DEFAULT_SIZES == ("Q4_K_M",)
    assert gguf_export.EXTRA_SIZES_ENABLED is False


def test_the_size_list_is_read_from_quantise_without_the_two_conversions():
    assert "Q4_K_M" in gguf_export.QUANT_SIZES and "Q8_0" in gguf_export.QUANT_SIZES
    assert "F16" not in gguf_export.QUANT_SIZES and "BF16" not in gguf_export.QUANT_SIZES
    assert set(gguf_export.QUANT_SIZES) == set(quantise.QUANT_TYPES) - {"F16", "BF16"}


# ── plan: what is refused before any work ──────────────────────────────────────────────────────


def test_a_plan_with_no_sizes_is_the_default_and_names_its_target(tmp_path):
    steps = gguf_export.plan(_source(tmp_path), _out(tmp_path))
    assert [s.size for s in steps] == ["Q4_K_M"]
    assert steps[0].target.name == "model-Q4_K_M.gguf"
    assert steps[0].target.parent == tmp_path / "out"
    assert steps[0].imatrix is None


def test_a_missing_source_is_refused(tmp_path):
    with pytest.raises(gguf_export.ExportError, match="is not a file"):
        gguf_export.plan(tmp_path / "nope.gguf", _out(tmp_path))


def test_a_source_that_is_not_a_gguf_file_is_refused(tmp_path):
    src = tmp_path / "model.safetensors"
    src.write_bytes(b"x")
    with pytest.raises(gguf_export.ExportError, match="is not a GGUF file"):
        gguf_export.plan(src, _out(tmp_path))


def test_an_output_folder_that_is_not_a_folder_is_refused(tmp_path):
    with pytest.raises(gguf_export.ExportError, match="is not a folder"):
        gguf_export.plan(_source(tmp_path), tmp_path / "missing")


def test_an_empty_size_list_is_refused_with_nothing_to_write(tmp_path):
    with pytest.raises(gguf_export.ExportError, match="no size was named"):
        gguf_export.plan(_source(tmp_path), _out(tmp_path), sizes=())


def test_a_size_that_quantise_does_not_write_is_refused(tmp_path):
    with pytest.raises(gguf_export.ExportError, match="is not a size this export writes"):
        gguf_export.plan(_source(tmp_path), _out(tmp_path), sizes=("F16",))


def test_a_size_named_twice_is_refused_rather_than_written_twice(tmp_path):
    with pytest.raises(gguf_export.ExportError, match="named twice"):
        gguf_export.plan(_source(tmp_path), _out(tmp_path), sizes=("Q4_K_M", "Q4_K_M"))


def test_an_extra_size_is_refused_while_the_switch_is_off(tmp_path):
    with pytest.raises(gguf_export.ExportError, match="switched off in this build"):
        gguf_export.plan(_source(tmp_path), _out(tmp_path), sizes=("Q8_0",))


def test_an_extra_size_is_planned_once_the_switch_is_on(tmp_path, monkeypatch):
    monkeypatch.setattr(gguf_export, "EXTRA_SIZES_ENABLED", True)
    steps = gguf_export.plan(_source(tmp_path), _out(tmp_path), sizes=("Q8_0", "Q4_K_M"))
    assert [s.target.name for s in steps] == ["model-Q8_0.gguf", "model-Q4_K_M.gguf"]


def test_an_imatrix_that_is_not_a_file_is_refused(tmp_path):
    with pytest.raises(gguf_export.ExportError, match="importance matrix"):
        gguf_export.plan(_source(tmp_path), _out(tmp_path), imatrix=tmp_path / "missing.dat")


def test_an_imatrix_file_is_carried_into_every_step(tmp_path, monkeypatch):
    monkeypatch.setattr(gguf_export, "EXTRA_SIZES_ENABLED", True)
    im = tmp_path / "calibration.dat"
    im.write_bytes(b"matrix")
    steps = gguf_export.plan(_source(tmp_path), _out(tmp_path), sizes=("Q4_K_M", "Q8_0"), imatrix=im)
    assert all(s.imatrix == im for s in steps)


def test_a_target_that_would_be_the_source_itself_is_refused(tmp_path):
    src = _source(tmp_path, name="model-Q4_K_M.gguf")
    with pytest.raises(gguf_export.ExportError, match="would be the source itself"):
        gguf_export.plan(src, tmp_path)


# ── run: what is written, kept and cleaned up ──────────────────────────────────────────────────


def test_a_run_writes_the_target_through_a_staged_file_and_leaves_no_work_folder(tmp_path):
    steps = gguf_export.plan(_source(tmp_path), _out(tmp_path))
    quantiser = _Quantiser()
    results = gguf_export.run(steps, quantiser=quantiser, verifier=_verifier, log=_no_log)
    target = tmp_path / "out" / "model-Q4_K_M.gguf"
    assert target.read_bytes() == b"Q4_K_M"
    assert results == [("Q4_K_M", target, "written")]
    assert quantiser.calls[0][0] == str(tmp_path / "model-f16.gguf")
    assert Path(quantiser.calls[0][1]).parts[-2:] == (".export-Q4_K_M", "model-Q4_K_M.gguf")
    assert quantiser.calls[0][-2:] == ["--type", "Q4_K_M"]
    assert not (tmp_path / "out" / ".export-Q4_K_M").exists()


def test_an_imatrix_reaches_the_quantiser_on_the_command_line(tmp_path, monkeypatch):
    monkeypatch.setattr(gguf_export, "EXTRA_SIZES_ENABLED", True)
    im = tmp_path / "calibration.dat"
    im.write_bytes(b"matrix")
    quantiser = _Quantiser()
    gguf_export.run(gguf_export.plan(_source(tmp_path), _out(tmp_path), sizes=("Q4_K_M",), imatrix=im),
                    quantiser=quantiser, verifier=_verifier, log=_no_log)
    assert quantiser.calls[0][-2:] == ["--imatrix", str(im)]


def test_a_target_already_there_that_verifies_is_kept_and_not_written_again(tmp_path):
    out = _out(tmp_path)
    (out / "model-Q4_K_M.gguf").write_bytes(b"Q4_K_M")
    quantiser = _Quantiser()
    results = gguf_export.run(gguf_export.plan(_source(tmp_path), out),
                              quantiser=quantiser, verifier=_verifier, log=_no_log)
    assert results[0][2] == "kept"
    assert quantiser.calls == []


def test_a_target_already_there_that_does_not_verify_is_refused_and_left_alone(tmp_path):
    out = _out(tmp_path)
    wrong = out / "model-Q4_K_M.gguf"
    wrong.write_bytes(b"Q8_0")
    quantiser = _Quantiser()
    with pytest.raises(gguf_export.ExportError, match="left alone"):
        gguf_export.run(gguf_export.plan(_source(tmp_path), out),
                        quantiser=quantiser, verifier=_verifier, log=_no_log)
    assert wrong.read_bytes() == b"Q8_0"
    assert quantiser.calls == []


def test_a_target_that_cannot_be_read_is_refused_rather_than_overwritten(tmp_path):
    out = _out(tmp_path)
    (out / "model-Q4_K_M.gguf").write_bytes(b"Q4_K_M")

    def unreadable(path, expect_quant=None):
        raise OSError("disk went away")

    with pytest.raises(gguf_export.ExportError, match="left alone"):
        gguf_export.run(gguf_export.plan(_source(tmp_path), out),
                        quantiser=_Quantiser(), verifier=unreadable, log=_no_log)


def test_a_quantiser_that_exits_non_zero_writes_nothing_and_cleans_up(tmp_path):
    out = _out(tmp_path)
    with pytest.raises(gguf_export.ExportError, match="exited 3"):
        gguf_export.run(gguf_export.plan(_source(tmp_path), out),
                        quantiser=_Quantiser(status=3), verifier=_verifier, log=_no_log)
    assert not (out / "model-Q4_K_M.gguf").exists()
    assert not (out / ".export-Q4_K_M").exists()


def test_a_quantiser_that_raises_is_reported_with_its_cause_and_cleans_up(tmp_path):
    out = _out(tmp_path)
    with pytest.raises(gguf_export.ExportError, match="quantising to Q4_K_M failed") as caught:
        gguf_export.run(gguf_export.plan(_source(tmp_path), out),
                        quantiser=_Quantiser(error=RuntimeError("no binary")),
                        verifier=_verifier, log=_no_log)
    assert isinstance(caught.value.__cause__, RuntimeError)
    assert not (out / ".export-Q4_K_M").exists()


def test_a_staged_file_that_does_not_verify_is_never_renamed_into_place(tmp_path):
    out = _out(tmp_path)

    def picky(path, expect_quant=None):
        raise gguf_io.GGUFError("wrong variant")

    with pytest.raises(gguf_export.ExportError, match="did not verify"):
        gguf_export.run(gguf_export.plan(_source(tmp_path), out),
                        quantiser=_Quantiser(), verifier=picky, log=_no_log)
    assert not (out / "model-Q4_K_M.gguf").exists()
    assert not (out / ".export-Q4_K_M").exists()


def test_a_work_folder_left_by_an_earlier_crash_is_cleared_before_the_write(tmp_path):
    out = _out(tmp_path)
    stale = out / ".export-Q4_K_M"
    stale.mkdir()
    (stale / "partial.gguf").write_bytes(b"half")
    quantiser = _Quantiser()
    gguf_export.run(gguf_export.plan(_source(tmp_path), out),
                    quantiser=quantiser, verifier=_verifier, log=_no_log)
    assert (out / "model-Q4_K_M.gguf").read_bytes() == b"Q4_K_M"
    assert not stale.exists()


def test_the_run_reports_each_step_to_the_log(tmp_path):
    lines = []
    gguf_export.run(gguf_export.plan(_source(tmp_path), _out(tmp_path)),
                    quantiser=_Quantiser(), verifier=_verifier, log=lines.append)
    assert lines == ["export: wrote model-Q4_K_M.gguf as Q4_K_M"]


def test_with_no_stand_ins_the_run_goes_through_quantise_run_and_gguf_verify(tmp_path, monkeypatch):
    seen = {}

    def fake_run(argv, log=print):
        seen["argv"] = list(argv)
        Path(argv[1]).write_bytes(b"Q4_K_M")

    monkeypatch.setattr(quantise, "run", fake_run)
    monkeypatch.setattr(gguf_io, "verify", _verifier)
    out = _out(tmp_path)
    results = gguf_export.run(gguf_export.plan(_source(tmp_path), out), log=_no_log)
    assert seen["argv"][-2:] == ["--type", "Q4_K_M"]
    assert results == [("Q4_K_M", out / "model-Q4_K_M.gguf", "written")]
