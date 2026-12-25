"""An importance matrix beside the source is reused when its sidecar shows it matches, and refused with a reason otherwise.

Found 2026-12-25: a second K-quant from the same F16 file was refused with "exists. Pass --force", so the matrix
could only be reused by hand.
"""

import argparse
import json
from pathlib import Path

import pytest

from senbonzakura import imatrix, quantise

TEXT = "the calibration text\nsecond line\n"


def _sidecar(out, *, model, text_sha=None, chunks=64, calibration=None):
    calib = calibration if calibration is not None else (
        {"source": "file", "path": "/x/cal.txt", "bytes": len(TEXT), **({"text_sha256": text_sha} if text_sha else {})})
    side = Path(str(out) + imatrix.SIDECAR_SUFFIX)
    side.write_text(json.dumps({"schema": "senbonzakura-imatrix/1", "model": str(Path(model).resolve()),
                                "architecture": "qwen3", "chunks": chunks, "calibration": calib}), encoding="utf-8")


@pytest.fixture
def world(tmp_path):
    model = tmp_path / "model-F16.gguf"
    model.write_bytes(b"not read here")
    cal = tmp_path / "cal.txt"
    cal.write_text(TEXT, encoding="utf-8")
    out = model.with_suffix(".imatrix")
    out.write_bytes(b"matrix")
    return {"model": model, "cal": cal, "out": out, "sha": imatrix._text_digest(TEXT)}


def test_a_matrix_from_the_same_model_text_and_chunks_is_reusable(world):
    _sidecar(world["out"], model=world["model"], text_sha=world["sha"])
    assert imatrix.reusable(world["out"], model=world["model"], path=str(world["cal"]), chunks=64) == (True, None)


def test_a_matrix_with_no_sidecar_is_refused_with_that_reason(world):
    ok, why = imatrix.reusable(world["out"], model=world["model"], path=str(world["cal"]), chunks=64)
    assert ok is False and "no calibration sidecar" in why


def test_a_sidecar_that_predates_the_recorded_hash_is_refused(world):
    _sidecar(world["out"], model=world["model"], text_sha=None)
    ok, why = imatrix.reusable(world["out"], model=world["model"], path=str(world["cal"]), chunks=64)
    assert ok is False and "predates" in why


def test_different_calibration_text_is_refused(world):
    _sidecar(world["out"], model=world["model"], text_sha="0" * 64)
    ok, why = imatrix.reusable(world["out"], model=world["model"], path=str(world["cal"]), chunks=64)
    assert ok is False and "different text" in why


def test_different_chunks_are_refused(world):
    _sidecar(world["out"], model=world["model"], text_sha=world["sha"], chunks=128)
    ok, why = imatrix.reusable(world["out"], model=world["model"], path=str(world["cal"]), chunks=64)
    assert ok is False and "128 chunks" in why


def test_a_matrix_for_another_model_is_refused(world, tmp_path):
    other = tmp_path / "other-F16.gguf"
    other.write_bytes(b"x")
    _sidecar(world["out"], model=other, text_sha=world["sha"])
    ok, why = imatrix.reusable(world["out"], model=world["model"], path=str(world["cal"]), chunks=64)
    assert ok is False and "different model file" in why


def test_the_file_calibration_provenance_records_its_text_hash(world):
    text, prov = imatrix.calibration_text(path=str(world["cal"]))
    assert prov["text_sha256"] == imatrix._text_digest(text) == world["sha"]


def test_quantise_reuses_a_matching_matrix_instead_of_refusing(world):
    _sidecar(world["out"], model=world["model"], text_sha=world["sha"], chunks=imatrix.DEFAULT_CHUNKS)
    a = argparse.Namespace(source=str(world["model"]), force=False, imatrix_corpus=None,
                           imatrix_file=str(world["cal"]), imatrix_chunks=None)
    lines = []
    assert quantise._computed_imatrix(a, log=lines.append) == world["out"]
    assert any("reusing" in ln for ln in lines)


def test_quantise_refuses_a_non_matching_matrix_with_the_reason_and_both_ways_out(world):
    _sidecar(world["out"], model=world["model"], text_sha=None)
    a = argparse.Namespace(source=str(world["model"]), force=False, imatrix_corpus=None,
                           imatrix_file=str(world["cal"]), imatrix_chunks=None)
    with pytest.raises(SystemExit, match="cannot be reused.*--force.*--imatrix"):
        quantise._computed_imatrix(a, log=lambda m: None)


# ---------------------------------------------- computing the matrix (run), with the binary stubbed


def _stub_compute(monkeypatch, *, exit_code=0, write=True):
    """Stub the header check, the binary lookup and the llama-imatrix process; the stub writes the matrix."""
    calls = []
    monkeypatch.setattr(imatrix, "preflight", lambda model, out, *, force: {"file_type": "F16", "architecture": "qwen3"})
    monkeypatch.setattr(imatrix, "find_binary", lambda name, log=print: (Path("/fake/llama-imatrix"), "vendored"))

    def fake_run(argv, check=False):
        calls.append(argv)
        out = Path(argv[argv.index("-o") + 1])
        if write and exit_code == 0:
            out.write_bytes(b"matrix")
        return argparse.Namespace(returncode=exit_code)

    monkeypatch.setattr(imatrix.subprocess, "run", fake_run)
    return calls


def test_run_writes_the_matrix_and_the_sidecar_that_records_its_calibration(world, monkeypatch, tmp_path):
    calls = _stub_compute(monkeypatch)
    out = tmp_path / "fresh.imatrix"
    lines = []
    code = imatrix.run([str(world["model"]), "-o", str(out), "--file", str(world["cal"]), "--chunks", "64"],
                       log=lines.append)
    assert code == 0
    assert out.read_bytes() == b"matrix"
    side = json.loads(Path(str(out) + imatrix.SIDECAR_SUFFIX).read_text(encoding="utf-8"))
    assert side["chunks"] == 64 and side["calibration"]["source"] == "file"
    assert "64" in calls[0][calls[0].index("--chunks") + 1]


def test_a_failed_matrix_run_writes_nothing_and_says_so(world, monkeypatch, tmp_path):
    _stub_compute(monkeypatch, exit_code=3, write=False)
    out = tmp_path / "failed.imatrix"
    with pytest.raises(SystemExit, match="llama-imatrix exited 3.*Nothing usable was written"):
        imatrix.run([str(world["model"]), "-o", str(out), "--file", str(world["cal"])], log=lambda m: None)
    assert not out.exists()
    assert not Path(str(out) + imatrix.SIDECAR_SUFFIX).exists()


def test_a_missing_binary_is_refused_with_its_reason(world, monkeypatch, tmp_path):
    monkeypatch.setattr(imatrix, "preflight", lambda model, out, *, force: {"file_type": "F16", "architecture": "qwen3"})

    def no_binary(name, log=print):
        raise imatrix.VendorError("no llama-imatrix binary for this platform")

    monkeypatch.setattr(imatrix, "find_binary", no_binary)
    with pytest.raises(SystemExit, match="no llama-imatrix binary"):
        imatrix.run([str(world["model"]), "-o", str(tmp_path / "x.imatrix"), "--file", str(world["cal"])],
                    log=lambda m: None)
