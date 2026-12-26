# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The `/4` build record: what a stranger needs to rebuild a quantisation, and the rebuild check.

A record that names a file without saying how to make it again is a receipt, not a reproduction.
These tests pin the fields that make a rebuild possible, and the comparison that says whether a
second build produced the same bytes. Nothing here may write a machine name or a path into the
record, because the record ships beside a public release.
"""
import json
from pathlib import Path

import pytest
from artefacts import needs_binary
from test_quantise import _tiny_gguf

from senbonzakura import quantise
from senbonzakura.quantise import RebuildError


def _fake_record(output, *, schema=quantise.SCHEMA, sha=None):
    """A sidecar beside `output` with only the fields the rebuild check reads."""
    if sha is None:
        sha = quantise._sha256(output)
    rec = {"schema": schema, "output": {"sha256": sha}}
    Path(str(output) + quantise.SIDECAR_SUFFIX).write_text(json.dumps(rec), encoding="utf-8")
    return rec


def _write(path, data):
    path.write_bytes(data)
    return path


# ---- host ---------------------------------------------------------------------------------------

def test_host_record_keeps_the_cpu_and_its_instruction_sets_and_no_machine_name(tmp_path):
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text(
        "processor\t: 0\nmodel name\t: Test CPU 9000\nflags\t\t: fpu sse4_2 avx avx2 bogus fma\n",
        encoding="utf-8")
    host = quantise.host_record(cpuinfo)
    assert host["cpu_model"] == "Test CPU 9000"
    assert host["cpu_flags"] == ["sse4_2", "avx", "avx2", "fma"]
    assert host["threads"] and host["threads"] > 0
    assert host["os"] and host["kernel"] and host["machine"]
    # A public record carries no host name: the fields are the kind of machine, never its name.
    assert set(host) == {"os", "kernel", "machine", "cpu_model", "cpu_flags", "threads", "gpu_used", "gpu_driver"}


def test_host_record_leaves_fields_empty_when_there_is_no_procfs(tmp_path):
    host = quantise.host_record(tmp_path / "absent")
    assert host["cpu_model"] is None
    assert host["cpu_flags"] is None


def test_host_record_with_a_model_but_no_flags_says_flags_are_unknown(tmp_path):
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text("model name\t: Only A Model\n", encoding="utf-8")
    host = quantise.host_record(cpuinfo)
    assert host["cpu_model"] == "Only A Model"
    assert host["cpu_flags"] is None


def test_host_record_reads_flags_before_a_model_line_is_seen(tmp_path):
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text("flags\t: avx\nmodel name\t: Later Model\n", encoding="utf-8")
    host = quantise.host_record(cpuinfo)
    assert host["cpu_flags"] == ["avx"]
    assert host["cpu_model"] == "Later Model"


def test_host_record_keeps_the_first_model_and_flags_it_meets(tmp_path):
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text("model name\t: First\nflags\t: avx\nmodel name\t: Second\nflags\t: fma\n",
                       encoding="utf-8")
    host = quantise.host_record(cpuinfo)
    assert host["cpu_model"] == "First"
    assert host["cpu_flags"] == ["avx"]


def test_host_record_reads_the_real_procfs_on_linux():
    host = quantise.host_record()
    if Path("/proc/cpuinfo").is_file():
        assert host["cpu_model"], "procfs is here, so the model should be read"
    else:
        assert host["cpu_model"] is None


# ---- environment and command line ---------------------------------------------------------------

def test_environment_record_keeps_the_names_and_hides_path_values():
    env = {"GGML_NO_ACCELERATE": "1", "LLAMA_CACHE": "/home/someone/cache", "HOME": "/home/x",
           "LLAMA_ARG_THREADS": "4"}
    rec = quantise.environment_record(env)
    assert rec["variables"] == {"GGML_NO_ACCELERATE": "1", "LLAMA_ARG_THREADS": "4", "LLAMA_CACHE": "<path>"}
    assert set(rec["container"]) == {"used", "image_digest"}


def test_environment_record_reads_the_process_environment_by_default(monkeypatch):
    monkeypatch.setenv("GGML_TEST_SETTING_FOR_RECORD", "on")
    assert quantise.environment_record()["variables"]["GGML_TEST_SETTING_FOR_RECORD"] == "on"


def test_environment_record_is_empty_when_nothing_steers_llama_cpp():
    assert quantise.environment_record({"HOME": "/x", "PATH": "/y"})["variables"] == {}


def test_argv_record_reduces_paths_to_names_and_keeps_flags_exactly():
    argv = ["/opt/build/llama-quantize", "--imatrix", "/work/run/matrix.dat",
            "--tensor-type", "blk.0.attn_q.weight=Q8_0", "/work/in.gguf", "/work/out.gguf",
            "Q4_K_M", "8"]
    assert quantise.argv_record(argv) == [
        "llama-quantize", "--imatrix", "matrix.dat", "--tensor-type", "blk.0.attn_q.weight=Q8_0",
        "in.gguf", "out.gguf", "Q4_K_M", "8"]


# ---- first difference ---------------------------------------------------------------------------

@pytest.mark.parametrize(("a", "b", "want"), [
    (b"0123456789", b"0123456789", None),
    (b"", b"", None),
    (b"0123456789", b"01234X6789", 5),
    (b"aaaabbbb", b"aaaacbbb", 4),
    (b"abc", b"abcdef", 3),
    (b"abcdef", b"abc", 3),
    (b"", b"x", 0),
])
def test_first_difference_locates_the_first_byte_that_differs(tmp_path, a, b, want):
    pa, pb = _write(tmp_path / "a", a), _write(tmp_path / "b", b)
    assert quantise.first_difference(pa, pb, chunk=4) == want


def test_first_difference_reads_the_default_chunk_too(tmp_path):
    big = bytes(range(256)) * 5000
    changed = big[:700_000] + b"\xff" + big[700_001:]
    pa, pb = _write(tmp_path / "a", big), _write(tmp_path / "b", changed)
    assert quantise.first_difference(pa, pb) == 700_000


# ---- the rebuild check --------------------------------------------------------------------------

def test_a_rebuild_identical_to_the_output_is_recorded_as_identical(tmp_path):
    out = _write(tmp_path / "m.gguf", b"same bytes")
    _fake_record(out)
    again = _write(tmp_path / "again.gguf", b"same bytes")
    lines = []
    rec = quantise.record_rebuild(out, again, log=lines.append)
    assert rec["identical"] is True
    assert rec["first_difference"] is None
    assert rec["rebuilt_sha256"] == rec["output_sha256"] == quantise._sha256(out)
    assert rec["rebuilt_bytes"] == len(b"same bytes")
    assert any("byte for byte" in m for m in lines)
    stored = json.loads(Path(str(out) + quantise.SIDECAR_SUFFIX).read_text(encoding="utf-8"))
    assert stored["rebuild"]["identical"] is True


def test_a_rebuild_that_differs_is_recorded_with_where_it_parts(tmp_path):
    out = _write(tmp_path / "m.gguf", b"0123456789")
    _fake_record(out)
    other = _write(tmp_path / "other.gguf", b"012x456789")
    lines = []
    rec = quantise.record_rebuild(out, other, log=lines.append)
    assert rec["identical"] is False
    assert rec["first_difference"] == 3
    assert rec["rebuilt_sha256"] != rec["output_sha256"]
    assert any("DIFFERS" in m and "byte 3" in m for m in lines)
    stored = json.loads(Path(str(out) + quantise.SIDECAR_SUFFIX).read_text(encoding="utf-8"))
    assert stored["rebuild"]["first_difference"] == 3


def test_a_rebuild_with_no_record_is_refused_with_the_way_out(tmp_path):
    out = _write(tmp_path / "m.gguf", b"x")
    other = _write(tmp_path / "o.gguf", b"x")
    with pytest.raises(RebuildError, match="Quantise"):
        quantise.record_rebuild(out, other)


def test_a_record_that_is_not_json_is_refused(tmp_path):
    out = _write(tmp_path / "m.gguf", b"x")
    Path(str(out) + quantise.SIDECAR_SUFFIX).write_text("{not json", encoding="utf-8")
    with pytest.raises(RebuildError, match="no readable build record"):
        quantise.record_rebuild(out, _write(tmp_path / "o.gguf", b"x"))


def test_a_record_from_an_older_schema_is_refused_rather_than_patched(tmp_path):
    out = _write(tmp_path / "m.gguf", b"x")
    _fake_record(out, schema="senbonzakura-quantisation/3")
    with pytest.raises(RebuildError, match="no rebuild field"):
        quantise.record_rebuild(out, _write(tmp_path / "o.gguf", b"x"))


def test_a_rebuild_written_over_the_output_itself_is_refused(tmp_path):
    out = _write(tmp_path / "m.gguf", b"x")
    _fake_record(out)
    with pytest.raises(RebuildError, match="the output itself"):
        quantise.record_rebuild(out, out)


def test_a_record_with_no_output_hash_is_refused(tmp_path):
    out = _write(tmp_path / "m.gguf", b"x")
    Path(str(out) + quantise.SIDECAR_SUFFIX).write_text(
        json.dumps({"schema": quantise.SCHEMA, "output": {}}), encoding="utf-8")
    with pytest.raises(RebuildError, match="no output sha256"):
        quantise.record_rebuild(out, _write(tmp_path / "o.gguf", b"x"))


def test_an_output_that_changed_since_it_was_recorded_is_refused(tmp_path):
    out = _write(tmp_path / "m.gguf", b"x")
    _fake_record(out, sha="0" * 64)
    with pytest.raises(RebuildError, match="no longer matches its record"):
        quantise.record_rebuild(out, _write(tmp_path / "o.gguf", b"x"))


def test_a_missing_rebuilt_file_is_refused_with_its_reason(tmp_path):
    out = _write(tmp_path / "m.gguf", b"x")
    _fake_record(out)
    with pytest.raises(RebuildError, match="could not read a file"):
        quantise.record_rebuild(out, tmp_path / "never-built.gguf")


def test_a_rebuild_result_that_cannot_be_written_is_refused_loudly(tmp_path, monkeypatch):
    out = _write(tmp_path / "m.gguf", b"x")
    _fake_record(out)

    def refuse(_path):
        raise OSError("disk full")

    monkeypatch.setattr(quantise, "atomic_write", refuse)
    with pytest.raises(RebuildError, match="not recorded"):
        quantise.record_rebuild(out, _write(tmp_path / "o.gguf", b"x"))


# ---- a real quantisation, rebuilt -----------------------------------------------------------------

@needs_binary
def test_a_real_quantisation_records_everything_a_rebuild_needs_and_no_path(tmp_path):
    src = tmp_path / "m.gguf"
    _tiny_gguf(src)
    out = tmp_path / "m-Q4_K_M.gguf"
    assert quantise.run([str(src), str(out), "--type", "Q4_K_M"], log=lambda _m: None) == 0

    text = Path(str(out) + quantise.SIDECAR_SUFFIX).read_text(encoding="utf-8")
    rec = json.loads(text)
    assert rec["schema"] == "senbonzakura-quantisation/4"
    assert rec["rebuild"] is None, "nothing has been compared yet, and the record must say so"
    assert rec["argv"][0] == "llama-quantize" and rec["argv"][-1] == "Q4_K_M"
    assert "host" in rec and "environment" in rec
    # A release record ships beside the file: no folder the operator used may appear in it, and
    # the quantiser is named by its file name (its sha256 identifies it exactly).
    assert str(tmp_path) not in text
    assert rec["quantiser"]["path"] == "llama-quantize"
    assert "/" not in rec["quantiser"]["path"]

    rebuilt = tmp_path / "rebuilt" / "m-Q4_K_M.gguf"
    rebuilt.parent.mkdir()
    rebuilt.write_bytes(out.read_bytes())
    result = quantise.record_rebuild(out, rebuilt, log=lambda _m: None)
    assert result["identical"] is True
    assert json.loads(
        Path(str(out) + quantise.SIDECAR_SUFFIX).read_text(encoding="utf-8"))["rebuild"]["identical"]
