# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""`convert`'s own branches, with real files, and `run` end to end against a stand-in converter.

WHAT IS REAL AND WHAT IS NOT. Every checkpoint, header, index and config here is a real file on disk, and
the header and tied-head functions read them for real. The one thing that is stood in for is the vendored
converter: `find_script` returns a file this test writes, and `subprocess.Popen` is replaced for the call
that starts it, so the conversion's own output is what each test says it is. Nothing here needs the packed
converter, so none of it is skipped when that is absent (test_convert.py gates its run tests on it, and
these do not).

The pickle refusal is covered in test_pickle_only_convert.py; this file is about the rest of convert.
"""

from __future__ import annotations

import json
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from senbonzakura import convert, gguf_io
from senbonzakura.convert import ConvertError

VOCAB, HIDDEN = 8, 4


def _checkpoint(d, *, arch="Qwen3ForCausalLM", tie=None, head=None, extra=None, template=None):
    """A real safetensors checkpoint. `head` is None, "same" (a duplicate) or "different" (a contradiction)."""
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    embed = rng.standard_normal((VOCAB, HIDDEN), dtype=np.float32)
    tensors = {convert.TIED_EMBED: embed}
    if head == "same":
        tensors[convert.TIED_HEAD] = embed.copy()
    elif head == "different":
        tensors[convert.TIED_HEAD] = embed + 1.0
    save_file(tensors, str(d / "model.safetensors"), metadata={"format": "pt"})
    cfg = {"architectures": [arch], "model_type": "qwen3", "hidden_size": HIDDEN}
    if tie is not None:
        cfg["tie_word_embeddings"] = tie
    cfg.update(extra or {})
    (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    if template is not None:
        (d / "chat_template.jinja").write_text(template, encoding="utf-8")
    return d


def _header_bytes(entries):
    body = json.dumps(entries).encode()
    body += b" " * ((8 - len(body) % 8) % 8)
    return struct.pack("<Q", len(body)) + body


# ── small readers ────────────────────────────────────────────────────────────────

def test_the_converter_said_why_names_where_to_look_both_ways():
    assert "--verbose" in convert.where_the_converter_said_why(True)
    quiet = convert.where_the_converter_said_why(False)
    assert "suppressed" in quiet and "--verbose" in quiet


def test_the_record_sits_beside_its_output(tmp_path):
    assert convert.record_path(tmp_path / "m.gguf") == Path(str(tmp_path / "m.gguf") + convert.RECORD_SUFFIX)


def test_weight_files_takes_safetensors_and_bin_and_nothing_else(tmp_path):
    for name in ("b.safetensors", "a.bin", "c.json", "d.gguf"):
        (tmp_path / name).write_bytes(b"")
    (tmp_path / "sub.safetensors").mkdir()
    assert [p.name for p in convert.weight_files(tmp_path)] == ["a.bin", "b.safetensors"]


# ── the prompt format ───────────────────────────────────────────────────────────

def test_a_jinja_template_file_says_the_checkpoint_declares_one(tmp_path):
    d = _checkpoint(tmp_path / "m", template="{{ messages }}")
    assert convert.source_chat_template(d) is True


def test_an_empty_jinja_file_falls_through_to_the_tokeniser_config(tmp_path):
    d = _checkpoint(tmp_path / "m", template="   \n")
    (d / "tokenizer_config.json").write_text(json.dumps({"chat_template": "{{ x }}"}), encoding="utf-8")
    assert convert.source_chat_template(d) is True


def test_a_json_template_file_with_the_key_says_true(tmp_path):
    d = _checkpoint(tmp_path / "m")
    (d / "chat_template.json").write_text(json.dumps({"chat_template": "{{ x }}"}), encoding="utf-8")
    assert convert.source_chat_template(d) is True


def test_a_json_template_file_without_the_key_is_not_an_answer_yet(tmp_path):
    d = _checkpoint(tmp_path / "m")
    (d / "chat_template.json").write_text(json.dumps({"other": 1}), encoding="utf-8")
    assert convert.source_chat_template(d) is None


def test_a_json_template_file_that_is_not_json_is_unknown(tmp_path):
    d = _checkpoint(tmp_path / "m")
    (d / "chat_template.json").write_text("{not json", encoding="utf-8")
    assert convert.source_chat_template(d) is None


def test_a_template_file_that_is_not_text_is_unknown(tmp_path):
    d = _checkpoint(tmp_path / "m")
    (d / "chat_template.jinja").write_bytes(b"\xff\xfe\x00bad")
    assert convert.source_chat_template(d) is None


def test_a_tokeniser_config_without_a_template_says_false(tmp_path):
    d = _checkpoint(tmp_path / "m")
    (d / "tokenizer_config.json").write_text(json.dumps({"model_max_length": 8}), encoding="utf-8")
    assert convert.source_chat_template(d) is False


@pytest.mark.parametrize("body", ["not json", json.dumps(["a", "list"])])
def test_an_unusable_tokeniser_config_is_unknown_not_false(tmp_path, body):
    d = _checkpoint(tmp_path / "m")
    (d / "tokenizer_config.json").write_text(body, encoding="utf-8")
    assert convert.source_chat_template(d) is None


def test_a_checkpoint_that_says_nothing_about_templates_is_unknown(tmp_path):
    d = _checkpoint(tmp_path / "m")
    assert convert.source_chat_template(d) is None


def test_chat_template_lost_names_the_key_when_the_template_did_not_survive(tmp_path):
    d = _checkpoint(tmp_path / "m", template="{{ x }}")
    sentence = convert.chat_template_lost(d, {"metadata": {}})
    assert sentence is not None and gguf_io.CHAT_TEMPLATE_KEY in sentence


def test_chat_template_lost_is_quiet_when_the_template_survived(tmp_path, monkeypatch):
    d = _checkpoint(tmp_path / "m", template="{{ x }}")
    monkeypatch.setattr(convert.gguf_io, "has_chat_template", lambda header: True)
    assert convert.chat_template_lost(d, {}) is None


def test_chat_template_lost_is_quiet_when_the_source_has_no_template(tmp_path):
    d = _checkpoint(tmp_path / "m")
    assert convert.chat_template_lost(d, {}) is None


# ── the conversion record ───────────────────────────────────────────────────────

def test_a_conversion_record_is_written_beside_the_output(tmp_path):
    out = tmp_path / "o.gguf"
    path = convert.write_conversion_record(out, {"record": convert.RECORD_KIND}, log=lambda _m: None)
    assert path == convert.record_path(out)
    assert json.loads(path.read_text(encoding="utf-8")) == {"record": convert.RECORD_KIND}


def test_an_unwritable_record_never_fails_the_conversion(tmp_path):
    messages = []
    blocker = tmp_path / "blocker"
    blocker.write_bytes(b"a file where the output's directory should be")
    out = blocker / "o.gguf"
    assert convert.write_conversion_record(out, {"a": 1}, log=messages.append) is None
    assert any("could not be written" in m and "the GGUF is fine" in m for m in messages)


# ── the stand-in converter's own answers ──────────────────────────────────────

def _script(tmp_path, body):
    script = tmp_path / "convert_stand_in.py"
    script.write_text(body, encoding="utf-8")
    return script


def test_supported_architectures_reads_the_names_and_the_modules_that_failed(tmp_path):
    script = _script(tmp_path, (
        "import sys\n"
        "print('- Qwen3ForCausalLM')\n"
        "print('- LlamaForCausalLM')\n"
        "print('failed to load model module ggml.bad_arch: ImportError')\n"
    ))
    names, broken, died = convert.supported_architectures(script)
    assert names == {"Qwen3ForCausalLM", "LlamaForCausalLM"}
    assert broken == ["ggml.bad_arch"]
    assert died is None


def test_a_converter_that_dies_with_no_names_says_how(tmp_path):
    script = _script(tmp_path, "import sys\nprint('Traceback: no torch', file=sys.stderr)\nsys.exit(3)\n")
    names, _broken, died = convert.supported_architectures(script)
    assert names == set()
    assert died is not None and "no torch" in died


def test_a_converter_that_dies_silently_says_its_exit_code(tmp_path):
    script = _script(tmp_path, "import sys\nsys.exit(5)\n")
    _names, _broken, died = convert.supported_architectures(script)
    assert died == "exited 5 with no output"


# ── the pre-flight, branch by branch ────────────────────────────────────────────

@pytest.fixture
def stand_in(monkeypatch, tmp_path):
    script = _script(tmp_path, "")
    monkeypatch.setattr(convert, "find_script", lambda _n: script)
    monkeypatch.setattr(convert, "supported_architectures", lambda _s, **k: ({"Qwen3ForCausalLM"}, [], None))
    return script


def test_the_output_may_not_be_the_model_directory(tmp_path, stand_in):
    d = _checkpoint(tmp_path / "m")
    with pytest.raises(ConvertError, match="is the model directory"):
        convert.preflight(d, d, force=True, skip_arch_check=True)


def test_an_existing_output_needs_force(tmp_path, stand_in):
    d = _checkpoint(tmp_path / "m")
    out = tmp_path / "o.gguf"
    out.write_bytes(b"x")
    with pytest.raises(ConvertError, match="Pass --force"):
        convert.preflight(d, out, force=False, skip_arch_check=True)


def test_an_index_that_escapes_the_directory_is_refused_before_anything_reads_it(tmp_path, stand_in):
    d = _checkpoint(tmp_path / "m")
    (d / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "../../elsewhere.safetensors"}}), encoding="utf-8")
    with pytest.raises(ConvertError):
        convert.preflight(d, tmp_path / "o.gguf", force=True, skip_arch_check=True)


def test_a_module_that_failed_to_import_is_a_broken_vendoring(tmp_path, monkeypatch, stand_in):
    d = _checkpoint(tmp_path / "m")
    monkeypatch.setattr(convert, "supported_architectures",
                        lambda _s, **k: ({"Qwen3ForCausalLM"}, ["ggml.bad"], None))
    with pytest.raises(ConvertError, match="broken vendoring"):
        convert.preflight(d, tmp_path / "o.gguf", force=True, skip_arch_check=False)


def test_a_converter_that_died_is_reported_with_its_last_words(tmp_path, monkeypatch, stand_in):
    d = _checkpoint(tmp_path / "m")
    monkeypatch.setattr(convert, "supported_architectures", lambda _s, **k: (set(), [], "no torch installed"))
    with pytest.raises(ConvertError, match="no torch installed"):
        convert.preflight(d, tmp_path / "o.gguf", force=True, skip_arch_check=False)


def test_an_architecture_the_pinned_converter_lacks_is_refused_by_name(tmp_path, monkeypatch, stand_in):
    d = _checkpoint(tmp_path / "m", arch="NovelForCausalLM")
    with pytest.raises(ConvertError, match="does not support NovelForCausalLM"):
        convert.preflight(d, tmp_path / "o.gguf", force=True, skip_arch_check=False)


# ── tied heads ─────────────────────────────────────────────────────────────────

def test_a_safetensors_header_that_is_too_short_is_refused(tmp_path):
    p = tmp_path / "s.safetensors"
    p.write_bytes(b"abc")
    with pytest.raises(ConvertError, match="too short"):
        convert.safetensors_header(p)


def test_an_implausible_header_length_is_refused(tmp_path):
    p = tmp_path / "s.safetensors"
    p.write_bytes(struct.pack("<Q", 1 << 40) + b"{}")
    with pytest.raises(ConvertError, match="implausible header"):
        convert.safetensors_header(p)


def test_a_tied_head_check_on_a_directory_with_no_safetensors_is_absent(tmp_path):
    d = tmp_path / "bin-only"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"tie_word_embeddings": True}), encoding="utf-8")
    (d / "pytorch_model.bin").write_bytes(b"")
    verdict, _shard, detail = convert.tied_head_state(d)
    assert verdict == "absent" and "no safetensors shards" in detail


def test_a_tied_head_check_on_an_unreadable_shard_is_absent_not_a_crash(tmp_path):
    d = _checkpoint(tmp_path / "m", tie=True, head="same")
    (d / "model.safetensors").write_bytes(b"garbage that is not a header at all")
    verdict, _shard, detail = convert.tied_head_state(d)
    assert verdict == "absent" and "not readable as safetensors" in detail


def test_a_duplicate_head_is_redundant_and_the_view_drops_it(tmp_path):
    d = _checkpoint(tmp_path / "m", tie=True, head="same")
    verdict, shard, _detail = convert.tied_head_state(d)
    assert verdict == "redundant" and shard is not None
    work = tmp_path / "view"
    view = convert.without_tied_head(d, work, shard, log=lambda _m: None)
    assert view == work
    from safetensors import safe_open
    with safe_open(str(view / "model.safetensors"), framework="np") as f:
        names = set(f.keys())  # a safetensors handle has keys() but is not itself a container
        assert convert.TIED_HEAD not in names and convert.TIED_EMBED in names


def test_dropping_a_head_that_is_not_there_is_refused(tmp_path):
    d = _checkpoint(tmp_path / "m", tie=True, head=None)
    with pytest.raises(ConvertError, match="does not hold"):
        convert.without_tied_head(d, tmp_path / "view", d / "model.safetensors", log=lambda _m: None)


def test_a_truncated_shard_stops_the_copy_with_a_plain_error(tmp_path):
    d = _checkpoint(tmp_path / "m", tie=True, head="same")
    data = (d / "model.safetensors").read_bytes()
    (d / "model.safetensors").write_bytes(data[:-40])
    with pytest.raises(ConvertError):
        convert.without_tied_head(d, tmp_path / "view", d / "model.safetensors", log=lambda _m: None)


def test_a_view_of_an_index_without_a_total_size_still_rewrites_the_weight_map(tmp_path):
    d = _checkpoint(tmp_path / "m", tie=True, head="same")
    (d / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {convert.TIED_EMBED: "model.safetensors", convert.TIED_HEAD: "model.safetensors"}}),
        encoding="utf-8")
    verdict, shard, _ = convert.tied_head_state(d)
    assert verdict == "redundant"
    view = convert.without_tied_head(d, tmp_path / "view", shard, log=lambda _m: None)
    doc = json.loads((view / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert convert.TIED_HEAD not in doc["weight_map"]


def _shard(path, payload):
    """A safetensors-shaped file: an 8-byte header length, an 8-byte header, then the data."""
    path.write_bytes(struct.pack("<Q", 8) + b"{}      " + payload)
    return path


def test_raw_bytes_equal_reports_the_first_byte_that_differs(tmp_path):
    a = _shard(tmp_path / "a", b"\x00\x01\x02\x03")
    b = _shard(tmp_path / "b", b"\x00\x01\x09\x03")
    entry = {"data_offsets": [0, 4]}
    assert convert.raw_bytes_equal(a, entry, b, entry, chunk=8) == (False, 2)


def test_raw_bytes_equal_says_yes_when_the_bytes_match(tmp_path):
    a = _shard(tmp_path / "a", b"same")
    b = _shard(tmp_path / "b", b"same")
    entry = {"data_offsets": [0, 4]}
    assert convert.raw_bytes_equal(a, entry, b, entry, chunk=2) == (True, None)


def test_raw_bytes_equal_refuses_a_file_that_is_too_short_for_its_claim(tmp_path):
    a = _shard(tmp_path / "a", b"ab")
    b = _shard(tmp_path / "b", b"abcd")
    with pytest.raises(ConvertError, match="ended before its header"):
        convert.raw_bytes_equal(a, {"data_offsets": [0, 4]}, b, {"data_offsets": [0, 4]}, chunk=8)


def test_mtp_layers_reads_the_declared_count(tmp_path):
    assert convert.mtp_layers({convert.MTP_LAYERS_KEY: 2}) == 2
    assert not convert.mtp_layers({})


# ── run, end to end against a stand-in converter ────────────────────────────────

class _FakeProc:
    def __init__(self, rc, prints):
        self.returncode = rc
        self.stdout = iter([f"{line}\n" for line in prints])

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


class _Converter:
    """Stands in for `subprocess.Popen` for the converter call only. Anything else is the real Popen."""

    def __init__(self, rc=0, write=b"GGUF" + b"\0" * 64, prints=()):
        self.rc, self.write, self.prints = rc, write, list(prints)
        self.calls = []
        self._real = subprocess.Popen

    def __call__(self, argv, **kw):
        if "--outfile" not in argv:
            return self._real(argv, **kw)
        self.calls.append(argv)
        if self.write is not None:
            Path(argv[argv.index("--outfile") + 1]).write_bytes(self.write)
        return _FakeProc(self.rc, self.prints)


def _header(**over):
    h = {"file_type": "BF16", "tensor_count": 3, "architecture": "qwen3"}
    h.update(over)
    return h


@pytest.fixture
def run_env(monkeypatch, stand_in):
    monkeypatch.setattr(convert.gguf_io, "verify", lambda *a, **k: _header())

    def install(ran):
        monkeypatch.setattr(convert.subprocess, "Popen", ran)
        return ran
    return install


def test_a_successful_run_verifies_writes_the_record_and_says_so(tmp_path, run_env):
    d = _checkpoint(tmp_path / "m")
    out = tmp_path / "o.gguf"
    ran = run_env(_Converter())
    msgs = []
    assert convert.run([str(d), str(out)], log=msgs.append) == 0
    assert "--outtype" in ran.calls[0] and "bf16" in ran.calls[0]
    assert any("verified: BF16" in m for m in msgs)
    assert any("conversion record" in m for m in msgs)
    assert convert.record_path(out).is_file()


def test_a_converter_that_exits_non_zero_leaves_nothing_behind(tmp_path, run_env):
    d = _checkpoint(tmp_path / "m")
    out = tmp_path / "o.gguf"
    run_env(_Converter(rc=3, prints=["fatal: bad tensor", "more detail"]))
    msgs = []
    with pytest.raises(SystemExit, match="exited 3") as caught:
        convert.run([str(d), str(out)], log=msgs.append)
    assert "bad tensor" in str(caught.value) and "--verbose" in str(caught.value)
    assert not out.exists()
    assert any("removed the partial" in m for m in msgs)


def test_an_output_that_does_not_verify_is_kept_for_inspection(tmp_path, monkeypatch, run_env):
    d = _checkpoint(tmp_path / "m")
    out = tmp_path / "o.gguf"

    def refuse(*a, **k):
        raise gguf_io.GGUFError("tensor count is wrong")

    monkeypatch.setattr(convert.gguf_io, "verify", refuse)
    run_env(_Converter())
    with pytest.raises(SystemExit, match="does not verify"):
        convert.run([str(d), str(out)], log=lambda _m: None)
    assert out.exists(), "a file that fails verification is left for inspection, not deleted"


def test_a_nextn_checkpoint_is_converted_with_no_mtp_and_says_so(tmp_path, run_env):
    d = _checkpoint(tmp_path / "m", extra={convert.MTP_LAYERS_KEY: 1})
    ran = run_env(_Converter())
    msgs = []
    convert.run([str(d), str(tmp_path / "o.gguf")], log=msgs.append)
    assert "--no-mtp" in ran.calls[0]
    assert any("--no-mtp" in m for m in msgs)


def test_the_temp_file_option_reaches_the_converter(tmp_path, run_env):
    d = _checkpoint(tmp_path / "m")
    ran = run_env(_Converter())
    convert.run([str(d), str(tmp_path / "o.gguf"), "--use-temp-file"], log=lambda _m: None)
    assert "--use-temp-file" in ran.calls[0]


def test_a_redundant_head_is_converted_from_a_view_that_is_removed_afterwards(tmp_path, run_env):
    d = _checkpoint(tmp_path / "m", tie=True, head="same")
    ran = run_env(_Converter())
    msgs = []
    convert.run([str(d), str(tmp_path / "o.gguf")], log=msgs.append)
    source_arg = ran.calls[0][2]
    assert source_arg != str(d)
    assert Path(source_arg).name == "m", "the view keeps the source's own directory name"
    assert not Path(source_arg).exists(), "the view is removed on every path"


def test_keeping_a_redundant_head_is_honoured_and_says_so(tmp_path, run_env):
    d = _checkpoint(tmp_path / "m", tie=True, head="same")
    ran = run_env(_Converter())
    msgs = []
    convert.run([str(d), str(tmp_path / "o.gguf"), "--keep-tied-head"], log=msgs.append)
    assert ran.calls[0][2] == str(d)
    assert any("--keep-tied-head was given" in m for m in msgs)


def test_a_contradictory_head_stops_the_conversion_rather_than_choosing(tmp_path, run_env):
    d = _checkpoint(tmp_path / "m", tie=True, head="different")
    ran = run_env(_Converter())
    with pytest.raises(SystemExit, match=r"contradicts|disagree"):
        convert.run([str(d), str(tmp_path / "o.gguf")], log=lambda _m: None)
    assert ran.calls == [], "the converter is never started on a contradiction"


def test_a_lost_chat_template_is_reported_in_the_run(tmp_path, run_env):
    d = _checkpoint(tmp_path / "m", template="{{ x }}")
    run_env(_Converter())
    msgs = []
    convert.run([str(d), str(tmp_path / "o.gguf")], log=msgs.append)
    assert any("declares a chat template" in m for m in msgs)


def test_a_quantise_step_is_chained_with_its_prune_default(tmp_path, monkeypatch, run_env):
    from senbonzakura import quantise

    d = _checkpoint(tmp_path / "m")
    run_env(_Converter())
    seen = []

    def fake_quantise(argv, log=print):
        seen.append(argv)
        return 0

    monkeypatch.setattr(quantise, "run", fake_quantise)
    assert convert.run([str(d), str(tmp_path / "o.gguf"), "--quantise", "Q4_K_M"], log=lambda _m: None) == 0
    assert "--prune-source" in seen[0] and "Q4_K_M" in seen[0]


def test_a_failing_quantise_step_returns_its_code(tmp_path, monkeypatch, run_env):
    from senbonzakura import quantise

    d = _checkpoint(tmp_path / "m")
    run_env(_Converter())
    monkeypatch.setattr(quantise, "run", lambda argv, log=print: 4)
    assert convert.run([str(d), str(tmp_path / "o.gguf"), "--quantise", "Q4_K_M"], log=lambda _m: None) == 4


def test_a_refused_preflight_is_a_plain_exit_before_the_converter_starts(tmp_path, run_env):
    d = _checkpoint(tmp_path / "m")
    ran = run_env(_Converter())
    out = tmp_path / "o.gguf"
    out.write_bytes(b"x")
    with pytest.raises(SystemExit, match="cannot convert"):
        convert.run([str(d), str(out)], log=lambda _m: None)
    assert ran.calls == []
