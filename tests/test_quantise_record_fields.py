# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The plan 8.1 fields of the `/4` build record: the GPU and container, the Hub identity of the input,
the converter, and the path scrubbing that keeps a machine's folders out of a public record.
"""
import hashlib
import json
from pathlib import Path

from artefacts import needs_binary

from senbonzakura import convert, quantise


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


# ── the GPU and the container ────────────────────────────────────────────────────────────────────

def test_the_host_names_the_gpu_driver_when_there_is_one(tmp_path):
    driver = tmp_path / "version"
    driver.write_text("NVRM version: 550.1  Thu\nGCC version: gcc 13\n", encoding="utf-8")
    host = quantise.host_record(tmp_path / "no-cpuinfo", driver)
    assert host["gpu_driver"] == "NVRM version: 550.1  Thu"
    assert host["gpu_used"] is False, "quantisation is CPU only, and the record must say so"


def test_the_host_says_no_driver_when_the_file_is_absent_or_empty(tmp_path):
    assert quantise.host_record(tmp_path / "x", tmp_path / "absent")["gpu_driver"] is None
    empty = tmp_path / "empty"
    empty.write_text("   \n", encoding="utf-8")
    assert quantise.host_record(tmp_path / "x", empty)["gpu_driver"] is None


def test_the_container_marker_says_whether_the_run_was_containerised(tmp_path):
    marker = tmp_path / ".dockerenv"
    marker.write_text("", encoding="utf-8")
    assert quantise.container_record((str(marker),)) == {"used": True, "image_digest": None}
    assert quantise.container_record((str(tmp_path / "none"),)) == {"used": False, "image_digest": None}


def test_the_environment_record_carries_the_container_field():
    assert quantise.environment_record({})["container"]["image_digest"] is None


# ── the Hub identity of the input ────────────────────────────────────────────────────────────────

def test_a_hub_cache_path_gives_its_repo_and_commit(tmp_path):
    p = tmp_path / "models--acme--tiny-model" / "snapshots" / "abc123" / "model.gguf"
    p.parent.mkdir(parents=True)
    p.write_text("x", encoding="utf-8")
    assert quantise.hub_identity_of(p) == {"repo": "acme/tiny-model", "revision": "abc123"}


def test_a_folder_of_the_cache_gives_its_identity_too(tmp_path):
    folder = tmp_path / "models--acme--tiny" / "snapshots" / "rev9"
    folder.mkdir(parents=True)
    assert quantise.hub_identity_of(folder) == {"repo": "acme/tiny", "revision": "rev9"}


def test_a_path_that_is_not_a_hub_cache_gives_no_identity_rather_than_a_guess(tmp_path):
    assert quantise.hub_identity_of(tmp_path / "my-model" / "model.gguf") is None
    assert quantise.hub_identity_of(tmp_path / "models--onlyorg" / "snapshots") is None
    assert quantise.hub_identity_of(tmp_path / "models----nameless" / "snapshots" / "r") is None
    assert quantise.hub_identity_of(tmp_path / "models--a--b" / "other" / "r") is None


# ── machine paths ────────────────────────────────────────────────────────────────────────────────

def test_only_path_keys_are_reduced_to_names_and_everything_else_is_kept():
    value = {"path": "/a/b/c.gguf", "model": "/x/y", "script": "/s/convert.py", "name": "/keep/me",
             "nested": [{"path": "/z/q"}], "count": 3, "none": None, "absent": {"path": None}}
    assert quantise.without_machine_paths(value) == {
        "path": "c.gguf", "model": "y", "script": "convert.py", "name": "/keep/me",
        "nested": [{"path": "q"}], "count": 3, "none": None, "absent": {"path": None}}


def test_no_converter_block_without_a_conversion():
    assert quantise.converter_block(None) is None
    assert quantise.converter_block({}) is None
    assert quantise.converter_block({"converter": "not a record"}) is None


def test_the_converter_block_names_its_script_and_keeps_the_hash():
    conversion = {"converter": {"script": "/home/someone/convert_hf_to_gguf.py", "script_sha256": "ab" * 32,
                                "gguf_package": "0.18.0"}}
    block = quantise.converter_block(conversion)
    assert block == {"script": "convert_hf_to_gguf.py", "script_sha256": "ab" * 32, "gguf_package": "0.18.0"}


def test_a_carried_receipt_is_scrubbed_of_its_folders(tmp_path):
    """The carried conversion record names the checkpoint's folder. The /4 record must not."""
    receipt = {"source": {"path": str(tmp_path / "private-folder" / "checkpoint")},
               "converter": {"script": str(tmp_path / "private-folder" / "convert.py"), "script_sha256": "f" * 64}}
    scrubbed = quantise.without_machine_paths(receipt)
    assert str(tmp_path) not in json.dumps(scrubbed)
    assert scrubbed == {"source": {"path": "checkpoint"},
                        "converter": {"script": "convert.py", "script_sha256": "f" * 64}}


# ── the converter and the checkpoint's inputs (convert.py) ───────────────────────────────────────

def test_the_converter_identity_hashes_its_script(tmp_path):
    script = tmp_path / "convert_hf_to_gguf.py"
    # Bytes, not text: the identity hashes the file's bytes, and text mode writes CRLF on Windows,
    # so the expected digest must be of the same bytes on every platform.
    script.write_bytes(b"print('convert')\n")
    ident = convert.converter_identity(script)
    assert ident["script_sha256"] == _sha("print('convert')\n")
    assert ident["python"] and isinstance(ident["python"], str)
    assert isinstance(ident["loaded"], dict)


def test_an_unreadable_converter_script_leaves_its_hash_unrecorded(tmp_path):
    ident = convert.converter_identity(tmp_path / "missing.py")
    assert ident["script_sha256"] is None


def test_the_converter_reports_only_the_libraries_that_were_loaded(monkeypatch):
    import sys
    import types
    fake = types.ModuleType("transformers")
    fake.__version__ = "9.9.9"
    monkeypatch.setitem(sys.modules, "transformers", fake)
    ident = convert.converter_identity(Path(__file__))
    assert ident["loaded"]["transformers"] == "9.9.9"


def test_the_checkpoint_files_hash_the_config_and_the_weights_only(tmp_path):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "README.md").write_text("notes", encoding="utf-8")
    inputs = {i["name"]: i for i in convert.checkpoint_files(tmp_path)}
    assert set(inputs) == {"config.json", "model.safetensors"}
    assert inputs["model.safetensors"]["bytes"] == 7
    assert inputs["model.safetensors"]["sha256"] == hashlib.sha256(b"weights").hexdigest()


def test_a_checkpoint_without_a_config_still_lists_its_weights(tmp_path):
    (tmp_path / "model.bin").write_bytes(b"w")
    assert [i["name"] for i in convert.checkpoint_files(tmp_path)] == ["model.bin"]


@needs_binary
def test_a_hub_cached_input_is_named_by_its_repo_and_commit_in_the_record(tmp_path):
    from test_quantise import _tiny_gguf
    model = tmp_path / "models--acme--tiny" / "snapshots" / "rev1" / "m.gguf"
    model.parent.mkdir(parents=True)
    _tiny_gguf(model)
    out = tmp_path / "m-Q4_K_M.gguf"
    assert quantise.run([str(model), str(out), "--type", "Q4_K_M"], log=lambda _m: None) == 0
    rec = json.loads(Path(str(out) + quantise.SIDECAR_SUFFIX).read_text(encoding="utf-8"))
    assert (rec["source"]["repo"], rec["source"]["revision"]) == ("acme/tiny", "rev1")
    assert rec["converter"] is None, "a GGUF this tool did not convert has no converter to name"
    assert str(tmp_path) not in json.dumps(rec)
