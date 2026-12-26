# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The GGUF runner's provenance names files, never the folders they sit in.

The provenance is written into result files that travel with a public card, so a folder the
operator used is a leak. The sha256 next to each name identifies the file exactly.
"""
import subprocess

from test_quantise import _tiny_gguf

from senbonzakura import ggufrun


def test_the_binary_identity_names_the_binary_and_not_its_folder(tmp_path, monkeypatch):
    exe = tmp_path / "private-folder" / "llama-server"
    exe.parent.mkdir()
    exe.write_bytes(b"#!/bin/sh\n")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(
        a[0], 0, "version: 0.4.1-dev (build 11046, commit 60081bb2b)\n", ""))
    monkeypatch.setattr("senbonzakura.quantise.pinned_tag", lambda: "b11046")
    ident = ggufrun.server_identity(exe, "vendored", log=lambda *_: None)
    assert ident["path"] == "llama-server"
    assert str(tmp_path) not in str(ident)
    assert len(ident["sha256"]) == 64


def test_the_model_identity_names_the_model_and_not_its_folder(tmp_path):
    gguf = tmp_path / "private-folder" / "model.gguf"
    gguf.parent.mkdir()
    _tiny_gguf(gguf)
    ident = ggufrun.model_identity(str(gguf))
    assert ident["path"] == "model.gguf"
    assert str(tmp_path) not in str(ident)
    assert len(ident["sha256"]) == 64
