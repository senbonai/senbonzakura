# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The importance matrix's run settings, read from llama-imatrix's own log and carried into the quantisation.

A matrix depends on the context it was computed at, so the context, the batch and the backend are
read from what the binary printed, and a value it did not print stays unknown.
"""
import json
from pathlib import Path

from artefacts import needs_binary
from _tokenised_fixture import tokenised_gguf

from senbonzakura import imatrix, quantise

SYSTEM = ("system_info: n_threads = 8 (n_threads_batch = 8) / 16 | CPU : SSE3 = 1 | AVX = 1 | "
          "CUDA : ARCHS = 860 | LLAMAFILE = 1 |")
RUN = "compute_imatrix: computing over 2 chunks, n_ctx=512, batch_size=2048, n_seq=4\n"


def test_the_context_batch_and_backends_are_read_from_the_log():
    assert imatrix.run_settings(SYSTEM + "\n" + RUN) == {"context": 512, "batch": 2048, "backend": "cpu+cuda"}


def test_a_log_that_says_nothing_about_its_settings_leaves_them_unknown():
    assert imatrix.run_settings("no settings here\n") == {"context": None, "batch": None, "backend": None}


def test_a_cpu_only_log_names_the_cpu_backend():
    assert imatrix.run_settings("system_info: CPU : AVX = 1\n")["backend"] == "cpu"


def test_a_system_line_with_no_known_backend_names_none():
    assert imatrix.run_settings("system_info: n_threads = 4\n")["backend"] is None


@needs_binary
def test_a_real_matrix_records_its_settings_and_the_quantisation_carries_them(tmp_path):
    model = tmp_path / "m.gguf"
    tokenised_gguf(model)
    calib = tmp_path / "calib.txt"
    calib.write_text("The quick brown fox jumps over the lazy dog. " * 400, encoding="utf-8")
    matrix = tmp_path / "m.imatrix"
    assert imatrix.run([str(model), "--file", str(calib), "--out", str(matrix), "--chunks", "2"],
                       log=lambda _m: None) == 0
    side = json.loads(Path(str(matrix) + imatrix.SIDECAR_SUFFIX).read_text(encoding="utf-8"))
    assert side["chunks_computed"] == 2
    assert (side["context"], side["batch"], side["backend"], side["gpu_layers"]) == (512, 2048, "cpu", 0)

    out = tmp_path / "m-Q4_K_M.gguf"
    assert quantise.run([str(model), str(out), "--type", "Q4_K_M", "--imatrix", str(matrix)],
                        log=lambda _m: None) == 0
    rec = json.loads(Path(str(out) + quantise.SIDECAR_SUFFIX).read_text(encoding="utf-8"))
    im = rec["imatrix"]
    assert im["chunks"] == 2 and im["context"] == 512 and im["batch"] == 2048
    assert im["backend"] == "cpu" and im["gpu_layers"] == 0
    assert im["path"] == "m.imatrix", "the matrix is named by its file name, not its folder"
    assert str(tmp_path) not in json.dumps(rec), "a public record carries no folder the operator used"
