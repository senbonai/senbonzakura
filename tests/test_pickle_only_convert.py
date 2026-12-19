# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The converter refuses a pickle-only folder before it starts the vendored converter.

The vendored converter reads a PyTorch file by unpickling it, in a child process this app does not sandbox.
So a pickle-only folder must never reach it. The trap pickle writes a marker file when it is unpickled; the
test passes only when the marker is absent and `find_script` (the step before the converter starts) is never reached.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import pytest

from senbonzakura import convert


def _touch(marker):
    Path(marker).write_text("ran", encoding="utf-8")
    return {}


class _Trap:
    def __init__(self, marker):
        self.marker = str(marker)

    def __reduce__(self):
        return (_touch, (self.marker,))


@pytest.fixture
def never_starts_the_converter(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the vendored converter was reached for a pickle-only folder")

    monkeypatch.setattr(convert, "find_script",refuse)


@pytest.mark.parametrize("weight_name", ["pytorch_model.bin", "model.bin", "weights.pt"])
def test_convert_refuses_a_pickle_only_folder_before_the_converter_starts(tmp_path, never_starts_the_converter,
                                                                          weight_name):
    model = tmp_path / "my-model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"architectures": ["LlamaForCausalLM"]}), encoding="utf-8")
    marker = tmp_path / "ran"
    (model / weight_name).write_bytes(pickle.dumps(_Trap(marker)))

    with pytest.raises(convert.ConvertError) as caught:
        convert.preflight(model, tmp_path / "out.gguf", force=True, skip_arch_check=True)

    message = str(caught.value)
    assert "pickle" in message
    assert "my-model" in message
    assert not marker.exists()


def test_convert_still_reaches_the_safetensors_check_for_a_safetensors_folder(tmp_path, monkeypatch):
    model = tmp_path / "safe"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"architectures": ["LlamaForCausalLM"]}), encoding="utf-8")
    (model / "model.safetensors").write_bytes(b"")
    reached = []

    def record(*args, **kwargs):
        reached.append(True)
        raise convert.ConvertError("stopped after the pickle check, which is what this test checks")

    monkeypatch.setattr(convert, "find_script",record)

    with pytest.raises(convert.ConvertError, match="stopped after the pickle check"):
        convert.preflight(model, tmp_path / "out.gguf", force=True, skip_arch_check=True)

    assert reached == [True]
