# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""`read_raw` refuses a booby trapped pickle without running it."""
import os

import pytest
import torch

from senbonzakura.attribution_run import read_raw


class _Booby:
    """Unpickling this runs `os.mkdir(marker)`, which leaves a marker behind without holding a handle open."""

    def __init__(self, marker):
        self.marker = str(marker)

    def __reduce__(self):
        return (os.mkdir, (self.marker,))


def _booby_pt(directory, name, marker):
    path = directory / name
    torch.save({"raw": _Booby(marker)}, str(path))
    return path


def test_booby_trap_fires_under_an_unsafe_load(tmp_path):
    marker = tmp_path / "control-marker"
    path = _booby_pt(tmp_path, "control.pt", marker)
    torch.load(str(path), weights_only=False)
    assert marker.exists(), "the trap must fire under an unsafe load, or the next test proves nothing"


def test_read_raw_never_runs_booby_trapped_pickle(tmp_path):
    marker = tmp_path / "marker"
    path = _booby_pt(tmp_path, "raw-trap.pt", marker)
    with pytest.raises(ValueError) as info:
        read_raw(path)
    assert str(info.value) == (
        f"{path} is not a raw readouts file this version wrote, or it is damaged. "
        "Run the measurement again to write a new one, or delete this file.")
    assert info.value.__cause__ is not None, "the underlying load error must stay chained for the log"
    assert "safetensors" not in str(info.value).lower()
    assert not marker.exists(), "read_raw ran the code inside the pickle"
