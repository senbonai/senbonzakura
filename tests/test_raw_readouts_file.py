# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The raw readouts file is safetensors on disk, and its reader refuses anything else without unpickling it."""

import json
import pathlib
import pickle

import pytest
import torch

from senbonzakura import attribution_run as R


def _raw(replicates=2):
    base = torch.arange(12.0).reshape(3, 4)
    drops = torch.arange(20.0).reshape(5, 4)
    return {
        "conditions": ["single:0", "all"],
        "drop_h": drops[:3],
        "drop_l": drops[2:],
        "base_h": base,
        "base_l": base * 2,
        "groups_h": ["a", "a", "b"],
        "groups_l": ["c", "d", "d"],
        "replicates": [(drops[1:, :2], drops[:, 2:]) for _ in range(replicates)],
    }


def _assert_same(a, b):
    assert a["conditions"] == b["conditions"]
    assert a["groups_h"] == b["groups_h"] and a["groups_l"] == b["groups_l"]
    for key in ("drop_h", "drop_l", "base_h", "base_l"):
        assert torch.equal(a[key], b[key]), key
    assert len(a["replicates"]) == len(b["replicates"])
    for (ah, al), (bh, bl) in zip(a["replicates"], b["replicates"], strict=True):
        assert torch.equal(ah, bh) and torch.equal(al, bl)


def test_round_trip_keeps_the_tensors_and_the_labels(tmp_path):
    raw = _raw()
    record = R.write_raw(tmp_path / "raw-disjoint.safetensors", raw)
    assert record["file"] == "raw-disjoint.safetensors" and record["replicates_kept"] == 2
    _assert_same(R.read_raw(tmp_path / "raw-disjoint.safetensors"), raw)


def test_views_and_slices_are_stored_as_their_own_tensors(tmp_path):
    """The replicate drops are slices of a larger tensor, which the writer must copy rather than refuse."""
    raw = _raw(replicates=1)
    R.write_raw(tmp_path / "raw.safetensors", raw)
    _assert_same(R.read_raw(tmp_path / "raw.safetensors"), raw)


def test_no_partial_file_is_left_behind(tmp_path):
    R.write_raw(tmp_path / "raw.safetensors", _raw())
    assert not list(tmp_path.glob("*.part"))


class _Trap:
    """A legacy pickle whose unpickling writes a marker file."""

    def __init__(self, marker):
        self.marker = str(marker)

    def __reduce__(self):
        return (_write_marker, (self.marker,))


def _write_marker(path):
    pathlib.Path(path).write_text("the pickle ran", encoding="utf-8")
    return {}


def test_a_legacy_pickle_is_refused_and_never_run(tmp_path):
    marker = tmp_path / "marker.txt"
    legacy = tmp_path / "raw-disjoint.pt"
    torch.save(_Trap(marker), legacy)
    with pytest.raises(ValueError, match="is not a raw readouts file this version wrote"):
        R.read_raw(legacy)
    assert not marker.exists(), "the legacy pickle was unpickled"


def test_a_plain_pickle_is_refused_and_never_run(tmp_path):
    marker = tmp_path / "marker.txt"
    legacy = tmp_path / "raw.safetensors"
    legacy.write_bytes(pickle.dumps(_Trap(marker)))
    with pytest.raises(ValueError):
        R.read_raw(legacy)
    assert not marker.exists()


def test_a_file_with_the_wrong_schema_is_refused(tmp_path):
    from safetensors.torch import save_file

    path = tmp_path / "raw.safetensors"
    save_file({"drop_h": torch.zeros(1)}, str(path), metadata={"meta": json.dumps({"schema": "other/1"})})
    with pytest.raises(ValueError, match="its schema is 'other/1'"):
        R.read_raw(path)


def test_a_file_with_no_metadata_is_refused(tmp_path):
    from safetensors.torch import save_file

    path = tmp_path / "raw.safetensors"
    save_file({"drop_h": torch.zeros(1)}, str(path))
    with pytest.raises(ValueError, match="no raw readouts metadata"):
        R.read_raw(path)


def test_a_file_missing_a_replicate_tensor_is_refused(tmp_path):
    from safetensors.torch import save_file

    raw = _raw(replicates=1)
    R.write_raw(tmp_path / "raw.safetensors", raw)
    tensors = {key: torch.zeros(1) for key in ("drop_h", "drop_l", "base_h", "base_l", "replicate.0.h")}
    meta = {"schema": R.RAW_SCHEMA, "conditions": [], "groups_h": [], "groups_l": [], "replicates": 1}
    save_file(tensors, str(tmp_path / "short.safetensors"), metadata={"meta": json.dumps(meta)})
    with pytest.raises(ValueError, match="do not match its metadata"):
        R.read_raw(tmp_path / "short.safetensors")


def test_a_missing_file_is_an_error_not_an_empty_result(tmp_path):
    with pytest.raises(ValueError, match="is not a raw readouts file"):
        R.read_raw(tmp_path / "absent.safetensors")
