# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""A directions file the user supplies is read without running any code.

`validate --directions-from` used to call `torch.load(..., weights_only=False)`, which unpickles
the file and so runs whatever the file's `__reduce__` says. The reader now takes safetensors only,
and a legacy pickle is refused with a sentence telling the person to regenerate it.
"""

import numpy as np
import pytest
import torch

from senbonzakura import streambake
from senbonzakura import validate as dv

# Both refusals start with the path, then the plain sentence. Matched on the sentence, not the
# whole message, so a reword of the path handling does not silently break the test.
LEGACY = "This directions file is in an older pickle format, which can run code when opened"
UNREADABLE = "This is not a directions file this version of the app can read"


class _LoadStub:
    def __init__(self, NL=4, H=8):
        self.NL, self.H, self.KMAX = NL, H, 3
        self.dirs_multi = None
        self.dirs_per_layer = None


def _good_dirs(a, K=2):
    dirs = np.zeros((a.NL + 1, K, a.H), dtype=np.float32)
    for li in range(2, a.NL + 1):
        dirs[li] = np.eye(a.H, dtype=np.float32)[:K]
    return dirs


def _write_marker(marker_path):
    """Module level so a pickle can name it. Its only effect is the marker file."""
    with open(marker_path, "w", encoding="utf-8") as f:
        f.write("ran")
    return marker_path


class _Boom:
    def __init__(self, marker_path):
        self.marker_path = marker_path

    def __reduce__(self):
        return (_write_marker, (self.marker_path,))


def test_load_directions_reads_safetensors_round_trip(tmp_path):
    a = _LoadStub()
    path = tmp_path / "d.safetensors"
    dirs = _good_dirs(a)
    streambake.save_directions(path, dirs, model="test", mode="per_layer")

    dv.load_directions(a, str(path), lambda m: None)

    assert a.KMAX == 2
    assert a.dirs_per_layer == [0, 0, 2, 2, 2]
    assert torch.allclose(a.dirs_multi.float(), torch.from_numpy(dirs), atol=1e-2)


def test_load_directions_refuses_pt_without_running_it(tmp_path):
    """The proof that the pickle is never opened: its `__reduce__` would create the marker."""
    a = _LoadStub()
    marker = tmp_path / "marker.txt"
    path = tmp_path / "legacy.pt"
    torch.save({"dirs_multi": torch.zeros(a.NL + 1, 2, a.H), "boom": _Boom(str(marker))}, path)

    with pytest.raises(SystemExit, match=LEGACY):
        dv.load_directions(a, str(path), lambda m: None)

    assert not marker.exists()


def test_a_pickle_named_as_safetensors_is_still_refused_without_running_it(tmp_path):
    """The check is on the bytes, not the name: a renamed pickle is still a pickle."""
    a = _LoadStub()
    marker = tmp_path / "marker.txt"
    path = tmp_path / "sneaky.safetensors"
    torch.save(_Boom(str(marker)), path)

    with pytest.raises(SystemExit, match=LEGACY):
        dv.load_directions(a, str(path), lambda m: None)

    assert not marker.exists()


def test_an_unsupported_format_gets_the_plain_refusal(tmp_path):
    a = _LoadStub()
    path = tmp_path / "notes.bin"
    path.write_bytes(b"just some text, not a direction set at all")

    with pytest.raises(SystemExit, match=UNREADABLE):
        dv.load_directions(a, str(path), lambda m: None)


def test_a_missing_file_is_a_plain_refusal(tmp_path):
    with pytest.raises(SystemExit, match="could not be read"):
        dv.read_directions_file(str(tmp_path / "absent.safetensors"))


def test_load_directions_rejects_oversize_file_before_reading(tmp_path, monkeypatch):
    """The size is checked from the file system, so a file that lies about its contents costs nothing."""
    path = tmp_path / "huge.safetensors"
    with open(path, "wb") as f:
        f.truncate(dv.DIRECTIONS_MAX_BYTES + 1)

    def must_not_read(*_args, **_kwargs):
        raise AssertionError("the file was read before its size was checked")

    monkeypatch.setattr(streambake, "load_directions", must_not_read)
    with pytest.raises(SystemExit, match="larger than the"):
        dv.read_directions_file(str(path))


def test_load_directions_rejects_non_finite_values(tmp_path):
    a = _LoadStub()
    dirs = _good_dirs(a)
    dirs[2, 0, 0] = np.nan
    path = tmp_path / "nan.safetensors"
    streambake.save_directions(path, dirs, model="test", mode="per_layer")

    with pytest.raises(SystemExit, match="not finite"):
        dv.load_directions(a, str(path), lambda m: None)


def test_load_directions_rejects_an_integer_dtype(tmp_path):
    from safetensors.numpy import save_file

    a = _LoadStub()
    path = tmp_path / "ints.safetensors"
    save_file({streambake.DIRECTIONS_KEY: np.zeros((a.NL + 1, 2, a.H), dtype=np.int64)}, str(path))

    with pytest.raises(SystemExit, match="holds values of type"):
        dv.load_directions(a, str(path), lambda m: None)


def test_a_file_that_is_not_a_direction_set_is_refused_plainly(tmp_path):
    from safetensors.numpy import save_file

    path = tmp_path / "other.safetensors"
    save_file({"weights": np.zeros((3, 3), dtype=np.float32)}, str(path))

    with pytest.raises(SystemExit, match=UNREADABLE):
        dv.read_directions_file(str(path))


def test_the_legacy_refusal_names_the_file(tmp_path):
    path = tmp_path / "old.pt"
    torch.save({"dirs_multi": torch.zeros(2, 1, 4)}, path)

    with pytest.raises(SystemExit, match="Regenerate it with this version of the app") as info:
        dv.read_directions_file(str(path))
    assert str(path) in str(info.value)
