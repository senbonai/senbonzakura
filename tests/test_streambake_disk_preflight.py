# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The bake's disk preflight, and the copy that leaves no half-written file behind.

WHY THIS FILE EXISTS

The first version of the bake checked free space after the output folder existed and asked for a
fraction of the largest shard, not the whole checkpoint. A bake could start, fill the drive, and
fail part way through a shard. The copy fallback, for filesystems where hard links cannot reach,
wrote each side file straight under its final name, so a kill mid-copy left a file that looked
finished and was not.

These tests pin the fixes: refuse before anything is created, measure the whole checkpoint, copy
through a `.part` name, and clear stale `.part` files on the next start.
"""

import shutil
import types

import pytest
from test_a_model_too_large_to_load_is_edited_anyway import _checkpoint, _directions

from senbonzakura import streambake, streaming


@pytest.fixture
def model(tmp_path):
    return _checkpoint(tmp_path / "source")


def _free(monkeypatch, nbytes):
    """Pretend the drive has `nbytes` free, for every caller that asks `shutil.disk_usage`."""
    monkeypatch.setattr(
        shutil, "disk_usage", lambda _path: types.SimpleNamespace(total=nbytes * 2, used=nbytes, free=nbytes)
    )


def _no_hard_links(monkeypatch):
    """Force the copy fallback, which is the path a cross-device output takes."""

    def refuse(*_args, **_kwargs):
        raise OSError("hard links are not available on this filesystem")

    monkeypatch.setattr(streambake.os, "link", refuse)


def test_bake_refused_when_disk_short(model, tmp_path, monkeypatch):
    """The whole checkpoint must fit, with the planned headroom, before the output folder appears."""
    total = sum(p.stat().st_size for p in model.iterdir() if p.is_file())
    _free(monkeypatch, total // 2)
    out = tmp_path / "out"
    with pytest.raises(streambake.StreamBakeError) as refused:
        streambake.prepare_output(model, out, log=lambda _m: None)
    message = str(refused.value)
    assert "short" in message, message
    assert "Nothing was written" in message, message
    assert not out.exists(), "a refused bake must not leave an output folder behind"


def test_bake_starts_when_the_whole_checkpoint_fits(model, tmp_path, monkeypatch):
    total = sum(p.stat().st_size for p in model.iterdir() if p.is_file())
    _free(monkeypatch, total * 10)
    out = streambake.prepare_output(model, tmp_path / "out", log=lambda _m: None)
    assert (out / "model-0.safetensors").exists()


def test_the_check_measures_the_whole_checkpoint_not_one_shard(model, tmp_path, monkeypatch):
    """Room for one shard and its rewrite is not room for the bake: the whole output must fit too.

    The drive is sized so that a check asking only for the largest shard would pass and the real
    check, which also asks for the whole output, must refuse. Both halves are asserted, so the test
    cannot pass by accident.
    """
    total = sum(p.stat().st_size for p in model.iterdir() if p.is_file())
    largest = max(p.stat().st_size for p in model.glob("*.safetensors"))
    free = int(largest * 1.5 / streambake.OUTPUT_HEADROOM)
    assert largest * 1.1 <= free * streambake.OUTPUT_HEADROOM < total + largest, (
        "the fixture must put the budget between one shard and the whole output"
    )
    _free(monkeypatch, free)
    with pytest.raises(streambake.StreamBakeError):
        streambake.check_room_for_output(model, tmp_path / "out", log=lambda _m: None)


def test_unreadable_free_space_is_skipped_with_a_warning_not_passed(model, tmp_path, monkeypatch):
    monkeypatch.setattr(streambake.resources, "free_disk", lambda _path: None)
    lines = []
    pool = streambake.check_room_for_output(model, tmp_path / "out", log=lines.append)
    assert pool.fits is None
    assert any("SKIPPED" in line for line in lines), lines


def test_stale_part_files_cleared(model, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    stale = out / "config.json.part"
    stale.write_bytes(b"half a file")
    streambake.prepare_output(model, out, log=lambda _m: None)
    assert not stale.exists(), "a .part file from an earlier run must be removed on start"


def test_interrupted_copy_leaves_no_final_name(model, tmp_path, monkeypatch):
    """A copy killed part way through must leave nothing under the final name, and no .part behind."""
    _no_hard_links(monkeypatch)

    def copy_then_die(src, dst, **kwargs):
        with open(src, "rb") as read, open(dst, "wb") as write:
            write.write(read.read(16))
        raise RuntimeError("simulated kill part way through the copy")

    monkeypatch.setattr(streambake.shutil, "copy2", copy_then_die)
    out = tmp_path / "out"
    with pytest.raises(RuntimeError, match="simulated kill"):
        streambake.prepare_output(model, out, log=lambda _m: None)
    assert not (out / "config.json").exists(), "a partial copy kept its final name"
    assert not list(out.glob("*.part")), "the failed copy's .part file was left behind"


def test_copied_side_files_are_whole_and_leave_no_part(model, tmp_path, monkeypatch):
    _no_hard_links(monkeypatch)
    out = streambake.prepare_output(model, tmp_path / "out", log=lambda _m: None)
    for entry in model.iterdir():
        if entry.is_file():
            assert (out / entry.name).read_bytes() == entry.read_bytes(), entry.name
    assert not list(out.glob("*.part"))


def test_copy_flushes_before_the_rename(model, tmp_path, monkeypatch):
    """The flush must come before the rename, or a power cut leaves a file of the right name and wrong length."""
    _no_hard_links(monkeypatch)
    order = []
    real_fsync = streambake.os.fsync
    real_replace = streambake.os.replace

    def record_fsync(fd):
        order.append("fsync")
        return real_fsync(fd)

    def record_replace(src, dst):
        order.append("replace")
        return real_replace(src, dst)

    monkeypatch.setattr(streambake.os, "fsync", record_fsync)
    monkeypatch.setattr(streambake.os, "replace", record_replace)
    streambake.prepare_output(model, tmp_path / "out", log=lambda _m: None)
    assert order and order[0] == "fsync" and order.count("replace") == order.count("fsync"), order


def test_failure_cleanup_is_not_masked_and_reraises(model, tmp_path, monkeypatch):
    """If the copy fails, the original error reaches the caller even when cleanup has nothing to remove."""
    _no_hard_links(monkeypatch)

    def fail(src, dst, **kwargs):
        raise PermissionError("the drive refused the write")

    monkeypatch.setattr(streambake.shutil, "copy2", fail)
    with pytest.raises(PermissionError, match="drive refused"):
        streambake.prepare_output(model, tmp_path / "out", log=lambda _m: None)


def test_a_directory_inside_the_checkpoint_is_skipped_not_copied(model, tmp_path):
    """A folder beside the weights is not a side file: it is passed over, not linked or copied."""
    (model / "nested").mkdir()
    (model / "nested" / "notes.txt").write_text("not a side file", encoding="utf-8")
    out = streambake.prepare_output(model, tmp_path / "out", log=lambda _m: None)
    assert not (out / "nested").exists(), "a directory was carried into the output"
    assert (out / "config.json").exists(), "the ordinary side files were not prepared"


def test_late_guard_refuses_a_resumed_bake_whose_drive_has_filled(model, tmp_path, monkeypatch):
    """The early check passed when the folder was made. Only the late guard in preflight sees a drive
    that has filled since, so it must refuse, name both figures, and leave the output untouched.
    """
    out = streambake.prepare_output(model, tmp_path / "out", log=lambda _m: None)
    index = streaming.index_layers(out)
    plan = streambake.plan_edits(index)
    largest = max(p.stat().st_size for p in out.glob("*.safetensors"))
    before = {p.name: p.read_bytes() for p in out.iterdir() if p.is_file()}
    _free(monkeypatch, 1)
    with pytest.raises(streambake.StreamBakeError) as refused:
        streambake.preflight(index, _directions(), out=out, plan=plan, log=lambda _m: None)
    message = str(refused.value)
    assert f"{1 / 1e9:.2f} GB free" in message, message
    assert f"{largest / 1e9:.2f} GB" in message, message
    after = {p.name: p.read_bytes() for p in out.iterdir() if p.is_file()}
    assert after == before, "a refused preflight changed the output"
    assert not list(out.glob("*.part"))
