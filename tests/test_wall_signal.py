# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The wall signal: only a process inside the OS wall may run a model's own code, and it can't fake the signal.

The launcher binds `/dev/null` at `safeweights.WALL_MARKER` for every research child. Outside the wall that path
does not exist, so the check is false. A regular file at the path, which a model could write, is not the wall
either, because only the device numbers of a `/dev/null` bind count. Root in a rented container can make such a
device, so the process must also be in a user namespace of its own, which only the wall gives it.
"""

import os
import stat
import sys

import pytest

from senbonzakura import safeweights


def _raiser(error):
    def load():
        raise error
    return load


@pytest.fixture
def no_marker_on_this_host():
    assert not os.path.lexists(safeweights.WALL_MARKER), "this host has the wall marker path, so these tests can't run"


def test_the_marker_path_is_absent_on_the_host(no_marker_on_this_host):
    assert safeweights.inside_wall() is False


@pytest.mark.parametrize(("answer", "inside"), [(True, True), (False, False), (1, False)])
def test_on_windows_the_native_module_answers_and_no_path_does(monkeypatch, answer, inside):
    from senbonzakura import _native

    monkeypatch.setattr(safeweights.sys, "platform", "win32")
    monkeypatch.setattr(_native, "cage_inside_wall", lambda: answer, raising=False)
    assert safeweights.inside_wall("/dev/null") is inside


def test_a_native_module_without_the_check_is_outside_the_wall(monkeypatch):
    from senbonzakura import _native

    monkeypatch.setattr(safeweights.sys, "platform", "win32")
    monkeypatch.delattr(_native, "cage_inside_wall", raising=False)
    assert safeweights.inside_wall() is False


def test_without_the_native_module_a_windows_process_is_outside_the_wall(monkeypatch, caplog):
    import senbonzakura

    monkeypatch.setattr(safeweights.sys, "platform", "win32")
    monkeypatch.delattr(senbonzakura, "_native", raising=False)
    monkeypatch.setitem(sys.modules, "senbonzakura._native", None)
    assert safeweights.inside_wall() is False
    assert "may not run a model" in caplog.text


def test_this_test_process_is_not_inside_the_native_modules_wall():
    from senbonzakura import _native

    assert _native.cage_inside_wall() is False


def test_a_missing_path_is_not_the_wall(tmp_path):
    assert safeweights.inside_wall(str(tmp_path / "absent")) is False


def test_a_regular_file_at_the_path_is_not_the_wall(tmp_path):
    marker = tmp_path / "marker"
    marker.write_text("not a device", encoding="utf-8")
    assert safeweights.inside_wall(str(marker)) is False


def test_a_character_device_with_other_numbers_is_not_the_wall():
    zero = "/dev/zero"
    if not os.path.exists(zero) or not stat.S_ISCHR(os.stat(zero).st_mode):
        pytest.skip("this system has no /dev/zero character device")
    assert safeweights.inside_wall(zero) is False


@pytest.mark.skipif(not sys.platform.startswith("linux"),
                    reason="the wall is a Linux sandbox and it recognises the Linux device numbers 1:3 for /dev/null; "
                           "macOS numbers its /dev/null 3:2, and Windows has no such device")
def test_a_dev_null_bind_in_a_namespace_of_its_own_is_the_wall(tmp_path):
    assert safeweights.inside_wall(_dev_null(), _map(tmp_path, "      1000       1000          1\n")) is True


LINUX_ONLY = pytest.mark.skipif(not sys.platform.startswith("linux"),
                                reason="the user namespace map and the device numbers 1:3 are Linux's")


def _dev_null():
    null = "/dev/null"
    if not os.path.exists(null) or not stat.S_ISCHR(os.stat(null).st_mode):
        pytest.skip("this system has no /dev/null character device")
    return null


def _map(tmp_path, text, name="uid_map"):
    path = tmp_path / name
    path.write_bytes(text.encode("latin-1"))
    return str(path)


IDENTITY = "         0          0 4294967295\n"


@LINUX_ONLY
def test_a_device_made_by_root_outside_a_namespace_is_not_the_wall(tmp_path):
    assert safeweights.inside_wall(_dev_null(), _map(tmp_path, IDENTITY)) is False


@LINUX_ONLY
def test_this_test_process_is_refused_even_where_a_1_3_device_exists():
    with open(safeweights.UID_MAP, encoding="ascii") as handle:
        if handle.read().split() != list(safeweights.IDENTITY_UID_MAP):
            pytest.skip("this test process already runs in a user namespace of its own")
    assert safeweights.inside_wall(_dev_null()) is False


@LINUX_ONLY
@pytest.mark.parametrize("text", ["", "\n\n"])
def test_an_empty_map_is_not_the_wall(tmp_path, text):
    assert safeweights.inside_wall(_dev_null(), _map(tmp_path, text)) is False


@LINUX_ONLY
def test_a_map_that_cannot_be_read_is_not_the_wall_and_says_why(tmp_path, caplog):
    assert safeweights.inside_wall(_dev_null(), str(tmp_path / "absent")) is False
    assert "could not be read" in caplog.text


@LINUX_ONLY
def test_a_map_that_is_not_text_is_not_the_wall(tmp_path, caplog):
    assert safeweights.inside_wall(_dev_null(), _map(tmp_path, "0 0 \xff\n")) is False
    assert "could not be read" in caplog.text


@LINUX_ONLY
def test_a_map_with_more_than_the_identity_row_is_a_namespace_of_its_own(tmp_path):
    assert safeweights.inside_wall(_dev_null(), _map(tmp_path, IDENTITY + "1 2 3\n")) is True


@LINUX_ONLY
def test_the_namespace_map_alone_is_not_the_wall(tmp_path):
    assert safeweights.inside_wall(str(tmp_path / "absent"), _map(tmp_path, "1000 1000 1\n")) is False


def test_outside_the_wall_a_request_for_remote_code_is_refused(monkeypatch):
    monkeypatch.setattr(safeweights, "inside_wall", lambda *a, **k: False)
    with pytest.raises(safeweights.RemoteCodeRefusedError):
        safeweights._refuse_remote_code({"trust_remote_code": True})


def test_outside_the_wall_remote_code_is_forced_off(monkeypatch):
    monkeypatch.setattr(safeweights, "inside_wall", lambda *a, **k: False)
    kwargs = {}
    safeweights._refuse_remote_code(kwargs)
    assert kwargs == {"trust_remote_code": False}


def test_inside_the_wall_the_callers_choice_stands(monkeypatch):
    monkeypatch.setattr(safeweights, "inside_wall", lambda *a, **k: True)
    kwargs = {"trust_remote_code": True}
    safeweights._refuse_remote_code(kwargs)
    assert kwargs == {"trust_remote_code": True}
    defaulted = {}
    safeweights._refuse_remote_code(defaulted)
    assert defaulted == {"trust_remote_code": False}


def test_inside_the_wall_a_remote_code_error_is_not_turned_into_the_refusal(monkeypatch):
    monkeypatch.setattr(safeweights, "inside_wall", lambda *a, **k: True)
    error = ValueError("set the option `trust_remote_code=True` to remove this error")
    with pytest.raises(ValueError, match="trust_remote_code"):
        safeweights._loading_without_remote_code(_raiser(error))


def test_outside_the_wall_a_remote_code_error_becomes_the_refusal(monkeypatch):
    monkeypatch.setattr(safeweights, "inside_wall", lambda *a, **k: False)
    error = ValueError("set the option `trust_remote_code=True` to remove this error")
    with pytest.raises(safeweights.RemoteCodeRefusedError):
        safeweights._loading_without_remote_code(_raiser(error))


def test_the_refusal_sentence_is_plain_and_mode_free():
    assert safeweights.REMOTE_CODE_REFUSAL == "This model runs its own code, which isn't allowed here."
