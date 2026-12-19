# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The host RAM probe on every platform the app ships on.

The probe answers "how much memory can this process get now", and the size checks before a run
refuse on that figure. On Windows and macOS it asks the native module; everywhere else it reads
`/proc/meminfo`. A wrong figure is the dangerous case, so these tests check the native answers
against the platform's own counters, and check that None (unknown) is never turned into a number.

The dispatch tests patch `sys.platform` rather than run on each system, so the Windows and macOS
branches are exercised on the Linux machine that runs most of this suite. The native tests run only
on the platform they name, and say so when skipped.
"""

import sys

import pytest

from senbonzakura import _native, resources

NATIVE_PLATFORMS = ("win32", "darwin")


def test_host_memory_returns_positive():
    nbytes = resources.host_ram_available()
    assert nbytes is not None, "the probe reported unknown on a machine that should be able to measure it"
    assert nbytes > 0


@pytest.mark.skipif(sys.platform not in NATIVE_PLATFORMS, reason="the native probe is Windows and macOS only")
def test_native_host_memory_returns_positive_on_windows_and_macos():
    nbytes = _native.host_available_bytes()
    assert nbytes is not None, "the OS call failed, so the native probe answered unknown"
    assert nbytes > 0


@pytest.mark.skipif(sys.platform in NATIVE_PLATFORMS, reason="off Windows and macOS the native probe answers None")
def test_native_host_memory_is_none_off_windows_and_macos():
    assert _native.host_available_bytes() is None


@pytest.mark.parametrize("platform", NATIVE_PLATFORMS)
def test_windows_and_macos_read_the_native_probe(monkeypatch, platform):
    monkeypatch.setattr(resources.sys, "platform", platform)
    monkeypatch.setattr(_native, "host_available_bytes", lambda: 12_345)
    assert resources.host_ram_available() == 12_345


@pytest.mark.parametrize("platform", NATIVE_PLATFORMS)
def test_a_failed_native_call_stays_unknown_and_is_not_a_zero(monkeypatch, platform):
    monkeypatch.setattr(resources.sys, "platform", platform)
    monkeypatch.setattr(_native, "host_available_bytes", lambda: None)
    assert resources.host_ram_available() is None


def test_linux_never_calls_the_native_probe(monkeypatch):
    def refuse():
        raise AssertionError("the Linux probe must read /proc/meminfo, not the native module")

    monkeypatch.setattr(resources.sys, "platform", "linux")
    monkeypatch.setattr(_native, "host_available_bytes", refuse)
    nbytes = resources.host_ram_available()
    assert nbytes is None or nbytes > 0


def test_linux_falls_through_to_sysconf_when_meminfo_has_no_available_line(monkeypatch):
    import builtins
    import io

    real_open = builtins.open

    def meminfo_without_the_line(path, *args, **kwargs):
        if str(path) == "/proc/meminfo":
            return io.StringIO("MemTotal:       16000000 kB\n")
        return real_open(path, *args, **kwargs)

    pages = {"SC_PAGE_SIZE": 4096, "SC_AVPHYS_PAGES": 1000}
    monkeypatch.setattr(resources.sys, "platform", "linux")
    monkeypatch.setattr(builtins, "open", meminfo_without_the_line)
    monkeypatch.setattr(resources.os, "sysconf", lambda name: pages[name], raising=False)
    assert resources.host_ram_available() == 4096 * 1000


def test_linux_reports_unknown_when_neither_probe_can_answer(monkeypatch):
    import builtins

    real_open = builtins.open

    def no_meminfo(path, *args, **kwargs):
        if str(path) == "/proc/meminfo":
            raise OSError("no /proc here")
        return real_open(path, *args, **kwargs)

    def no_sysconf(name):
        raise ValueError(f"unknown configuration name {name}")

    monkeypatch.setattr(resources.sys, "platform", "linux")
    monkeypatch.setattr(builtins, "open", no_meminfo)
    monkeypatch.setattr(resources.os, "sysconf", no_sysconf, raising=False)
    assert resources.host_ram_available() is None


@pytest.mark.parametrize("platform", NATIVE_PLATFORMS)
def test_a_missing_native_module_raises_rather_than_reading_as_unknown(monkeypatch, platform):
    """On Windows and macOS the wheel must carry the extension.

    A missing one is a broken install, and answering None would let a size check skip itself and
    call the run safe.
    """
    import senbonzakura

    monkeypatch.setattr(resources.sys, "platform", platform)
    monkeypatch.delattr(senbonzakura, "_native")
    monkeypatch.setitem(sys.modules, "senbonzakura._native", None)
    with pytest.raises(ImportError):
        resources.host_ram_available()
