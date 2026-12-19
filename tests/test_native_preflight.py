# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The stale-module refusal: what it names, what it refuses, and what it reads.

The fakes are plain module objects, so these tests run on any platform without a built extension.
The one test against the real package reads its source and does not import the compiled module, so
it still passes on a checkout whose compiled module is stale, which is the case the check reports.
"""

import types
from pathlib import Path

import pytest
from native_preflight import (
    MODULE,
    REBUILD_COMMAND,
    NativeModuleError,
    check_native_module,
    required_symbols,
)

import senbonzakura


def _fake_module(*names):
    module = types.ModuleType(MODULE)
    for name in names:
        setattr(module, name, lambda *a, **k: None)
    return module


def test_a_module_with_every_name_is_accepted():
    module = _fake_module("alpha", "beta")
    assert check_native_module(importer=lambda name: module, symbols=("alpha", "beta")) is module


def test_a_module_missing_a_name_is_refused_with_the_name_and_the_rebuild_command():
    module = _fake_module("alpha")
    with pytest.raises(NativeModuleError) as refused:
        check_native_module(importer=lambda name: module, symbols=("alpha", "host_available_bytes"))
    message = str(refused.value)
    assert "It lacks: host_available_bytes." in message
    assert REBUILD_COMMAND in message
    assert "_native.abi3.so" in message
    assert "out of date" in message


def test_every_missing_name_is_listed_not_just_the_first():
    module = _fake_module()
    with pytest.raises(NativeModuleError, match=r"It lacks: alpha, beta\."):
        check_native_module(importer=lambda name: module, symbols=("alpha", "beta"))


def test_a_module_that_will_not_import_is_refused_with_the_reason():
    def broken(name):
        raise ImportError("wrong ELF class: ELFCLASS32")

    with pytest.raises(NativeModuleError) as refused:
        check_native_module(importer=broken, symbols=())
    message = str(refused.value)
    assert "would not import (wrong ELF class: ELFCLASS32)" in message
    assert REBUILD_COMMAND in message
    assert "It lacks" not in message


def test_a_missing_module_is_refused_as_an_import_failure():
    def absent(name):
        raise ModuleNotFoundError(f"No module named {name!r}")

    with pytest.raises(NativeModuleError, match="would not import"):
        check_native_module(importer=absent, symbols=("alpha",))


def test_an_import_error_other_than_import_is_not_swallowed():
    def faulty(name):
        raise RuntimeError("not an import problem")

    with pytest.raises(RuntimeError, match="not an import problem"):
        check_native_module(importer=faulty, symbols=())


def test_the_names_are_read_from_the_code_that_uses_them(tmp_path):
    (tmp_path / "uses_attribute.py").write_text("from . import _native\n_native.alpha(1)\n", encoding="utf-8")
    (tmp_path / "uses_from_import.py").write_text("from ._native import beta, gamma as _g\n", encoding="utf-8")
    (tmp_path / "unrelated.py").write_text("other.delta()\nnative.epsilon\n_native_helper.zeta()\n", encoding="utf-8")
    (tmp_path / "no_mention.py").write_text("x = 1\n", encoding="utf-8")
    assert required_symbols(tmp_path) == ("alpha", "beta", "gamma")


def test_a_name_read_twice_is_listed_once(tmp_path):
    (tmp_path / "a.py").write_text("_native.alpha()\n_native.alpha()\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("from ._native import alpha\n", encoding="utf-8")
    assert required_symbols(tmp_path) == ("alpha",)


def test_a_source_file_that_does_not_parse_is_an_error_not_a_skip(tmp_path):
    (tmp_path / "broken.py").write_text("_native.alpha(\n", encoding="utf-8")
    with pytest.raises(SyntaxError):
        required_symbols(tmp_path)


def test_a_stale_module_stops_the_session_once_with_the_fix_and_code_four(monkeypatch):
    import conftest

    exits = []

    def record_exit(reason, returncode):
        exits.append((reason, returncode))
        raise SystemExit(returncode)

    def stale():
        raise NativeModuleError("refused: stale")

    monkeypatch.setattr(conftest, "check_native_module", stale)
    monkeypatch.setattr(conftest.pytest, "exit", record_exit)
    with pytest.raises(SystemExit):
        conftest.pytest_sessionstart(None)
    assert exits == [("refused: stale", conftest.NATIVE_STALE_EXIT_CODE)]
    assert conftest.NATIVE_STALE_EXIT_CODE == 4


def test_a_fresh_module_lets_the_session_start(monkeypatch):
    import conftest

    monkeypatch.setattr(conftest, "check_native_module", lambda: None)
    monkeypatch.setattr(conftest.pytest, "exit", lambda *a, **k: pytest.fail("must not exit"))
    conftest.pytest_sessionstart(None)


def test_the_real_package_reads_the_names_it_depends_on():
    names = required_symbols(Path(senbonzakura.__file__).resolve().parent)
    assert {"diff_accumulate", "diff_has_non_finite", "host_available_bytes"} <= set(names)
