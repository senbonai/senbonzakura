# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The stable-ABI claim and the build stamp in setup.py, each pinned by a test.

Three places must agree that the extension is a stable-ABI build: the wheel tag, the extension's
limited-API flag, and the Cargo feature. These tests check each against the others.
"""
from __future__ import annotations

import importlib.util
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def load_setup(monkeypatch):
    """Import setup.py without letting it run setup(), so its classes and functions can be driven."""
    import setuptools
    monkeypatch.setattr(setuptools, "setup", lambda **_kw: None)
    spec = importlib.util.spec_from_file_location("_setup_stable_abi", ROOT / "setup.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_setup_stable_abi"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_the_wheel_tag_names_the_abi_the_crate_builds_for(monkeypatch):
    mod = load_setup(monkeypatch)
    monkeypatch.setattr(mod.bdist_wheel, "get_tag", lambda self: ("py3", "none", "linux_x86_64"))
    wheel = object.__new__(mod._PlatformAwareWheel)
    _python, abi, platform = wheel.get_tag()
    assert (abi, platform) == ("abi3", "linux_x86_64")
    crate = re.search(r"abi3-py(\d+)", (ROOT / "rust" / "Cargo.toml").read_text(encoding="utf-8"))
    assert crate, "rust/Cargo.toml no longer asks PyO3 for the stable ABI"
    assert wheel.get_tag()[0] == f"cp{crate.group(1)}", (
        "the tag's minimum CPython and the Cargo abi3-py feature disagree")


def test_the_extension_asks_for_the_limited_api(monkeypatch):
    mod = load_setup(monkeypatch)
    assert [ext.py_limited_api for ext in mod.RUST] == [True]


def test_a_build_with_no_git_keeps_a_stamp_it_cannot_improve(monkeypatch, tmp_path):
    """The sdist is stamped and the wheel is built from it with no .git, so it must not blank it."""
    mod = load_setup(monkeypatch)
    stamp = tmp_path / "_build.py"
    stamp.write_text("COMMIT = 'kept'\n", encoding="utf-8")
    monkeypatch.setattr(mod, "BUILD_STAMP", stamp)
    monkeypatch.setattr(mod, "_commit_for_this_build", lambda: None)
    mod._write_build_stamp()
    assert stamp.read_text(encoding="utf-8") == "COMMIT = 'kept'\n"


def test_a_known_commit_is_written_into_the_stamp(monkeypatch, tmp_path):
    mod = load_setup(monkeypatch)
    stamp = tmp_path / "_build.py"
    monkeypatch.setattr(mod, "BUILD_STAMP", stamp)
    monkeypatch.setattr(mod, "_commit_for_this_build", lambda: "abc1234")
    mod._write_build_stamp()
    text = stamp.read_text(encoding="utf-8")
    assert 'COMMIT = "abc1234"' in text
    assert "# Copyright (C) 2026 Daniel Iwugo" in text, "the stamp ships in the wheel with its header"


def test_the_build_environment_commit_wins_over_git(monkeypatch):
    """The release build has no .git, so the environment variable must be read before git is asked."""
    mod = load_setup(monkeypatch)
    monkeypatch.setenv("SENBON_BUILD_COMMIT", "  fedcba9  ")
    assert mod._commit_for_this_build() == "fedcba9"


def test_nothing_outside_the_package_imports_the_native_module():
    """Tools and examples go through the Python-facing surface, not the compiled module.

    Tests are exempt: they exist to exercise the compiled module directly.
    """
    import ast

    offenders = []
    for folder in ("tools", "docs", "examples", "scripts"):
        for path in sorted((ROOT / folder).rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module and "_native" in node.module.split("."):
                    offenders.append(f"{path.relative_to(ROOT)}:{node.lineno}")
                if isinstance(node, ast.ImportFrom) and any(a.name == "_native" for a in node.names):
                    offenders.append(f"{path.relative_to(ROOT)}:{node.lineno}")
                if isinstance(node, ast.Import) and any("_native" in a.name.split(".") for a in node.names):
                    offenders.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert offenders == [], f"code outside the package imports _native directly: {offenders}"


def _wheel_command(monkeypatch, mod):
    """A platform wheel command with the stock finalize_options stubbed, so only setup.py's runs."""
    monkeypatch.setattr(mod.bdist_wheel, "finalize_options", lambda self: None)
    return object.__new__(mod._PlatformAwareWheel)


def test_a_universal_build_with_no_binaries_stays_pure(monkeypatch, tmp_path):
    mod = load_setup(monkeypatch)
    monkeypatch.setattr(mod, "VENDOR_BIN", tmp_path / "vendor" / "bin")
    monkeypatch.setattr(mod, "STAGED_BIN", tmp_path / "build" / "vendor" / "bin")
    wheel = _wheel_command(monkeypatch, mod)
    wheel.finalize_options()
    assert getattr(wheel, "root_is_pure", True) is True


def test_one_vendored_platform_makes_the_wheel_impure(monkeypatch, tmp_path):
    mod = load_setup(monkeypatch)
    vendor = tmp_path / "vendor" / "bin"
    (vendor / "linux-x86_64").mkdir(parents=True)
    (vendor / "linux-x86_64" / "llama-quantize").write_text("x", encoding="utf-8")
    monkeypatch.setattr(mod, "VENDOR_BIN", vendor)
    monkeypatch.setattr(mod, "STAGED_BIN", tmp_path / "build" / "vendor" / "bin")
    wheel = _wheel_command(monkeypatch, mod)
    wheel.finalize_options()
    assert wheel.root_is_pure is False


def test_a_stale_staged_binary_stops_the_build(monkeypatch, tmp_path):
    """The stale-build trap: a staged binary the source tree no longer has must not ship."""
    mod = load_setup(monkeypatch)
    monkeypatch.setattr(mod, "VENDOR_BIN", tmp_path / "vendor" / "bin")
    staged = tmp_path / "build" / "vendor" / "bin" / "linux-x86_64"
    staged.mkdir(parents=True)
    (staged / "llama-quantize").write_text("x", encoding="utf-8")
    monkeypatch.setattr(mod, "STAGED_BIN", tmp_path / "build" / "vendor" / "bin")
    wheel = _wheel_command(monkeypatch, mod)
    try:
        wheel.finalize_options()
    except SystemExit as exc:
        assert "still holds binaries for linux-x86_64" in str(exc)
    else:
        raise AssertionError("a stale staged binary did not stop the build")


def test_two_vendored_platforms_stop_the_build(monkeypatch, tmp_path):
    mod = load_setup(monkeypatch)
    vendor = tmp_path / "vendor" / "bin"
    for platform in ("linux-x86_64", "macos-arm64"):
        (vendor / platform).mkdir(parents=True)
        (vendor / platform / "llama-quantize").write_text("x", encoding="utf-8")
    monkeypatch.setattr(mod, "VENDOR_BIN", vendor)
    monkeypatch.setattr(mod, "STAGED_BIN", tmp_path / "build" / "vendor" / "bin")
    wheel = _wheel_command(monkeypatch, mod)
    try:
        wheel.finalize_options()
    except SystemExit as exc:
        assert "binaries for 2 platforms are vendored" in str(exc)
    else:
        raise AssertionError("two vendored platforms did not stop the build")


def test_the_commit_comes_from_git_when_no_environment_variable_is_set(monkeypatch):
    mod = load_setup(monkeypatch)
    monkeypatch.delenv("SENBON_BUILD_COMMIT", raising=False)
    commit = mod._commit_for_this_build()
    assert commit is not None and re.fullmatch(r"[0-9a-f]{40}", commit), (
        "a checkout with a .git should stamp its own HEAD")


def test_a_git_that_cannot_be_run_gives_no_commit_rather_than_a_crash(monkeypatch):
    mod = load_setup(monkeypatch)
    monkeypatch.delenv("SENBON_BUILD_COMMIT", raising=False)

    def no_git(*_args, **_kwargs):
        raise OSError("git is not installed")

    monkeypatch.setattr(mod.subprocess, "run", no_git)
    assert mod._commit_for_this_build() is None
