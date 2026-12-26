# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The export copies the hook's tell array into a tracked file, and refuses to guess when it can't.

ROOT, HOOK and OUT are pointed at a temporary tree, so these tests never read the operator's hook
or rewrite the tracked file.
"""
from __future__ import annotations

import importlib.util
import pathlib

import pytest

ROOT_OF_ENGINE = pathlib.Path(__file__).resolve().parents[1]
TOOL = ROOT_OF_ENGINE / "tools" / "dev" / "export_prose_tells.py"

HOOK_TEXT = ("#!/bin/sh\necho hi\n"
             "LLM_TELL_PATTERNS=(\n"
             "    'alpha'\n"
             "    'beta'\n"
             "    )\n"
             "rest of the hook\n")


def _tool(monkeypatch, tmp_path, hook_text=HOOK_TEXT):
    spec = importlib.util.spec_from_file_location("export_prose_tells", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    hook = tmp_path / "proprietary" / ".githooks" / "pre-commit"
    hook.parent.mkdir(parents=True)
    (tmp_path / "tools" / "ci").mkdir(parents=True)
    if hook_text is not None:
        hook.write_text(hook_text, encoding="utf-8")
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "HOOK", hook)
    monkeypatch.setattr(module, "OUT", tmp_path / "tools" / "ci" / "prose-tells.sh")
    return module


def test_extract_returns_the_array_block_verbatim(monkeypatch, tmp_path):
    module = _tool(monkeypatch, tmp_path)
    assert module.extract(HOOK_TEXT) == (
        "LLM_TELL_PATTERNS=(\n    'alpha'\n    'beta'\n    )")


def test_a_hook_without_the_array_is_refused_with_a_reason(monkeypatch, tmp_path):
    module = _tool(monkeypatch, tmp_path)
    with pytest.raises(SystemExit, match="has no `LLM_TELL_PATTERNS=\\(` array"):
        module.extract("echo nothing to export\n")


def test_an_unclosed_array_is_refused_rather_than_guessed(monkeypatch, tmp_path):
    module = _tool(monkeypatch, tmp_path)
    with pytest.raises(SystemExit, match="not closed where this expects"):
        module.extract("LLM_TELL_PATTERNS=(\n    'alpha'\n")


def test_main_writes_the_header_and_the_array(monkeypatch, tmp_path, capsys):
    module = _tool(monkeypatch, tmp_path)
    assert module.main([]) == 0
    written = module.OUT.read_text(encoding="utf-8")
    assert written == module.HEADER + "\n" + module.extract(HOOK_TEXT) + "\n"
    assert "wrote tools/ci/prose-tells.sh" in capsys.readouterr().out


def test_check_reports_a_missing_file_as_stale(monkeypatch, tmp_path, capsys):
    module = _tool(monkeypatch, tmp_path)
    assert module.main(["--check"]) == 1
    assert "is stale against" in capsys.readouterr().err


def test_check_passes_when_the_file_matches_the_hook(monkeypatch, tmp_path, capsys):
    module = _tool(monkeypatch, tmp_path)
    module.main([])
    assert module.main(["--check"]) == 0
    assert "matches the hook" in capsys.readouterr().out


def test_check_fails_when_the_hook_has_moved_on(monkeypatch, tmp_path, capsys):
    module = _tool(monkeypatch, tmp_path)
    module.main([])
    module.HOOK.write_text(HOOK_TEXT.replace("'beta'", "'gamma'"), encoding="utf-8")
    assert module.main(["--check"]) == 1
    assert "is stale against" in capsys.readouterr().err


def test_an_unreadable_hook_is_refused_with_its_path(monkeypatch, tmp_path):
    module = _tool(monkeypatch, tmp_path, hook_text=None)
    with pytest.raises(SystemExit, match="cannot read the hook at"):
        module.main([])
