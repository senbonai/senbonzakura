# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""`senbonzakura.modelload` does not import transformers at module top.

The three transformers classes it uses are imported inside the functions that load a model or a
tokenizer. The reason is cost, not style: importing transformers takes 0.4 to 0.8 s, and several
commands import this module without ever loading a checkpoint. The tests run the import in a fresh
interpreter, because the suite itself has long since imported transformers and would hide the fact.
"""
import subprocess
import sys

import pytest


def _loaded_after(code: str) -> str:
    done = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, timeout=300, check=False,
    )
    if done.returncode != 0:
        pytest.fail(f"the child interpreter failed: {done.stderr.strip()[-400:]}")
    return done.stdout.strip()


def test_importing_modelload_does_not_import_transformers():
    out = _loaded_after(
        "import sys, senbonzakura.modelload\n"
        "print('transformers' in sys.modules)\n"
    )
    assert out == "False"


def test_auto_class_returns_the_transformers_class_when_nothing_is_overridden(monkeypatch):
    import transformers

    from senbonzakura import modelload

    monkeypatch.delitem(modelload.__dict__, "AutoTokenizer", raising=False)
    assert modelload._auto_class("AutoTokenizer") is transformers.AutoTokenizer


def test_auto_class_prefers_a_module_level_override(monkeypatch):
    from senbonzakura import modelload

    sentinel = object()
    monkeypatch.setattr(modelload, "AutoTokenizer", sentinel)
    assert modelload._auto_class("AutoTokenizer") is sentinel


def test_module_attribute_access_resolves_the_transformers_names():
    import transformers

    from senbonzakura import modelload

    assert modelload.AutoConfig is transformers.AutoConfig
    assert modelload.AutoModelForCausalLM is transformers.AutoModelForCausalLM


def test_an_unknown_module_attribute_is_still_an_attribute_error():
    from senbonzakura import modelload

    with pytest.raises(AttributeError, match="has no attribute 'no_such_name'"):
        _ = modelload.no_such_name
