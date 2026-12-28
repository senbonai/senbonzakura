# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The smoke run refuses a model folder that holds no weights or no config, with a plain reason.

A folder that holds only the run record (`abliteration.json`) is what a failed save looks like from
outside. The smoke must say so, and must name what the folder holds, instead of reporting a card
fault. These tests call the check directly on folders built by hand, so the failure branches run
without a real save.
"""
from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "smoke_end_to_end", ROOT / "tools" / "ci" / "smoke_end_to_end.py"
)
smoke = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = smoke
_SPEC.loader.exec_module(smoke)


def _folder(tmp_path, *names, content=b"x"):
    for name in names:
        (tmp_path / name).write_bytes(content)
    return tmp_path


def test_a_folder_holding_only_the_run_record_is_refused_and_says_what_it_holds(tmp_path):
    model_dir = _folder(tmp_path, "abliteration.json")
    with pytest.raises(smoke.SmokeError) as refused:
        smoke.check_saved_weights(model_dir)
    message = str(refused.value)
    assert "the save wrote no weights" in message
    assert "model.safetensors" in message and "model.safetensors.index.json" in message
    assert "['abliteration.json']" in message, "the error must name what the folder actually holds"


def test_an_empty_weights_file_is_no_weights(tmp_path):
    model_dir = _folder(tmp_path, "model.safetensors", "config.json", content=b"")
    with pytest.raises(smoke.SmokeError, match="the save wrote no weights"):
        smoke.check_saved_weights(model_dir)


def test_weights_with_no_config_are_refused_because_the_model_cannot_be_loaded(tmp_path):
    model_dir = _folder(tmp_path, "model.safetensors")
    with pytest.raises(smoke.SmokeError, match=r"the save wrote no config\.json"):
        smoke.check_saved_weights(model_dir)


def test_an_empty_config_is_no_config(tmp_path):
    model_dir = _folder(tmp_path, "model.safetensors")
    (tmp_path / "config.json").write_bytes(b"")
    with pytest.raises(smoke.SmokeError, match=r"the save wrote no config\.json"):
        smoke.check_saved_weights(model_dir)


def test_a_single_file_save_with_its_config_passes(tmp_path):
    model_dir = _folder(tmp_path, "model.safetensors", "config.json")
    smoke.check_saved_weights(model_dir)


def test_a_sharded_save_with_its_index_and_config_passes(tmp_path):
    model_dir = _folder(tmp_path, "model.safetensors.index.json", "config.json")
    smoke.check_saved_weights(model_dir)
