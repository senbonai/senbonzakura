# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Tests for holding_models: a model loaded once per measurement run, and a reference run that loads per stage."""
import contextlib
from types import SimpleNamespace

import pytest

from senbonzakura import measure, modelload


@pytest.fixture
def loads(monkeypatch):
    """Replace the real loader with a counter that returns a fresh object each time."""
    calls = []

    def fake(model_id, **kw):
        calls.append(model_id)
        return object()

    monkeypatch.setattr(modelload, "_load_model_and_tokenizer", fake)
    monkeypatch.setattr(modelload, "load_heartbeat", lambda log, step: contextlib.nullcontext())
    return calls


def test_outside_a_block_every_call_loads(loads):
    modelload.load_model_and_tokenizer("m")
    modelload.load_model_and_tokenizer("m")
    assert loads == ["m", "m"]


def test_inside_a_block_the_same_settings_load_once(loads):
    with modelload.holding_models():
        first = modelload.load_model_and_tokenizer("m")
        second = modelload.load_model_and_tokenizer("m")
    assert loads == ["m"]
    assert first is second


def test_inside_a_block_different_settings_load_again(loads):
    with modelload.holding_models():
        modelload.load_model_and_tokenizer("m", device="cpu")
        modelload.load_model_and_tokenizer("m", device="cuda")
    assert loads == ["m", "m"]


def test_the_block_releases_its_models_on_exit(loads):
    with modelload.holding_models():
        modelload.load_model_and_tokenizer("m")
    modelload.load_model_and_tokenizer("m")
    assert loads == ["m", "m"]


def test_a_nested_block_shares_the_outer_one(loads):
    with modelload.holding_models():
        modelload.load_model_and_tokenizer("m")
        with modelload.holding_models():
            modelload.load_model_and_tokenizer("m")
        # Leaving the inner block must not release the outer one.
        modelload.load_model_and_tokenizer("m")
    assert loads == ["m"]


def test_a_failed_load_is_not_held(monkeypatch):
    attempts = []

    def failing(model_id, **kw):
        attempts.append(model_id)
        raise SystemExit("cannot load")

    monkeypatch.setattr(modelload, "_load_model_and_tokenizer", failing)
    monkeypatch.setattr(modelload, "load_heartbeat", lambda log, step: contextlib.nullcontext())
    with modelload.holding_models():
        with pytest.raises(SystemExit):
            modelload.load_model_and_tokenizer("m")
        with pytest.raises(SystemExit):
            modelload.load_model_and_tokenizer("m")
    assert attempts == ["m", "m"]


def test_an_everyday_measure_run_holds_models(monkeypatch):
    seen = {}

    def fake_stages(args, *, log=print):
        seen["held"] = modelload._HELD
        return "done"

    monkeypatch.setattr(measure, "_run_stages", fake_stages)
    assert measure.run(SimpleNamespace(reference=False)) == "done"
    assert seen["held"] == {}


def test_a_reference_measure_run_loads_per_stage(monkeypatch):
    seen = {}

    def fake_stages(args, *, log=print):
        seen["held"] = modelload._HELD
        return "done"

    monkeypatch.setattr(measure, "_run_stages", fake_stages)
    assert measure.run(SimpleNamespace(reference=True)) == "done"
    assert seen["held"] is None


def test_a_measure_run_without_the_flag_holds_models(monkeypatch):
    seen = {}

    def fake_stages(args, *, log=print):
        seen["held"] = modelload._HELD
        return "done"

    monkeypatch.setattr(measure, "_run_stages", fake_stages)
    measure.run(SimpleNamespace())
    assert seen["held"] == {}
