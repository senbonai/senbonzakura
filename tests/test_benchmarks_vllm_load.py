# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""What a benchmark run loads when its runtime is vllm.

A generated set on a vllm run loads the tokenizer only: vLLM reads the weights from the model path itself, so
loading them into this process as well would hold the model twice. A likelihood set on the same suite still
loads the model, because it needs the object. A scorer that reaches for the model object on a vllm run gets a
plain error naming the attribute.
"""
from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest

from senbonzakura import benchmarks, capability, generation_runtime, modelload
from senbonzakura.benchmarks import BenchmarkError


def _alias_item(i):
    return {"id": i, "prompt": "Who wrote Hamlet?", "answer": "Shakespeare", "meta": {"aliases": ["Shakespeare"]}}


def _set_up(monkeypatch, tmp_path, kind="alias"):
    record = {"id": "s", "name": "S", "kind": kind, "revision": "r", "tells_you": "t", "items_file": {"sha256": "0"}}
    path = tmp_path / "items.jsonl"
    path.write_text(json.dumps(_alias_item(1)) + "\n", encoding="utf-8")
    monkeypatch.setattr(benchmarks, "fetch_set", lambda name, catalogue, log=print: (record, path))


def _args(**extra):
    base = dict(catalogue="x", method="auto", n=0, skip=0, seed=0, model="/models/tiny", label=None, device="cpu",
                batch=2, max_new=32, max_len=64, runtime="vllm", gguf_file=None, load_in_4bit=False,
                load_in_8bit=False, trust_remote_code=False)
    base.update(extra)
    return SimpleNamespace(**base)


def _vllm_is_set_up(monkeypatch):
    monkeypatch.setenv("SBZ_VLLM_PYTHON", sys.executable)
    monkeypatch.setattr(generation_runtime, "engine_record",
                        lambda model, runtime="continuous": {"engine": "vllm", "vllm_version": "0.35.0",
                                                             "why_padded": None})


def _generator_that_records(monkeypatch):
    seen = {}

    def generate(model, tok, prompts, device, **kwargs):
        seen["model"] = model
        seen["tok"] = tok
        seen["kwargs"] = kwargs
        return ["Shakespeare"], [False]

    monkeypatch.setattr(capability, "generate_with_truncation", generate)
    return seen


def _never_load(a):
    pytest.fail("the model was loaded on a vllm run, which must load only the tokenizer")


def test_a_vllm_generated_set_loads_the_tokenizer_and_never_the_model(monkeypatch, tmp_path):
    _set_up(monkeypatch, tmp_path)
    _vllm_is_set_up(monkeypatch)
    seen = _generator_that_records(monkeypatch)
    tokenizer_asked_for = []

    def tokenizer_loader(a):
        tokenizer_asked_for.append(a.model)
        return "TOK"

    result = benchmarks.run_set("s", _args(), log=lambda m: None, model_loader=_never_load,
                                tokenizer_loader=tokenizer_loader)

    assert tokenizer_asked_for == ["/models/tiny"]
    assert isinstance(seen["model"], benchmarks.NoModelLoaded)
    assert seen["tok"] == "TOK"
    assert seen["kwargs"]["model_path"] == "/models/tiny"
    assert seen["kwargs"]["runtime"] == "vllm"
    assert result["generation"] == {"runtime": "vllm", "engine": "vllm", "vllm_version": "0.35.0",
                                    "why_padded": None}


def test_a_likelihood_set_on_a_vllm_suite_still_loads_the_model(monkeypatch, tmp_path):
    _set_up(monkeypatch, tmp_path, kind="likelihood")
    _vllm_is_set_up(monkeypatch)
    loaded = []

    def loader(a):
        loaded.append(a.model)
        return "MODEL", "TOK"

    monkeypatch.setattr(benchmarks, "score_choice_set", lambda *a, **k: {"acc": 1.0})
    tokenizer_loader_called = []

    result = benchmarks.run_set("s", _args(method="loglik"), log=lambda m: None, model_loader=loader,
                                tokenizer_loader=lambda a: tokenizer_loader_called.append(a) or "TOK")

    assert loaded == ["/models/tiny"]
    assert tokenizer_loader_called == []
    assert result["generation"]["note"] == "scored by likelihood, so no replies were generated"


def test_a_vllm_run_is_refused_before_any_load_when_the_environment_is_not_set_up(monkeypatch, tmp_path):
    _set_up(monkeypatch, tmp_path)
    monkeypatch.delenv("SBZ_VLLM_PYTHON", raising=False)
    with pytest.raises(BenchmarkError, match="vllm runtime is not available"):
        benchmarks.run_set("s", _args(), log=lambda m: None, model_loader=_never_load,
                           tokenizer_loader=lambda a: pytest.fail("tokenizer loaded on a refused run"))


@pytest.mark.parametrize("quantised", [
    {"gguf_file": "model.gguf"},
    {"load_in_4bit": True},
    {"load_in_8bit": True},
])
def test_a_vllm_run_refuses_a_gguf_or_quantised_load_before_touching_the_model(quantised, monkeypatch, tmp_path):
    _set_up(monkeypatch, tmp_path)
    _vllm_is_set_up(monkeypatch)
    with pytest.raises(BenchmarkError, match="cannot take a GGUF file or quantised weights"):
        benchmarks.run_set("s", _args(**quantised), log=lambda m: None, model_loader=_never_load,
                           tokenizer_loader=lambda a: pytest.fail("tokenizer loaded for a refused load"))


def test_the_model_object_on_a_vllm_run_refuses_any_use_and_names_it():
    stand_in = benchmarks.NoModelLoaded("set S")
    with pytest.raises(BenchmarkError, match=r"needs the loaded model object \(config\)"):
        _ = stand_in.config
    with pytest.raises(BenchmarkError, match=r"needs the loaded model object \(generate\)"):
        _ = stand_in.generate


def test_the_tokenizer_only_load_uses_the_full_loaders_tokenizer_settings(monkeypatch):
    calls = []

    def fake_load_tokenizer(model_id, **kwargs):
        calls.append((model_id, kwargs))
        return "TOK"

    monkeypatch.setattr(modelload, "load_tokenizer", fake_load_tokenizer)
    assert benchmarks._load_tokenizer(_args(model="/models/tiny", trust_remote_code=True)) == "TOK"
    model_id, kwargs = calls[0]
    assert model_id == "/models/tiny"
    assert kwargs["trust_remote_code"] is True
    assert kwargs["needs_chat_template"] is False


def test_the_vllm_record_names_vllm_and_its_version_and_has_no_fallback(monkeypatch):
    monkeypatch.setattr(generation_runtime.vllm_backend, "worker_version", lambda: "0.35.0")
    assert generation_runtime.engine_record(None, "vllm") == {
        "engine": "vllm", "vllm_version": "0.35.0", "why_padded": None}


def test_the_capability_generator_passes_the_model_path_down(monkeypatch):
    seen = {}

    def generate(model, tok, prompts, device, **kwargs):
        seen.update(kwargs)
        return ["r"], [False]

    monkeypatch.setattr(generation_runtime, "generate", generate)
    capability.generate_with_truncation(None, "TOK", ["p"], "cpu", model_path="/models/tiny", runtime="vllm")
    assert seen["model_path"] == "/models/tiny"
    assert seen["runtime"] == "vllm"
