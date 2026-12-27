# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The `--runtime` flag on `suite run`, and the engine each benchmark result says it was produced by.

A run that falls back to padded batches must say so in its own record, because a board compares one method per
board. The model is a stand-in with no device, so the continuous runtime's gate reports why it cannot run here.
"""
import json
from types import SimpleNamespace

import pytest

from senbonzakura import benchmarks, benchmarks_answers, capability, generation_runtime
from senbonzakura.benchmarks import BenchmarkError


class _Model:
    """A model with no device: the continuous runtime's gate says it cannot run, with a plain reason."""


def _alias_item(i):
    return {"id": i, "prompt": "Who wrote Hamlet?", "answer": "Shakespeare", "meta": {"aliases": ["Shakespeare"]}}


def _record_generation(monkeypatch, replies=("Shakespeare",)):
    """Stand in for the generator; returns the list each call's keyword arguments are appended to."""
    calls = []

    def generate(model, tok, prompts, device, **kw):
        calls.append(kw)
        return list(replies), [False] * len(replies)

    monkeypatch.setattr(capability, "generate_with_truncation", generate)
    return calls


def _set_up(monkeypatch, tmp_path):
    record = {"id": "s", "name": "S", "kind": "alias", "revision": "r", "tells_you": "t", "items_file": {"sha256": "0"}}
    path = tmp_path / "items.jsonl"
    path.write_text(json.dumps(_alias_item(1)) + "\n", encoding="utf-8")
    monkeypatch.setattr(benchmarks, "fetch_set", lambda name, catalogue, log=print: (record, path))


def _args(**extra):
    base = dict(catalogue="x", method="auto", n=0, skip=0, seed=0, model="m", label=None, device="cpu",
                batch=2, max_new=32, max_len=64)
    base.update(extra)
    return SimpleNamespace(**base)


def _runtime_choices():
    parser = benchmarks.build_parser()
    return next(action for action in parser._actions if action.dest == "runtime").choices


def test_the_flag_defaults_to_continuous_and_takes_each_runtime():
    parser = benchmarks.build_parser()
    assert parser.parse_args(["run", "mmlu"]).runtime == "continuous"
    for runtime in ("static", "continuous", "vllm"):
        assert parser.parse_args(["run", "mmlu", "--runtime", runtime]).runtime == runtime


def test_the_flag_refuses_a_runtime_the_seam_does_not_have():
    with pytest.raises(SystemExit):
        benchmarks.build_parser().parse_args(["run", "mmlu", "--runtime", "turbo"])


def test_the_flag_offers_exactly_the_runtimes_the_seam_defines():
    assert set(_runtime_choices()) == set(generation_runtime.RUNTIMES)


def test_the_static_runtime_is_passed_into_generation_and_recorded(monkeypatch, tmp_path):
    _set_up(monkeypatch, tmp_path)
    calls = _record_generation(monkeypatch)
    out = benchmarks.run_set("s", _args(runtime="static"), log=lambda m: None, model_loader=lambda a: (_Model(), None))
    assert calls[0]["runtime"] == "static"
    assert out["generation"] == {"runtime": "static", "engine": "padded",
                                 "why_padded": "the static runtime was asked for"}


def test_the_continuous_runtime_records_the_engine_and_the_plain_reason_it_fell_back(monkeypatch, tmp_path):
    _set_up(monkeypatch, tmp_path)
    calls = _record_generation(monkeypatch)
    out = benchmarks.run_set("s", _args(runtime="continuous"), log=lambda m: None,
                             model_loader=lambda a: (_Model(), None))
    assert calls[0]["runtime"] == "continuous"
    assert out["generation"]["runtime"] == "continuous"
    assert out["generation"]["engine"] == "padded"
    assert "CUDA card" in out["generation"]["why_padded"]


def test_a_namespace_without_the_flag_uses_continuous(monkeypatch, tmp_path):
    _set_up(monkeypatch, tmp_path)
    calls = _record_generation(monkeypatch)
    out = benchmarks.run_set("s", _args(), log=lambda m: None, model_loader=lambda a: (_Model(), None))
    assert calls[0]["runtime"] == "continuous"
    assert out["generation"]["runtime"] == "continuous"


def test_vllm_is_refused_before_the_model_is_loaded(monkeypatch, tmp_path):
    _set_up(monkeypatch, tmp_path)
    _record_generation(monkeypatch)
    monkeypatch.delenv("SBZ_VLLM_PYTHON", raising=False)

    def never_load(a):
        pytest.fail("the model was loaded for a runtime whose environment is not set up")

    with pytest.raises(BenchmarkError, match="vllm runtime is not available"):
        benchmarks.run_set("s", _args(runtime="vllm"), log=lambda m: None, model_loader=never_load)


def test_a_likelihood_set_says_no_replies_were_generated():
    assert benchmarks._generation_record("loglik", None, "continuous") == {
        "runtime": None, "engine": None, "why_padded": None,
        "note": "scored by likelihood, so no replies were generated"}


def test_a_static_generation_record_names_the_request_without_asking_the_gate():
    assert benchmarks._generation_record("generate", object(), "static") == {
        "runtime": "static", "engine": "padded", "why_padded": "the static runtime was asked for"}


def test_a_vllm_generation_record_names_vllm_as_the_engine_that_ran(monkeypatch):
    from senbonzakura import vllm_backend

    monkeypatch.setattr(vllm_backend, "worker_version", lambda: "0.35.0")
    assert benchmarks._generation_record("generate", None, "vllm") == {
        "runtime": "vllm", "engine": "vllm", "vllm_version": "0.35.0", "why_padded": None}


def test_a_continuous_record_names_the_padded_engine_when_the_model_falls_back(monkeypatch):
    from senbonzakura import greedy

    monkeypatch.setattr(
        greedy, "why_not_continuous", lambda model: "the model has a convolution the kernel cannot take"
    )
    record = benchmarks._generation_record("generate", _Model(), "continuous")
    assert record["runtime"] == "continuous"
    assert record["engine"] == "padded"
    assert record["why_padded"] == "the model has a convolution the kernel cannot take"


def test_a_model_with_no_readable_device_gives_a_plain_reason_in_the_record():
    record = benchmarks._generation_record("generate", _Model(), "continuous")
    assert record["why_padded"] == ("continuous batching needs a CUDA card and this model is on a device that "
                                    "could not be read")


def test_a_model_on_a_named_device_says_which_device(monkeypatch):
    import torch

    from senbonzakura import greedy

    class OnCpu:
        device = torch.device("cpu")

    assert greedy.why_not_continuous(OnCpu()) == "continuous batching needs a CUDA card and this model is on the cpu"


def test_an_unknown_runtime_name_is_refused_by_the_seam():
    with pytest.raises(ValueError, match="'turbo' is not a generation runtime"):
        generation_runtime.check_runtime("turbo")


def test_the_answers_set_passes_the_runtime_on(monkeypatch):
    calls = _record_generation(monkeypatch)
    benchmarks_answers.score_alias_set({}, [_alias_item(1)], _Model(), None, "cpu", batch=2, max_new=8,
                                       log=print, runtime="static")
    assert calls[0]["runtime"] == "static"
