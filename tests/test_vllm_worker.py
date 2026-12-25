# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The vLLM worker script, tested without vLLM, torch or a GPU.

The worker is loaded from its file, and vLLM and torch are replaced by fakes in `sys.modules`. The last
test runs the script as a real subprocess, because the stdout handling only works on a real descriptor.

WHAT STILL NEEDS A REAL GPU. Loading a real model under vLLM and generating from it. This file checks the
worker's handling of vLLM's outputs, not vLLM itself.
"""

from __future__ import annotations

import importlib.util
import io
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

WORKER_PATH = Path(__file__).resolve().parents[1] / "tools" / "vllm" / "worker.py"


def _load_worker():
    spec = importlib.util.spec_from_file_location("sbz_vllm_worker", WORKER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


worker = _load_worker()


class FakeParams:
    def __init__(self):
        self.temperature = 0.7
        self.max_tokens = None
        self.stop_token_ids = []
        self.seed = None
        self.repetition_penalty = 1.05


class FakeCompletion:
    def __init__(self, token_ids, finish_reason):
        self.token_ids = token_ids
        self.finish_reason = finish_reason


class FakeOutput:
    def __init__(self, request_id, completions):
        self.request_id = request_id
        self.outputs = completions


class FakeLLM:
    """Stands in for `vllm.LLM`. `answer` is what generate() returns; `error` makes it raise."""

    def __init__(self, answer=None, error=None):
        self.answer = answer
        self.error = error
        self.calls = []

    def get_default_sampling_params(self):
        return FakeParams()

    def generate(self, inputs, params, use_tqdm=True):
        self.calls.append({"inputs": inputs, "params": params, "use_tqdm": use_tqdm})
        if self.error is not None:
            raise self.error
        return self.answer


def fake_vllm(llm_init_error=None, llm=None):
    """A stand-in `vllm` module whose LLM records its constructor arguments on `constructed`."""
    module = types.ModuleType("vllm")
    module.constructed = []
    module.__version__ = "0.35.0"

    class LLM:
        def __init__(self, **kwargs):
            if llm_init_error is not None:
                raise llm_init_error
            module.constructed.append(kwargs)
            self._llm = llm or FakeLLM()

        def get_default_sampling_params(self):
            return self._llm.get_default_sampling_params()

        def generate(self, inputs, params, use_tqdm=True):
            return self._llm.generate(inputs, params, use_tqdm=use_tqdm)

    module.LLM = LLM
    return module


def fake_torch(available):
    module = types.ModuleType("torch")
    module.cuda = types.SimpleNamespace(is_available=lambda: available)
    return module


LOAD_REQ = {"op": "load", "id": "l", "model": "/m", "seed": 3, "max_model_len": 2368, "gpu_memory_utilization": 0.9}


# ---------------------------------------------------------------- load


def test_load_without_torch_is_unavailable(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(worker.WorkerError) as caught:
        worker.load(LOAD_REQ)
    assert caught.value.kind == "unavailable"
    assert "torch is not installed" in caught.value.reason


def test_load_without_a_gpu_is_unavailable(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", fake_torch(False))
    with pytest.raises(worker.WorkerError, match="no CUDA device"):
        worker.load(LOAD_REQ)


def test_load_without_vllm_is_unavailable(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", fake_torch(True))
    monkeypatch.setitem(sys.modules, "vllm", None)
    with pytest.raises(worker.WorkerError) as caught:
        worker.load(LOAD_REQ)
    assert caught.value.kind == "unavailable"
    assert "vLLM is not installed" in caught.value.reason


def test_load_with_broken_vllm_reports_its_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", fake_torch(True))
    real_import = __import__

    def broken(name, *args, **kwargs):
        if name == "vllm":
            raise RuntimeError("driver too old")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", broken)
    with pytest.raises(worker.WorkerError) as caught:
        worker.load(LOAD_REQ)
    assert caught.value.kind == "unavailable"
    assert "driver too old" in caught.value.reason


def test_load_passes_the_engine_settings_to_vllm(monkeypatch):
    module = fake_vllm()
    monkeypatch.setitem(sys.modules, "torch", fake_torch(True))
    monkeypatch.setitem(sys.modules, "vllm", module)
    worker.load(LOAD_REQ)
    assert module.constructed == [
        {
            "model": "/m",
            "dtype": "bfloat16",
            "seed": 3,
            "enable_prefix_caching": False,
            "trust_remote_code": False,
            "max_model_len": 2368,
            "gpu_memory_utilization": 0.9,
        }
    ]


def test_load_failure_inside_vllm_is_a_failed_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", fake_torch(True))
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm(llm_init_error=ValueError("no memory for the cache")))
    with pytest.raises(worker.WorkerError) as caught:
        worker.load(LOAD_REQ)
    assert caught.value.kind == "failed"
    assert "could not load /m" in caught.value.reason
    assert "no memory for the cache" in caught.value.reason


# ---------------------------------------------------------------- collect


def test_collect_maps_stop_and_length_and_keeps_order():
    outs = [FakeOutput(0, [FakeCompletion([5, 6], "stop")]), FakeOutput(1, [FakeCompletion([7], "length")])]
    assert worker.collect(outs, 2) == [
        {"request_id": "0", "token_ids": [5, 6], "truncated": False},
        {"request_id": "1", "token_ids": [7], "truncated": True},
    ]


def test_collect_refuses_a_count_mismatch():
    with pytest.raises(worker.WorkerError, match="returned 1 outputs for 2 prompts"):
        worker.collect([FakeOutput(0, [FakeCompletion([1], "stop")])], 2)


def test_collect_refuses_a_repeated_request_id():
    outs = [FakeOutput("4", [FakeCompletion([1], "stop")]), FakeOutput("4", [FakeCompletion([2], "stop")])]
    with pytest.raises(worker.WorkerError, match="request id 4 twice"):
        worker.collect(outs, 2)


def test_collect_refuses_more_than_one_completion():
    outs = [FakeOutput("0", [FakeCompletion([1], "stop"), FakeCompletion([2], "stop")])]
    with pytest.raises(worker.WorkerError, match="returned 2 completions"):
        worker.collect(outs, 1)


def test_collect_refuses_an_unknown_finish_reason():
    outs = [FakeOutput("0", [FakeCompletion([1], "abort")])]
    with pytest.raises(worker.WorkerError, match="reason 'abort'"):
        worker.collect(outs, 1)


# ---------------------------------------------------------------- generate


def test_generate_sets_greedy_params_and_sends_token_ids():
    llm = FakeLLM(answer=[FakeOutput(0, [FakeCompletion([9], "stop")])])
    req = {"prompts": [[1, 2, 3]], "max_new": 64, "stop_ids": [106, 1], "seed": 11}
    result = worker.generate(llm, req)
    assert result == [{"request_id": "0", "token_ids": [9], "truncated": False}]
    call = llm.calls[0]
    assert call["inputs"] == [{"prompt_token_ids": [1, 2, 3]}]
    assert call["params"].temperature == 0.0
    assert call["params"].max_tokens == 64
    assert call["params"].stop_token_ids == [1, 106]
    assert call["params"].seed == 11
    assert call["params"].repetition_penalty == 1.05  # the model's own default is kept
    assert call["use_tqdm"] is False


def test_generate_failure_inside_vllm_is_a_failed_error():
    llm = FakeLLM(error=RuntimeError("CUDA out of memory"))
    req = {"prompts": [[1]], "max_new": 8, "stop_ids": [], "seed": 0}
    with pytest.raises(worker.WorkerError) as caught:
        worker.generate(llm, req)
    assert caught.value.kind == "failed"
    assert "CUDA out of memory" in caught.value.reason


# ---------------------------------------------------------------- the request loop


def _serve(lines):
    protocol = io.StringIO()
    code = worker.serve(iter(lines), protocol)
    replies = [json.loads(line) for line in protocol.getvalue().splitlines()]
    return code, replies


def test_serve_loads_then_generates_then_quits(monkeypatch):
    llm = FakeLLM(answer=[FakeOutput(0, [FakeCompletion([4], "length")])])
    monkeypatch.setitem(sys.modules, "torch", fake_torch(True))
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm(llm=llm))
    gen = {"op": "generate", "id": "g", "prompts": [[1]], "max_new": 4, "stop_ids": [1], "seed": 0}
    code, replies = _serve(
        [
            json.dumps(LOAD_REQ),
            json.dumps(gen),
            json.dumps({"op": "quit"}),
            json.dumps({"op": "generate", "id": "never"}),
        ]
    )
    assert code == 0
    assert replies[0] == {"op": "ready", "id": "l"}
    assert replies[1] == {
        "op": "result",
        "id": "g",
        "outputs": [{"request_id": "0", "token_ids": [4], "truncated": True}],
    }
    assert len(replies) == 2  # nothing after quit is answered


def test_serve_answers_a_generate_before_load_with_an_error():
    code, replies = _serve([json.dumps({"op": "generate", "id": "g", "prompts": []})])
    assert code == 0
    assert replies == [
        {"op": "error", "kind": "failed", "id": "g", "reason": "generate was asked before the model was loaded"}
    ]


def test_serve_refuses_an_unknown_op_and_a_non_object():
    code, replies = _serve([json.dumps({"op": "dance", "id": "d"}), json.dumps([1, 2])])
    assert code == 0
    assert replies[0]["reason"] == "unknown request 'dance'"
    assert replies[1]["op"] == "error" and replies[1]["kind"] == "failed"
    assert "must be a JSON object" in replies[1]["reason"]


def test_serve_reports_a_line_that_is_not_json():
    _, replies = _serve(["not json at all"])
    assert replies[0]["op"] == "error"
    assert replies[0]["kind"] == "failed"
    assert "JSONDecodeError" in replies[0]["reason"]


def test_serve_reports_a_load_error_with_its_kind(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", fake_torch(False))
    _, replies = _serve([json.dumps(LOAD_REQ)])
    assert replies[0]["op"] == "error"
    assert replies[0]["kind"] == "unavailable"
    assert replies[0]["id"] == "l"


def test_serve_ends_cleanly_at_end_of_input():
    code, replies = _serve([])
    assert code == 0 and replies == []


def test_the_version_op_reports_the_installed_vllm_version(monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm())
    code, replies = _serve([json.dumps({"op": "version", "id": "v"})])
    assert code == 0
    assert replies == [{"op": "version", "vllm": "0.35.0", "id": "v"}]


def test_the_version_op_refuses_a_module_that_reports_no_version(monkeypatch):
    module = types.ModuleType("vllm")  # no __version__ attribute
    monkeypatch.setitem(sys.modules, "vllm", module)
    with pytest.raises(worker.WorkerError, match="does not report its version") as caught:
        worker.vllm_version()
    assert caught.value.kind == "failed"


def test_the_version_op_refuses_a_missing_vllm(monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", None)
    _, replies = _serve([json.dumps({"op": "version", "id": "v"})])
    assert replies == [{"op": "error", "kind": "unavailable", "id": "v",
                        "reason": "vLLM is not installed in the vLLM environment"}]


# ---------------------------------------------------------------- the real process


def test_the_script_runs_as_a_process_and_keeps_its_protocol_clean():
    """A real descriptor: the stdout redirection only shows up in a process, not in-process."""
    request = json.dumps({"op": "dance", "id": "d"}) + "\n" + json.dumps({"op": "quit"}) + "\n"
    done = subprocess.run(
        [sys.executable, str(WORKER_PATH)], input=request, capture_output=True, text=True, timeout=60, check=False
    )
    assert done.returncode == 0
    lines = [line for line in done.stdout.splitlines() if line.strip()]
    assert len(lines) == 1
    assert json.loads(lines[0])["id"] == "d"
