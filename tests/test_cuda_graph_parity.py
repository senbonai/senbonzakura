# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Greedy replies are byte identical with CUDA graphs on and off (decision Q-811), on a real card.

While `CUDA_GRAPHS_RELEASE_OK` is off (this transformers release), the test skips: it is the guard that must pass before
graphs are switched on.

Each model runs the same 50 GSM8K items twice through continuous batching, once with the decision forced to graphs
on and once forced to graphs off. The decoded replies and their truncation flags must match exactly, and the "on"
run must have recorded graphs on and stayed on continuous batching, so the comparison is between two real runs.
The test skips with its reason when there is no CUDA card or a model is not in the local cache; it never downloads.
"""
from __future__ import annotations

import gc
import json
import pathlib

import pytest
import torch

from senbonzakura import generation_runtime as gr
from senbonzakura import greedy as G

ROOT = pathlib.Path(__file__).resolve().parents[1]
GSM8K = ROOT / "src" / "senbonzakura" / "data" / "capability-gsm8k.jsonl"
MODELS = ("google/gemma-3-1b-it", "Qwen/Qwen2.5-0.5B-Instruct")
ITEMS = 50
MAX_NEW = 256
BATCH = 16


def _load(model_id):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA GPU on this machine, so CUDA graphs cannot be captured")
    from huggingface_hub import try_to_load_from_cache
    if not isinstance(try_to_load_from_cache(model_id, "config.json"), str):
        pytest.skip(f"{model_id} is not in the local Hugging Face cache, and this test does not download it")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, local_files_only=True, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa", use_kernels=False).to("cuda").eval()
    return model, tok


def _prompts(tok):
    rows = [json.loads(line) for line in GSM8K.read_text(encoding="utf-8").splitlines()][:ITEMS]
    return [tok.apply_chat_template([{"role": "user", "content": row["problem"]
                                     + "\nSolve it step by step and give the final answer."}],
                                    tokenize=False, add_generation_prompt=True) for row in rows]


def _run(monkeypatch, model, tok, prompts, graphs):
    monkeypatch.setattr(G, "cuda_graph_decision",
                        lambda _model: (graphs, f"forced by the parity test: graphs {'on' if graphs else 'off'}"))
    texts, truncated = gr.generate(model, tok, prompts, "cuda", batch=BATCH, max_new=MAX_NEW, runtime="continuous",
                                   log=lambda *_: None)
    engine = G._ENGINES[model]
    assert engine.continuous, f"the run left continuous batching: {engine.why}"
    assert gr._fell_back(model) is None, "continuous batching fell back during the parity run"
    assert engine.cuda_graphs is graphs, "the run did not record the decision it was forced to"
    return texts, truncated


@pytest.mark.parametrize("model_id", MODELS)
def test_greedy_replies_are_byte_identical_with_cuda_graphs_on_and_off(monkeypatch, model_id):
    if not G.CUDA_GRAPHS_RELEASE_OK:
        pytest.skip("CUDA graphs fail on this transformers release, so there is no graphs-on run to compare; "
                    "this guard runs once G.CUDA_GRAPHS_RELEASE_OK is set")
    model, tok = _load(model_id)
    prompts = _prompts(tok)
    try:
        off_texts, off_truncated = _run(monkeypatch, model, tok, prompts, graphs=False)
        on_texts, on_truncated = _run(monkeypatch, model, tok, prompts, graphs=True)
        assert len(on_texts) == len(off_texts) == ITEMS
        mismatched = [i for i, (a, b) in enumerate(zip(off_texts, on_texts, strict=False)) if a.encode() != b.encode()]
        assert not mismatched, f"{model_id}: replies differ with graphs on at items {mismatched[:10]}"
        assert on_truncated == off_truncated, f"{model_id}: truncation flags differ with graphs on"
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
