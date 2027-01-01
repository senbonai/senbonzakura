# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""One real repository for each of compressed-tensors, tiktoken and protobuf, through the shared loader."""
import pytest
import torch

from senbonzakura import cli, modelload

pytestmark = pytest.mark.xdist_group("real-model")

COMPRESSED = "RedHatAI/Qwen3-0.6B-FP8-dynamic"
TIKTOKEN = "moonshotai/Kimi-Linear-48B-A3B-Instruct"
SENTENCEPIECE = "rinna/japanese-gpt-neox-small"


def _next_logits(model, tok, prompt):
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(next(model.parameters()).device)
    with torch.no_grad():
        return model(input_ids=ids["input_ids"]).logits[0, -1].float()


@pytest.mark.needs_model_cache(COMPRESSED)
def test_a_compressed_tensors_checkpoint_loads_and_answers():
    model, tok = cli.load_model_and_tokenizer(COMPRESSED, device="cpu", log=lambda m: None)

    assert model.senbon_load["quant_method"] == "compressed-tensors"
    logits = _next_logits(model, tok, "The capital of France is")
    assert torch.isfinite(logits).all()
    top = [tok.decode([int(i)]).strip() for i in logits.topk(5).indices]
    assert "Paris" in top, top


@pytest.mark.needs_model_cache(TIKTOKEN)
def test_a_tokenizer_shipped_as_a_tiktoken_file_loads_and_round_trips():
    tok = modelload.load_tokenizer(TIKTOKEN, needs_chat_template=False)

    text = "The capital of France is Paris. 日本の首都は東京です。"
    ids = tok.encode(text, add_special_tokens=False)
    assert 0 < len(ids) < len(text)
    assert tok.decode(ids) == text


@pytest.mark.needs_model_cache(SENTENCEPIECE)
def test_a_model_with_a_sentencepiece_file_and_no_tokenizer_json_loads():
    model, tok = cli.load_model_and_tokenizer(SENTENCEPIECE, device="cpu", needs_chat_template=False,
                                              log=lambda m: None)

    text = "日本の首都は東京です。"
    ids = tok.encode(text, add_special_tokens=False)
    assert tok.decode(ids) == text
    assert max(ids) < model.config.vocab_size
    assert torch.isfinite(_next_logits(model, tok, text)).all()
