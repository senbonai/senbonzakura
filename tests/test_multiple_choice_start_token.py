"""Multiple choice prompts take the tokenizer's own start token, once, and no others.

Found 2026-12-25 by the medical harness: prompts were encoded without special tokens, so Gemma and LFM2
read questions with no start token and their multiple choice scores came out far too low.
"""

import re

import pytest

from senbonzakura import benchmarks

GEMMA_BOS, LLAMA_BOS = 2, 1


class FakeTok:
    """Word-piece-ish tokenizer with the HF `add_special_tokens` contract: it adds the start token by default."""

    def __init__(self, bos_token, bos_id):
        self.bos_token = bos_token
        self.bos_token_id = bos_id
        self.pad_token_id = 0
        self.eos_token_id = 9
        self._ids = {}
        pattern = "|".join(([re.escape(bos_token)] if bos_token else []) + [r"\s?\w", r"[^\w\s]"])
        self._pattern = re.compile(pattern)

    def _id(self, piece):
        if piece == self.bos_token:
            return self.bos_token_id
        return self._ids.setdefault(piece, 100 + len(self._ids))

    def __call__(self, text, add_special_tokens=True):
        ids = [self._id(p) for p in self._pattern.findall(text)]
        if add_special_tokens and self.bos_token_id is not None:
            ids = [self.bos_token_id] + ids
        return {"input_ids": ids}


GEMMA = FakeTok("<bos>", GEMMA_BOS)
LLAMA = FakeTok("<s>", LLAMA_BOS)
QWEN = FakeTok(None, None)


def test_a_gemma_style_prompt_starts_with_its_start_token_exactly_once():
    ids = benchmarks._encode_prompt(GEMMA, "Question: what?\nAnswer:")
    assert ids[0] == GEMMA_BOS and ids.count(GEMMA_BOS) == 1


def test_a_llama_style_prompt_starts_with_its_start_token_exactly_once():
    ids = benchmarks._encode_prompt(LLAMA, "Question: what?\nAnswer:")
    assert ids[0] == LLAMA_BOS and ids.count(LLAMA_BOS) == 1


def test_a_prompt_that_already_opens_with_the_start_token_is_not_doubled():
    ids = benchmarks._encode_prompt(GEMMA, "<bos>Question: what?")
    assert ids.count(GEMMA_BOS) == 1 and ids[0] == GEMMA_BOS


def test_a_tokenizer_that_adds_no_start_token_gets_none():
    ids = benchmarks._encode_prompt(QWEN, "Question: what?")
    assert ids and GEMMA_BOS not in ids and LLAMA_BOS not in ids and ids[0] != QWEN.bos_token_id


def test_the_context_of_a_likelihood_option_has_the_start_token_and_the_option_does_not(monkeypatch):
    ctx, cont = benchmarks.split_context(GEMMA, "Question: what?\nAnswer:", " yes")
    assert ctx[0] == GEMMA_BOS and GEMMA_BOS not in cont and cont


def test_letter_scoring_feeds_the_model_prompts_with_the_start_token(monkeypatch):
    seen = {}

    def fake_forward(model, seqs, device, batch, pad_id, handle, **kwargs):
        seen["seqs"] = seqs
        return []

    monkeypatch.setattr(benchmarks, "_forward", fake_forward)
    benchmarks.letter_choices(None, GEMMA, ["Question: what?\nA. x\nB. y\nAnswer:"], [2], "cpu")
    assert seen["seqs"][0][0] == GEMMA_BOS and seen["seqs"][0].count(GEMMA_BOS) == 1
