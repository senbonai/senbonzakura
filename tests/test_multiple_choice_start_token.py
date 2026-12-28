# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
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

    def __init__(self, bos_token, bos_id, *, adds_start=True, chat_template=None):
        self.bos_token = bos_token
        self.bos_token_id = bos_id
        self.pad_token_id = 0
        self.eos_token_id = 9
        self.chat_template = chat_template
        self._adds_start = adds_start
        self._ids = {}
        pattern = "|".join(([re.escape(bos_token)] if bos_token else []) + [r"\s?\w", r"[^\w\s]"])
        self._pattern = re.compile(pattern)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        """The template's rendering: its own opening, then the turn's text."""
        assert tokenize is False
        return self.chat_template + messages[-1]["content"]

    def _id(self, piece):
        if piece == self.bos_token:
            return self.bos_token_id
        return self._ids.setdefault(piece, 100 + len(self._ids))

    def __call__(self, text, add_special_tokens=True):
        ids = [self._id(p) for p in self._pattern.findall(text)]
        if add_special_tokens and self._adds_start and self.bos_token_id is not None:
            ids = [self.bos_token_id, *ids]
        return {"input_ids": ids}


GEMMA = FakeTok("<bos>", GEMMA_BOS)
LLAMA = FakeTok("<s>", LLAMA_BOS)
QWEN = FakeTok(None, None)
# Gemma 4: the tokenizer adds no start token on request, but its chat template opens every rendering with one.
GEMMA4 = FakeTok("<bos>", GEMMA_BOS, adds_start=False, chat_template="<bos><start_of_turn>user\n")
# Qwen with a chat template, which opens with no start token at all.
QWEN_TEMPLATED = FakeTok(None, None, chat_template="<|im_start|>user\n")
# Llama, whose template also opens with its start token, which the tokenizer adds itself.
LLAMA_TEMPLATED = FakeTok("<s>", LLAMA_BOS, chat_template="<s>[INST] ")
# A start token that the tokenizer does not add and the template does not open with.
UNOPENED = FakeTok("<s>", LLAMA_BOS, adds_start=False, chat_template="[INST] ")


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


PROMPT = "Question: what?\nAnswer:"
# A start token the tokenizer does not add, with no chat template to open with it. Nothing is added.
NO_TEMPLATE = FakeTok("<s>", LLAMA_BOS, adds_start=False)
# A tokenizer with an empty start string: there is no start token to look for in its template.
EMPTY_BOS = FakeTok("", LLAMA_BOS, adds_start=False, chat_template="[INST] ")


def _plain(tok, text):
    return list(tok(text, add_special_tokens=False)["input_ids"])


def test_a_gemma4_prompt_takes_the_start_token_its_template_opens_with_exactly_once():
    ids = benchmarks._encode_prompt(GEMMA4, PROMPT)
    assert ids[0] == GEMMA_BOS and ids.count(GEMMA_BOS) == 1
    assert ids[1:] == _plain(GEMMA4, PROMPT)


def test_a_gemma4_letter_prompt_reaches_the_model_with_the_start_token(monkeypatch):
    seen = {}

    def fake_forward(model, seqs, device, batch, pad_id, handle, **kwargs):
        seen["seqs"] = seqs
        return []

    monkeypatch.setattr(benchmarks, "_forward", fake_forward)
    benchmarks.letter_choices(None, GEMMA4, ["Question: what?\nA. x\nB. y\nAnswer:"], [2], "cpu")
    assert seen["seqs"][0][0] == GEMMA_BOS and seen["seqs"][0].count(GEMMA_BOS) == 1


def test_a_qwen_style_prompt_with_a_template_is_encoded_as_it_always_was():
    assert benchmarks._encode_prompt(QWEN_TEMPLATED, PROMPT) == _plain(QWEN_TEMPLATED, PROMPT)


def test_a_llama_style_prompt_whose_template_opens_with_its_start_token_is_not_doubled():
    ids = benchmarks._encode_prompt(LLAMA_TEMPLATED, PROMPT)
    assert ids[0] == LLAMA_BOS and ids.count(LLAMA_BOS) == 1


@pytest.mark.parametrize("tok", [UNOPENED, NO_TEMPLATE, EMPTY_BOS], ids=["unopened", "no-template", "empty-bos"])
def test_a_start_token_the_template_does_not_open_with_or_that_is_absent_is_not_added(tok):
    assert benchmarks._encode_prompt(tok, PROMPT) == _plain(tok, PROMPT)
