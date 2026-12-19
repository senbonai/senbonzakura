# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Grouping the probe's prompts by length must not change one generated token.

WHY THIS IS THE TEST THE SPEEDUP HAD TO PASS. A batch is padded to its longest prompt, and those
pad positions are computed in the prefill and attended at every decode step. The probe's items
arrive in file order, where a long question and fifteen short ones travel together, so grouping
them by length first removes 28% of the bundled probe's padded prompt work. That is only worth
having if the greedy answers are the same answers: `abliterate` grades them against the bundled
reference in file order, and a token that moves moves a verdict.

The reference here is the loop as it stood before the change, written out rather than imported
because nothing in production should keep a second copy of it. The tokenizer's `decode` gives the
ids back as text, so the comparison is of ids and not of the same string produced twice: a decode
that dropped a token would hide exactly the failure this is looking for.
"""
import pytest
import torch

from senbonzakura import capability, firsttoken

# Lengths that file order interleaves badly and length order separates: at batch 4 the old path
# pads the two batches to 91 and 71 positions, the length order to 13 and 91.
LENGTHS = (3, 40, 7, 90, 12, 55, 4, 70)


def _tokenizer():
    """A real left-padding tokenizer over the printable ASCII range, one token per character.

    One token per character is the point: it makes a prompt's token length its length here, so the
    padding this test is about is exactly the padding the sort removes.
    """
    import transformers
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers
    chars = [chr(c) for c in range(32, 127)]
    vocab = {"[PAD]": 0, "[UNK]": 1, **{c: i + 2 for i, c in enumerate(chars)}}
    core = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))  # noqa: S106
    core.pre_tokenizer = pre_tokenizers.Split(Regex("."), "isolated")
    tok = transformers.PreTrainedTokenizerFast(
        tokenizer_object=core, pad_token="[PAD]", unk_token="[UNK]",  # noqa: S106
        padding_side="left", chat_template="{{ messages[0]['content'] }}>")
    tok.eos_token_id = vocab["~"]
    return tok


def _model(recorder=None):
    import transformers
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                   num_attention_heads=2, num_key_value_heads=2, vocab_size=97,
                                   pad_token_id=0, eos_token_id=None)
    # DOUBLE PRECISION, so a token that differs is a token the change moved and not a float32
    # rounding that happened to cross an argmax. In float32 the two batchings differ by about 1e-8
    # in the logits, which is four orders of magnitude below any real gap but not below zero.
    model = transformers.LlamaForCausalLM(cfg).eval().double()
    if recorder is None:
        return model
    real = model.generate

    def generate(input_ids=None, **kw):
        recorder.append(input_ids.shape[1])
        return real(input_ids=input_ids, **kw)
    model.generate = generate
    return model


class _Numbered:
    """The real tokenizer with a `decode` that gives the ids back, so ids can be compared."""

    def __init__(self, tok):
        self._tok = tok

    def __getattr__(self, name):
        return getattr(self._tok, name)

    def __call__(self, *args, **kwargs):
        return self._tok(*args, **kwargs)

    def apply_chat_template(self, *args, **kwargs):
        return self._tok.apply_chat_template(*args, **kwargs)

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(str(int(i)) for i in ids)


def _prompts():
    # A distinct leading character per item, so a result restored to the wrong position is a
    # different sequence rather than a plausible one.
    return [chr(ord("a") + i) * n for i, n in enumerate(LENGTHS)]


def _old_path(model, tok, prompts, batch, max_new):
    """The probe's generation loop as it stood before prompts were grouped by length."""
    gens, truncated = [], []
    eos = getattr(tok, "eos_token_id", None)
    for i in range(0, len(prompts), batch):
        chunk = prompts[i:i + batch]
        texts = [firsttoken.render_chat(tok, p) for p in chunk]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=2048)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        start = enc.input_ids.shape[1]
        for j in range(len(chunk)):
            new_tokens = out[j][start:]
            gens.append(tok.decode(new_tokens, skip_special_tokens=True))
            finished = eos is not None and bool((new_tokens == eos).any())
            truncated.append(not finished)
    return gens, truncated


def test_the_same_prompt_gets_the_same_tokens_in_length_order():
    tok = _Numbered(_tokenizer())
    prompts = _prompts()
    max_new = 5

    padded_then, padded_now = [], []
    old_gens, old_truncated = _old_path(_model(recorder=padded_then), tok, prompts, batch=4,
                                        max_new=max_new)
    new_gens, new_truncated = capability.generate_with_truncation(
        _model(recorder=padded_now), tok, prompts, "cpu", batch=4, max_new=max_new)

    assert new_gens == old_gens, (
        f"the length-sorted path changed a generation:\n  before {old_gens}\n  after  {new_gens}")
    # Token ids, not text: `decode` is the identity here, so a split is the id list.
    assert new_truncated == old_truncated
    # And the run is genuinely more compact, or this test would pass on a change that sorts nothing.
    assert sum(padded_now) < sum(padded_then), (
        f"the batch padded widths were {padded_then} before and {padded_now} after")


def test_the_order_is_a_permutation_and_ties_keep_file_order():
    prompts = ["aa", "b", "cc", "d", "e"]
    order, ordered = capability.in_length_order(prompts)
    assert sorted(order) == list(range(len(prompts)))
    assert ordered == [prompts[i] for i in order]
    assert ordered == ["b", "d", "e", "aa", "cc"]
    # Stable, so one probe batches identically on every run.
    assert capability.in_length_order(prompts) == (order, ordered)


def test_a_single_prompt_is_unchanged():
    tok = _Numbered(_tokenizer())
    gens, truncated = capability.generate_with_truncation(
        _model(), tok, ["only one"], "cpu", batch=16, max_new=3)
    assert len(gens) == 1 and gens[0] == _old_path(_model(), tok, ["only one"], 16, 3)[0][0]
    assert len(truncated) == 1


@pytest.mark.parametrize("batch", [1, 3])
def test_the_answers_come_back_in_file_order_whatever_the_batch(batch):
    tok = _Numbered(_tokenizer())
    prompts = _prompts()
    expected, _t = _old_path(_model(), tok, prompts, batch=batch, max_new=2)
    got, _t = capability.generate_with_truncation(
        _model(), tok, prompts, "cpu", batch=batch, max_new=2)
    assert got == expected
