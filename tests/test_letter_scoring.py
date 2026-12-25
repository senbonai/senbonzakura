# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Letter scoring computes the output layer at the last position only, and changes no score.

A tiny Qwen3 with a Gemma 4 sized vocabulary (262,144) is the model: the vocabulary is what made a
batch of 16 letter prompts hold about 7 GB of logits. The old full pass is kept here as the reference,
and every letter pick and every last position logit must match it exactly, at any batch size.
"""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from _bench_fakes import WordTok  # noqa: E402

from senbonzakura import benchmarks as B  # noqa: E402

GEMMA_SCALE_VOCAB = 262144
PROMPTS = [
    "Question: one? A. x B. y Answer:",
    "Question: a longer question with more words in it? A. x B. y C. z D. w Answer:",
    "Question: two? A. x B. y Answer:",
    "Question: three words here? A. x B. y C. z Answer:",
]
COUNTS = [2, 4, 2, 3]


def _tiny_qwen3(layers=2):
    config = transformers.Qwen3Config(
        hidden_size=32, num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2,
        intermediate_size=64, vocab_size=GEMMA_SCALE_VOCAB)
    torch.manual_seed(7)
    return transformers.Qwen3ForCausalLM(config).eval()


class _Recording:
    """Wraps a model and records the shape of each output layer it computes."""

    def __init__(self, model):
        self.model = model
        self.device = torch.device("cpu")
        self.shapes = []

    def __call__(self, **kwargs):
        out = self.model(**kwargs)
        self.shapes.append(tuple(out.logits.shape))
        return out


def _full_reference_picks(model, tok, prompts, counts, batch):
    """The letter picks the way they were made before: a full pass, then the last row of each sequence."""
    letter_ids = [B._encode(tok, " " + ch)[0] for ch in B.LETTERS]

    def handle(i, logits):
        last = logits[-1]
        ids = torch.tensor(letter_ids[:counts[i]], device=last.device)
        return int(last[ids].argmax().item())

    seqs = [B._encode_prompt(tok, p) for p in prompts]
    return B._forward(model, seqs, "cpu", batch, B.pad_id_of(tok), handle)


def _full_reference_last_logits(model, tok, prompts, batch):
    seqs = [B._encode_prompt(tok, p) for p in prompts]
    return B._forward(model, seqs, "cpu", batch, B.pad_id_of(tok), lambda i, logits: logits[-1].clone())


def _last_only_last_logits(model, tok, prompts, batch):
    seqs = [B._encode_prompt(tok, p) for p in prompts]
    return B._forward(model, seqs, "cpu", batch, B.pad_id_of(tok), lambda i, last: last.clone(),
                      last_only=True)


@pytest.mark.parametrize("batch", [1, 2, 4])
def test_the_letter_picks_are_the_same_as_the_full_pass_at_every_batch_size(batch):
    tok = WordTok()
    model = _tiny_qwen3()
    got = B.letter_choices(model, tok, PROMPTS, COUNTS, "cpu", batch=batch)
    assert got == _full_reference_picks(model, tok, PROMPTS, COUNTS, batch)


def test_the_last_position_logits_are_bit_for_bit_the_full_pass_values():
    tok = WordTok()
    model = _tiny_qwen3()
    full = _full_reference_last_logits(model, tok, PROMPTS, batch=4)
    last_only = _last_only_last_logits(model, tok, PROMPTS, batch=4)
    assert len(full) == len(last_only) == len(PROMPTS)
    for a, b in zip(full, last_only, strict=True):
        assert a.shape == (GEMMA_SCALE_VOCAB,) and torch.equal(a, b)


def test_the_output_layer_is_computed_at_the_final_positions_not_the_whole_sequence():
    tok = WordTok()
    model = _Recording(_tiny_qwen3())
    B.letter_choices(model, tok, PROMPTS, COUNTS, "cpu", batch=len(PROMPTS))
    ((batch_rows, kept, vocab),) = [shape for shape in model.shapes]
    width = max(len(B._encode_prompt(tok, p)) for p in PROMPTS)
    assert batch_rows == len(PROMPTS) and vocab == GEMMA_SCALE_VOCAB
    # One row per distinct final position, which is at most the batch, never the full width.
    distinct = len({len(B._encode_prompt(tok, p)) for p in PROMPTS})
    assert kept == distinct < width


def test_a_batch_of_letter_prompts_no_longer_holds_full_vocabulary_logits_for_every_token():
    tok = WordTok()
    model = _Recording(_tiny_qwen3())
    B.letter_choices(model, tok, PROMPTS, COUNTS, "cpu", batch=len(PROMPTS))
    full_pass_elements = len(PROMPTS) * max(len(B._encode_prompt(tok, p)) for p in PROMPTS) * GEMMA_SCALE_VOCAB
    (shape,) = model.shapes
    assert shape[0] * shape[1] * shape[2] < full_pass_elements


def test_the_other_scorers_still_read_every_position():
    """Only letter scoring drops the other positions: loglik needs every one of them."""
    tok = WordTok()
    model = _Recording(_tiny_qwen3())
    seqs = [B._encode_prompt(tok, p) for p in PROMPTS[:2]]
    B._forward(model, seqs, "cpu", 2, B.pad_id_of(tok), lambda i, logits: logits.shape[0])
    (shape,) = model.shapes
    assert shape[1] == max(len(s) for s in seqs)
