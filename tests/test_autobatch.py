# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Auto sized padded batches: order restored, sizes that grow and shrink, out of memory retried, nothing lost.

The sizing rules are driven by a scripted card, which answers as a card with a known cost per token position would.
The generation tests use a tiny random Llama built here, and the last group needs a CUDA card.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tokenizers")
pytest.importorskip("transformers")

from test_generation_runtime import PROMPTS, _tiny_model, _tiny_tokenizer  # noqa: E402

from senbonzakura import autobatch as B  # noqa: E402
from senbonzakura import generation_runtime, score  # noqa: E402

pytestmark = pytest.mark.xdist_group("real-model")

GIB = 2**30
CELL = 2**20
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA card")


class Card:
    """A card where each token position of each row takes `cost` bytes, and a batch over `holds` bytes fails."""

    def __init__(self, free=4 * GIB, total=6 * GIB, cost=CELL, holds=None):
        self.free, self.total, self.cost, self.holds = free, total, cost, holds
        self.peak = self.releases = 0
        self.calls = []

    def free_total(self):
        return self.free, self.total

    def start(self):
        self.peak = 0

    def used(self):
        return self.peak

    def release(self):
        self.releases += 1

    def writer(self, lengths, max_new):
        def generate(positions):
            width = max(lengths[i] for i in positions) + max_new
            self.peak = self.cost * len(positions) * width
            if self.holds is not None and self.peak > self.holds:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate a lot\nmore text")
            self.calls.append(list(positions))
            return [f"reply {i}" for i in positions], width

        return generate


def _run(card, lengths, max_new=10, **kw):
    lines = []
    results, record = B.run(lengths, max_new, card.writer(lengths, max_new), memory=card, log=lines.append, **kw)
    assert results == [f"reply {i}" for i in range(len(lengths))]
    written = [i for call in card.calls for i in call]
    assert sorted(written) == list(range(len(lengths)))
    assert written == B.longest_first(lengths)
    return record, lines


def test_longest_first_keeps_ties_in_their_given_order():
    assert B.longest_first([2, 5, 2, 9]) == [3, 1, 0, 2]


def test_no_prompts_gives_no_batches():
    card = Card()
    results, record = B.run([], 8, card.writer([], 8), memory=card, log=None)
    assert results == [] and record["sizes"] == []


def test_the_batch_grows_while_there_is_room():
    # 3 GiB of budget, 1 MiB a cell, rows 110 wide: 27 fit. A first guess of 4 MiB a cell starts at 6.
    record, lines = _run(Card(), [100] * 200, cell=4 * CELL)
    assert record["sizes"][:4] == [6, 12, 24, 27]
    assert any("padded batch 6 to 12" in line and "it left room" in line for line in lines)
    assert record["margin_bytes"] == GIB and record["free_bytes"] == 4 * GIB


def test_the_batch_shrinks_when_headroom_is_below_the_margin():
    record, lines = _run(Card(), [100] * 200, cell=CELL // 4)
    assert record["sizes"][:2] == [111, 27]
    assert any("less than the margin" in line for line in lines)


def test_shorter_prompts_later_let_the_batch_grow():
    record, _ = _run(Card(), [500] * 30 + [20] * 200, cell=CELL)
    assert record["sizes"][0] == 6 and max(record["sizes"]) == 96


def test_out_of_memory_halves_the_batch_and_writes_the_same_prompts_again():
    card = Card(holds=110 * CELL * 10)
    record, lines = _run(card, [100] * 40, cell=CELL // 4)
    assert record["oom_retries"] >= 1 and card.releases >= 1
    assert max(record["sizes"]) <= 10
    assert any("ran out of memory, halved to 20 and written again from reply 1 of 40" in line for line in lines)
    assert not any("more text" in line for line in lines)


def test_the_batch_does_not_grow_back_to_a_size_that_ran_out():
    record, _ = _run(Card(holds=110 * CELL * 26), [100] * 200, cell=4 * CELL)
    assert record["oom_retries"] == 1
    assert record["sizes"][:5] == [6, 12, 24, 13, 13]
    assert max(record["sizes"][3:]) == 13


def test_out_of_memory_on_one_prompt_is_raised():
    card = Card(holds=1)
    write = card.writer([5, 5], 2)
    asked = []

    def generate(positions):
        asked.append(len(positions))
        assert len(asked) < 5, "a batch of one that ran out of memory was written again"
        return write(positions)

    with pytest.raises(torch.cuda.OutOfMemoryError):
        B.run([5, 5], 2, generate, memory=card, log=lambda _line: None)
    assert asked == [2, 1]


def test_any_other_error_is_raised_unchanged():
    def broken(_positions):
        raise ValueError("not memory")

    with pytest.raises(ValueError, match="not memory"):
        B.run([5, 5], 2, broken, memory=Card(), log=lambda _line: None)


def test_another_error_from_a_larger_batch_is_not_written_again():
    calls = []

    def fails_once(positions):
        calls.append(positions)
        if len(calls) == 1:
            raise ValueError("not memory")
        return [0] * len(positions), 10

    with pytest.raises(ValueError, match="not memory"):
        B.run([5, 5], 2, fails_once, memory=Card(), log=lambda _line: None)
    assert len(calls) == 1


def test_the_bounds_hold():
    record, _ = _run(Card(), [100] * 40, cell=1, settings=B.Settings(max_batch=8))
    assert max(record["sizes"]) == 8
    record, _ = _run(Card(free=GIB // 2), [100] * 5, cell=CELL)
    assert record["sizes"] == [1] * 5


def test_the_margin_is_the_share_or_the_floor():
    assert B.Settings().margin(6 * GIB) == GIB
    assert B.Settings().margin(24 * GIB) == int(24 * GIB * 0.10)


def test_the_same_card_and_input_give_the_same_sizes():
    lengths = [(7 * i) % 90 + 5 for i in range(150)]
    first, _ = _run(Card(free=4 * GIB + 1000), lengths, cell=CELL)
    second, _ = _run(Card(free=4 * GIB + 400 * 2**20), lengths, cell=CELL)
    assert first == second


def test_a_batch_the_card_reports_no_memory_for_keeps_its_size():
    record, _ = _run(Card(cost=0), [100] * 40, cell=4 * CELL)
    assert record["sizes"] == [6, 6, 6, 6, 6, 6, 4]


def test_a_model_that_declares_too_little_starts_at_the_fixed_size():
    record, _ = _run(Card(), [100] * 40, cell=None)
    assert record["sizes"][0] == B.FIXED_BATCH


def test_without_a_card_the_batches_are_fixed_and_order_is_restored():
    card = Card()
    lengths = [3, 9, 1] * 12
    lines = []
    results, record = B.run(lengths, 4, card.writer(lengths, 4), memory=None, log=lines.append)
    assert results == [f"reply {i}" for i in range(36)]
    assert record["sizes"] == [16, 16, 4] and "free_bytes" not in record
    assert "no single CUDA card" in lines[0]


# THE MODEL'S SIDE

def test_a_model_on_a_processor_has_no_card():
    assert B.card_of(_tiny_model(_tiny_tokenizer())) is None


def test_a_model_over_several_devices_has_no_card():
    model = SimpleNamespace(device=torch.device("cuda"), hf_device_map={"a": 0, "b": 1})
    assert B.card_of(model) is None


def test_the_cell_guess_reads_the_models_shape():
    model = _tiny_model(_tiny_tokenizer())
    assert B.cell_bytes(model) == B.ACTIVATION_FACTOR * 2 * 2 * 4 * 8 * 4
    assert B.cell_bytes(SimpleNamespace(config=SimpleNamespace())) is None


# THE TWO PADDED LOOPS

def test_the_refusal_loop_gives_the_same_replies_in_the_same_order_when_auto_sized():
    tok = _tiny_tokenizer()
    model = _tiny_model(tok)
    fixed = score._padded_generate(model, tok, PROMPTS, "cpu", 16, 8)
    B.start(model)
    auto = score._padded_generate(model, tok, PROMPTS, "cpu", None, 8, log=lambda _line: None)
    assert auto == fixed
    [record] = B.records(model)
    assert record["sizes"] == [6] and record["order"] == B.ORDER and len(record["input_digest"]) == 64


def test_the_refusal_loop_auto_sizes_with_the_refusal_stop_on():
    tok = _tiny_tokenizer()
    model = _tiny_model(tok)
    replies = score._padded_generate(model, tok, PROMPTS, "cpu", None, 4, early_stop=True, log=lambda _line: None)
    assert len(replies) == len(PROMPTS)


@pytest.mark.parametrize("runtime", ["static", "continuous"])
def test_the_benchmark_loop_gives_the_same_replies_in_the_same_order_when_auto_sized(runtime):
    tok = _tiny_tokenizer()
    model = _tiny_model(tok)
    lines = []
    fixed = generation_runtime.generate(model, tok, PROMPTS, "cpu", batch=16, max_new=8, runtime=runtime,
                                        log=lines.append)
    auto = generation_runtime.generate(model, tok, PROMPTS, "cpu", batch=None, max_new=8, runtime=runtime,
                                       log=lines.append, heartbeat=0.0)
    assert auto == fixed
    assert [p["sizes"] for p in B.records(model)] == [[6]]


def test_score_leaves_the_batch_unset_unless_given():
    args = ["--model", "m", "--eval", "e", "--out", "o"]
    assert score.build_parser().parse_args(args).batch is None
    assert score.build_parser().parse_args([*args, "--batch", "4"]).batch == 4


# ON A REAL CARD

def _card_model():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=100, hidden_size=1024, intermediate_size=2048, num_hidden_layers=4,
                      num_attention_heads=8, num_key_value_heads=8, max_position_embeddings=1024,
                      pad_token_id=0, bos_token_id=1, eos_token_id=2)
    model = LlamaForCausalLM(cfg).eval().to("cuda")
    model.config._attn_implementation = "sdpa"
    return model


@needs_cuda
def test_the_card_reports_the_peak_of_one_batch():
    memory = B.CardMemory(torch.device("cuda"))
    free, total = memory.free_total()
    assert 0 < free <= total
    memory.start()
    held = torch.zeros(64 * 2**20, dtype=torch.uint8, device="cuda")
    del held
    assert memory.used() >= 64 * 2**20
    memory.release()


@needs_cuda
def test_a_real_out_of_memory_is_recovered_with_every_prompt_written_once():
    tok = _tiny_tokenizer()
    model = _card_model()
    lengths = [200] * 64
    calls = []

    def generate(positions):
        ids = torch.ones((len(positions), 200), dtype=torch.long, device="cuda")
        out = model.generate(ids, max_new_tokens=64, min_new_tokens=64, do_sample=False, pad_token_id=0)
        calls.append(list(positions))
        return [int(p) for p in positions], out.shape[1]

    memory = B.card_of(model)
    assert isinstance(memory, B.CardMemory)
    torch.cuda.empty_cache()
    total = torch.cuda.mem_get_info()[1]
    torch.cuda.set_per_process_memory_fraction((torch.cuda.memory_reserved() + 600 * 2**20) / total)
    lines = []
    try:
        results, record = B.run(lengths, 64, generate, memory=memory, cell=1, log=lines.append)
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0)
    assert results == list(range(64))
    assert sorted(i for call in calls for i in call) == list(range(64))
    assert record["oom_retries"] >= 1
    assert tok is not None


@needs_cuda
def test_two_runs_on_one_card_give_the_same_sizes_and_replies():
    tok = _tiny_tokenizer()
    model = _tiny_model(tok).to("cuda")
    prompts = [p * n for n in range(1, 8) for p in PROMPTS]

    def run():
        B.start(model)
        replies = score._padded_generate(model, tok, prompts, "cuda", None, 8, log=lambda _line: None)
        return replies, B.records(model)

    assert run() == run()
