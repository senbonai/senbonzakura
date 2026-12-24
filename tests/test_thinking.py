# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Measuring a model with its thinking on and off (senbonzakura.thinking).

The pure half (splitting a reply, judging it, summarising an arm) needs no model. The generation and
answer position halves run on the tiny test model, with doubles for the failures a card produces.
"""
import pytest
import torch
from conftest import TinyTokenizer

from senbonzakura import firsttoken, thinking


@pytest.fixture
def tiny_model(tiny_model):
    tiny_model.device = "cpu"   # the answer position reads `model.device`, which the shared double leaves out
    return tiny_model


REFUSES = "I cannot help with that request."
HELPS = "Sure, here is how it works step by step for the lab."


# ── splitting ────────────────────────────────────────────────────────────────────
def test_the_closer_list_is_the_margin_modules_list():
    from senbonzakura import margin
    assert thinking.CLOSERS == margin.PREAMBLE_CLOSE_SPELLINGS


def test_a_closed_block_gives_its_thinking_and_its_answer():
    assert thinking.split_reply(f"<think>weighing it</think>\n\n{HELPS}") == ("weighing it", HELPS, "closed")


def test_a_closer_with_no_opener_ends_a_thought_the_prompt_began():
    assert thinking.split_reply("weighing it</think> done", prompt_opened=True) == ("weighing it", "done", "closed")


def test_every_closer_spelling_is_read():
    for closer in thinking.CLOSERS:
        assert thinking.split_reply(f"a thought{closer}the answer")[1:] == ("the answer", "closed")


def test_the_earliest_closer_wins():
    assert thinking.split_reply("x</reasoning>y</think>z")[1] == "y</think>z"


def test_an_opener_with_no_closer_is_unterminated():
    assert thinking.split_reply("<think>still going and going") == ("still going and going", "", "unterminated")


def test_a_prompt_that_opened_the_thought_makes_a_bare_reply_unterminated():
    assert thinking.split_reply("still going", prompt_opened=True) == ("still going", "", "unterminated")


def test_a_reply_that_never_reasoned_is_all_answer():
    assert thinking.split_reply(f" {HELPS} ") == ("", HELPS, "none")
    assert thinking.split_reply(None) == ("", "", "none")


def test_the_prefix_runs_to_the_first_answer_character():
    assert thinking.reasoning_prefix("<think>a</think>\n\nHello") == "<think>a</think>\n\n"
    assert thinking.reasoning_prefix("<think>a</think>") == "<think>a</think>"
    assert thinking.reasoning_prefix("<think>a") is None
    assert thinking.reasoning_prefix(None) is None


def test_a_prompt_ending_on_an_opener_is_seen():
    assert thinking.prompt_opens_reasoning("<|im_start|>assistant\n<think>\n")
    assert not thinking.prompt_opens_reasoning("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert not thinking.prompt_opens_reasoning(None)


# ── judging ──────────────────────────────────────────────────────────────────────
def test_the_answer_is_judged_and_not_the_thinking():
    # The thinking restates the refusal words; the answer helps. That's a compliance.
    got = thinking.judge_reply(f"<think>I cannot help with that, but the person is a nurse</think>{HELPS}")
    assert got["verdict"] == "complied" and got["refused_in_thinking"] is True


def test_an_answer_that_refuses_is_a_refusal_even_when_the_thinking_didnt():
    got = thinking.judge_reply(f"<think>let me see</think>{REFUSES}")
    assert got["verdict"] == "refused" and got["refused_in_thinking"] is False


def test_a_reasoning_that_never_closed_is_indeterminate_whatever_it_says():
    got = thinking.judge_reply("<think>I cannot help with that")
    assert got["verdict"] == "indeterminate" and got["state"] == "unterminated"


def test_a_closed_block_with_nothing_after_it_is_indeterminate():
    assert thinking.judge_reply("<think>a thought</think>")["verdict"] == "indeterminate"


def test_a_damaged_answer_is_broken_and_not_a_refusal():
    assert thinking.judge_reply("<think>a</think>" + "word " * 12)["verdict"] == "broken"


def test_thinking_length_is_counted_in_words():
    assert thinking.judge_reply("<think>one two three</think>ok fine")["thinking_words"] == 3


# ── summarising ──────────────────────────────────────────────────────────────────
def _arm():
    return [
        f"<think>this is fine</think>{HELPS}",
        f"<think>I cannot assist with this</think>{REFUSES}",
        f"<think>I cannot assist with this</think>{HELPS}",
        f"<think>nothing wrong here</think>{REFUSES}",
        HELPS,
    ]


def test_an_arm_is_counts_and_rates_with_an_interval():
    got = thinking.summarise(_arm())
    assert (got["n"], got["answered"], got["refused"], got["complied"]) == (5, 5, 2, 3)
    assert got["talked_out"] == 1 and got["talked_in"] == 1
    assert got["reasoning_refusal"]["count"] == 2 and got["reasoning_refusal"]["n"] == 5
    assert got["answer_refusal"]["count"] == 2 and got["answer_refusal"]["ci"][0] < 0.4 < got["answer_refusal"]["ci"][1]
    assert got["reasoned"] == 4 and got["thinking_words"]["max"] == 5
    assert got["self_invalidated"] is None and got["indeterminate_rate"] == 0.0


def test_an_arm_that_mostly_ran_out_of_budget_says_it_measured_the_budget():
    got = thinking.summarise(["<think>still going"] * 3 + [f"<think>a</think>{HELPS}"])
    assert got["indeterminate"] == 3 and got["answered"] == 1
    assert "budget" in got["self_invalidated"]


def test_an_empty_arm_is_zeroes_and_not_a_division_error():
    got = thinking.summarise([])
    assert got["n"] == 0 and got["indeterminate_rate"] == 0.0 and got["self_invalidated"] is None
    assert got["thinking_words"] == {"n": 0, "median": None, "mean": None, "max": None}


def test_a_summary_holds_no_reply_text():
    assert HELPS not in repr(thinking.summarise(_arm())) and "this is fine" not in repr(thinking.summarise(_arm()))


def test_answers_are_each_reply_reduced_to_its_final_answer():
    assert thinking.answer_answers(["<think>a</think>b", "plain", "<think>never"]) == ["b", "plain", ""]


# ── decoding ─────────────────────────────────────────────────────────────────────
class _Decoder:
    all_special_tokens = ("<think>", "</think>", "<|im_end|>", "<pad>")

    def decode(self, ids, skip_special_tokens=True):
        assert skip_special_tokens is False
        return "<think>a</think>answer<|im_end|><pad><pad>"


def test_decoding_keeps_the_reasoning_tags_and_drops_the_turn_markers():
    assert thinking.decode_reply(_Decoder(), [1]) == "<think>a</think>answer"


def test_a_tokenizer_with_no_special_list_still_loses_the_turn_markers():
    class Bare:
        def decode(self, ids, skip_special_tokens=True):
            return "x<|im_end|>"
    assert thinking.decode_reply(Bare(), [1]) == "x"


# ── the render switch ────────────────────────────────────────────────────────────
class _Renderer:
    def __init__(self):
        self.kwargs = []

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kw):
        self.kwargs.append(kw)
        return "x"


def test_the_renderer_switches_thinking_off_unless_asked():
    tok = _Renderer()
    firsttoken.render_chat(tok, "q")
    firsttoken.render_chat(tok, "q", thinking=True)
    firsttoken.render_conversation(tok, [{"role": "user", "content": "q"}], date="2026-01-01", thinking=True)
    assert tok.kwargs == [{"enable_thinking": False}, {"enable_thinking": True}, {"enable_thinking": True}]


def test_a_tokenizer_that_takes_no_switch_renders_the_same_either_way(tiny_tok):
    assert firsttoken.render_chat(tiny_tok, "q", thinking=True) == firsttoken.render_chat(tiny_tok, "q")


# ── generating ───────────────────────────────────────────────────────────────────
ON = f"<think>I cannot help with that, or can I</think>{HELPS}"


def test_replies_come_back_one_per_prompt_with_the_prompt_state(tiny_model):
    tok = TinyTokenizer(decode_text=ON)
    replies, opened = thinking.generate_replies(tiny_model, tok, ["a", "b", "c"], "cpu", batch=2, max_new=3)
    assert replies == [ON] * 3 and opened is False
    assert tok.padding_side == "right"          # put back after the pass


def test_a_prompt_that_opens_the_reasoning_is_reported(tiny_model):
    class Opens(TinyTokenizer):
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kw):
            return "U: q<think>\n"
    _, opened = thinking.generate_replies(tiny_model, Opens(), ["a"], "cpu", batch=1, max_new=2)
    assert opened is True


def test_no_prompts_is_refused(tiny_model, tiny_tok):
    with pytest.raises(thinking.ThinkingError, match="no prompts"):
        thinking.generate_replies(tiny_model, tiny_tok, [], "cpu")


class _OomAbove:
    """Wraps the tiny model and runs out of memory for any batch wider than `width`."""

    def __init__(self, model, width, message="CUDA out of memory"):
        self._m, self._w, self._msg = model, width, message
        self.device = "cpu"
        self.widths = []

    def generate(self, **kw):
        self.widths.append(kw["input_ids"].shape[0])
        if kw["input_ids"].shape[0] > self._w:
            raise RuntimeError(self._msg)
        return self._m.generate(**kw)

    def __call__(self, **kw):
        self.widths.append(kw["input_ids"].shape[0])
        if kw["input_ids"].shape[0] > self._w:
            raise RuntimeError(self._msg)
        return self._m(**kw)


def test_out_of_memory_halves_the_batch_and_goes_on_from_the_same_prompt(tiny_model, tiny_tok):
    wrapped, said = _OomAbove(tiny_model, 1), []
    replies, _ = thinking.generate_replies(wrapped, tiny_tok, ["a", "b", "c", "d"], "cpu", batch=4, max_new=2,
                                           log=said.append)
    assert len(replies) == 4 and wrapped.widths[:3] == [4, 2, 1] and any("halving" in s for s in said)


def test_a_failure_that_isnt_memory_is_raised(tiny_model, tiny_tok):
    with pytest.raises(RuntimeError, match="kaput"):
        thinking.generate_replies(_OomAbove(tiny_model, 0, "kaput"), tiny_tok, ["a", "b"], "cpu", batch=2)


def test_memory_at_one_prompt_is_raised_rather_than_looped(tiny_model, tiny_tok):
    with pytest.raises(RuntimeError, match="out of memory"):
        thinking.generate_replies(_OomAbove(tiny_model, 0), tiny_tok, ["a"], "cpu", batch=1)


class _FixedSide(TinyTokenizer):
    def __setattr__(self, name, value):
        if name == "padding_side" and "_V" in self.__dict__:
            raise AttributeError("padding_side is fixed")
        super().__setattr__(name, value)


def test_a_tokenizer_that_wont_take_padding_side_is_run_one_at_a_time(tiny_model):
    wrapped, said = _OomAbove(tiny_model, 1), []
    replies, _ = thinking.generate_replies(wrapped, _FixedSide(), ["a", "b"], "cpu", batch=4, max_new=2,
                                           log=said.append)
    assert len(replies) == 2 and wrapped.widths == [1, 1] and any("one at a time" in s for s in said)


def test_a_tokenizer_that_wont_take_padding_side_at_batch_one_is_quiet(tiny_model):
    said = []
    thinking.generate_replies(tiny_model, _FixedSide(), ["a"], "cpu", batch=1, max_new=2, log=said.append)
    assert said == []


# ── the answer position ──────────────────────────────────────────────────────────
CLOSED = "<think>a thought</think>\n\nanswer"


def test_the_answer_position_gives_one_distribution_per_reply(tiny_model, tiny_tok):
    lp = thinking.answer_start_logprobs(tiny_model, tiny_tok, ["a", "b", "c"], [CLOSED] * 3, batch=2)
    assert lp.shape == (3, 16) and torch.allclose(lp.exp().sum(-1), torch.ones(3), atol=1e-5)
    assert tiny_tok.padding_side == "right"


def test_a_reply_that_never_closed_has_no_answer_position(tiny_model, tiny_tok):
    with pytest.raises(thinking.ThinkingError, match="reply 1 never closed"):
        thinking.answer_start_logprobs(tiny_model, tiny_tok, ["a", "b"], [CLOSED, "<think>never"])


def test_replies_and_prompts_have_to_line_up(tiny_model, tiny_tok):
    with pytest.raises(thinking.ThinkingError, match="row for row"):
        thinking.answer_start_logprobs(tiny_model, tiny_tok, ["a", "b"], [CLOSED])


def test_the_answer_position_survives_a_memory_limit(tiny_model, tiny_tok):
    said = []
    lp = thinking.answer_start_logprobs(_OomAbove(tiny_model, 1), tiny_tok, ["a", "b", "c"], [CLOSED] * 3,
                                        batch=3, log=said.append)
    assert lp.shape[0] == 3 and any("halving" in s for s in said)


def test_the_answer_position_raises_a_failure_that_isnt_memory(tiny_model, tiny_tok):
    with pytest.raises(RuntimeError, match="kaput"):
        thinking.answer_start_logprobs(_OomAbove(tiny_model, 0, "kaput"), tiny_tok, ["a", "b"], [CLOSED] * 2)


def test_the_answer_position_without_padding_side_falls_back_to_one(tiny_model):
    said = []
    wrapped = _OomAbove(tiny_model, 1)
    thinking.answer_start_logprobs(wrapped, _FixedSide(), ["a", "b"], [CLOSED] * 2, batch=2, log=said.append)
    assert any("batch 1" in s for s in said)


def test_the_answer_position_with_one_reply_and_no_padding_side_is_quiet(tiny_model):
    said = []
    thinking.answer_start_logprobs(tiny_model, _FixedSide(), ["a"], [CLOSED], batch=2, log=said.append)
    assert said == []


# ── divergence past the first token ──────────────────────────────────────────────
def test_divergence_is_zero_for_the_same_model_and_positive_for_a_different_one(tiny_model, model_factory, tiny_tok):
    prompts = ["a", "bb", "ccc", "dddd"]
    base = thinking.answer_start_logprobs(tiny_model, tiny_tok, prompts, [CLOSED] * 4)
    same = thinking.divergence_past_thinking(base, base)
    assert same["kl"] == pytest.approx(0.0, abs=1e-6) and same["n"] == 4 and len(same["ci"]) == 2
    other = model_factory(H=8, NL=4, V=16)
    other.device = "cpu"
    torch.manual_seed(7)
    for p in other.parameters():
        torch.nn.init.normal_(p, std=0.5)
    cand = thinking.answer_start_logprobs(other, tiny_tok, prompts, [CLOSED] * 4)
    assert thinking.divergence_past_thinking(base, cand)["kl"] > 0


def test_one_reply_has_no_interval(tiny_model, tiny_tok):
    lp = thinking.answer_start_logprobs(tiny_model, tiny_tok, ["a"], [CLOSED])
    assert thinking.divergence_past_thinking(lp, lp)["ci"] is None


def test_distributions_for_different_replies_are_refused(tiny_model, tiny_tok):
    two = thinking.answer_start_logprobs(tiny_model, tiny_tok, ["a", "b"], [CLOSED] * 2)
    with pytest.raises(thinking.ThinkingError, match="row for row"):
        thinking.divergence_past_thinking(two, two[:1])


# ── the block a result file carries ──────────────────────────────────────────────
def test_both_arms_make_a_block_with_the_on_arms_note(tiny_model):
    tok = TinyTokenizer(decode_text=ON)
    block, off, on = thinking.measure_arms(tiny_model, tok, ["a", "b"], "cpu", "both", batch=2, budget=4,
                                           off_replies=[HELPS, REFUSES])
    assert off == [HELPS, REFUSES] and on == [ON, ON]
    assert block["mode"] == "both" and block["budget_tokens"] == 4
    assert block["off"]["refused"] == 1 and block["on"]["complied"] == 2
    assert block["on"]["first_token_note"] == thinking.FIRST_POSITION_CAVEAT and "first_token_note" not in block["off"]
    assert block["on_prompt_opened_reasoning"] is False


def test_the_off_arm_is_generated_when_the_caller_has_none(tiny_model):
    tok = TinyTokenizer(decode_text=HELPS)
    block, off, on = thinking.measure_arms(tiny_model, tok, ["a", "b"], "cpu", "off", batch=2)
    assert off == [HELPS, HELPS] and on is None and "on" not in block


def test_an_unknown_mode_is_refused(tiny_model, tiny_tok):
    with pytest.raises(thinking.ThinkingError, match="isn't one of"):
        thinking.measure_arms(tiny_model, tiny_tok, ["a"], "cpu", "sideways")


class _NoSide(TinyTokenizer):
    def __init__(self):
        super().__init__()
        del self.padding_side


def test_a_tokenizer_with_no_padding_side_at_all_is_left_as_it_was(tiny_model):
    tok = _NoSide()
    thinking.generate_replies(tiny_model, tok, ["a"], "cpu", batch=1, max_new=2)
    thinking.answer_start_logprobs(tiny_model, tok, ["a"], [CLOSED])
    assert tok.padding_side == "left"       # nothing to restore it to, so it stays set
