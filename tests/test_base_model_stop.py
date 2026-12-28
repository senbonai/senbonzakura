# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Base model detection, and the answer line stop that applies to base models only.

Everything runs on CPU with a tiny random Llama and a character tokenizer that has a line break token, built here with
no download. The continuous runtime needs the CUDA gate and memory read patched (as in test_generation_runtime), which
runs transformers' real continuous batching on the CPU. A model whose head is forced to the line break token stops
every reply at once, which is the shape the stop is for: a base model that would otherwise run on to its budget.
"""
from __future__ import annotations

import inspect
import sys
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tokenizers")
pytest.importorskip("transformers")

from senbonzakura import basemodel as B  # noqa: E402
from senbonzakura import benchmarks  # noqa: E402
from senbonzakura import capability as C  # noqa: E402
from senbonzakura import generation_runtime as R  # noqa: E402
from senbonzakura import greedy as G  # noqa: E402

PROMPTS = ["hi there", "what is 2+2?", "x"]
PLAIN_RECORD = {"source": "bundled:plain", "sha256": "0" * 16, "audit": {}}
OWN_RECORD = {"source": "tokenizer", "sha256": None, "audit": {}}


def _tok(newline=True):
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3}
    for code in range(32, 127):
        vocab.setdefault(chr(code), len(vocab))
    if newline:
        vocab.setdefault("\n", len(vocab))
    raw = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))  # noqa: S106
    raw.pre_tokenizer = pre_tokenizers.Split(pattern=Regex(r"[\s\S]"), behavior="isolated")
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="<pad>", bos_token="<bos>",  # noqa: S106
                                  eos_token="<eos>", unk_token="<unk>")  # noqa: S106
    tok.padding_side = "left"
    tok.chat_template = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    return tok


def _llama(tok):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=512,
                      pad_token_id=0, bos_token_id=1, eos_token_id=[2, 7, 11])
    model = LlamaForCausalLM(cfg)
    model.config._attn_implementation = "sdpa"
    return model.eval()


def _forced_to(model, token_id):
    """The same model with its head set so the greedy choice is always `token_id`."""
    head = torch.nn.Linear(model.config.hidden_size, model.config.vocab_size, bias=True)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
        head.bias[token_id] = 50.0
    model.lm_head = head
    return model


@pytest.fixture
def tok():
    return _tok()


@pytest.fixture
def model(tok):
    return _llama(tok)


@pytest.fixture
def cuda_like(monkeypatch):
    """The card gate and the memory read say a CUDA card with room, so continuous batching runs on the CPU."""
    # On a Mac, transformers takes its MPS paths (memory reading, cache release) even for a model on the processor,
    # and on the virtualised macOS runners continuous batching then segfaults or hangs. The product never runs it
    # there, since it needs a CUDA card, so Linux and Windows carry these tests.
    if sys.platform == "darwin":
        pytest.skip("continuous batching needs a CUDA card, and faked on a Mac it segfaults or hangs in transformers")
    monkeypatch.setattr(G, "why_not_continuous", lambda _model: None)
    monkeypatch.setattr(G, "free_memory", lambda _device: 256 * 2**20)


class _NoWeakTok:
    """A tokenizer that cannot be held as a weak key, to reach the path that reads the vocabulary every time."""

    __slots__ = ("pieces",)

    def __init__(self, pieces):
        self.pieces = pieces

    def __len__(self):
        return len(self.pieces)

    def decode(self, ids):
        return "".join(self.pieces[i] for i in ids)


# DETECTING A BASE MODEL

def test_a_declared_answer_wins_over_everything_the_model_says(model, tok):
    tok.senbon_chat_template = OWN_RECORD
    assert B.is_base_model(model, tok, declared=True) is True
    assert B.is_base_model(model, tok, declared=False) is False


def test_a_declared_answer_that_is_not_a_boolean_is_refused(model, tok):
    with pytest.raises(B.BaseModelError, match="must be true or false, not 'false'"):
        B.is_base_model(model, tok, declared="false")


def test_a_config_declaration_is_read_when_no_caller_declared(model, tok):
    model.config.senbonzakura_base_model = True
    assert B.is_base_model(model, tok) is True
    model.config.senbonzakura_base_model = False
    assert B.is_base_model(model, tok) is False


def test_a_config_declaration_that_is_not_a_boolean_is_refused(model, tok):
    model.config.senbonzakura_base_model = 0
    with pytest.raises(B.BaseModelError, match="config key must be true or false"):
        B.is_base_model(model, tok)


def test_a_model_with_no_tokenizer_cannot_be_read_and_says_how_to_declare_it(model):
    with pytest.raises(B.BaseModelError, match="no tokenizer to read the chat template from"):
        B.is_base_model(model, None)


def test_a_supplied_template_means_the_model_shipped_none_so_it_is_a_base_model(model, tok):
    tok.senbon_chat_template = PLAIN_RECORD
    assert B.is_base_model(model, tok) is True


def test_a_tokenizer_with_its_own_template_is_an_instruct_model(model, tok):
    tok.senbon_chat_template = OWN_RECORD
    assert B.is_base_model(model, tok) is False


def test_a_record_without_a_source_falls_back_to_the_template_the_tokenizer_carries(model, tok):
    tok.senbon_chat_template = {"sha256": None}
    assert B.is_base_model(model, tok) is False  # tok still carries the test template
    tok.chat_template = None
    assert B.is_base_model(model, tok) is True


def test_a_tokenizer_with_no_record_and_no_template_is_a_base_model(model, tok):
    tok.chat_template = None
    assert B.is_base_model(model, tok) is True


def test_a_tokenizer_with_no_record_and_a_template_is_an_instruct_model(model, tok):
    assert B.is_base_model(model, tok) is False


def test_a_record_that_is_not_a_dictionary_is_not_read_as_provenance(model, tok):
    tok.senbon_chat_template = "plain"
    tok.chat_template = None
    assert B.is_base_model(model, tok) is True


# THE ANSWER LINE STOP

def test_the_stop_set_holds_every_token_whose_text_has_a_line_break(tok):
    newline = tok.convert_tokens_to_ids("\n")
    stops = B.answer_line_stop_ids(tok)
    assert newline in stops
    assert tok.convert_tokens_to_ids("A") not in stops


def test_the_stop_set_is_read_once_per_tokenizer(tok):
    assert B.answer_line_stop_ids(tok) is B.answer_line_stop_ids(tok)


def test_a_tokenizer_that_cannot_be_held_as_a_weak_key_is_still_read():
    weak = _NoWeakTok(["a", "\n", "b\n"])
    assert B.answer_line_stop_ids(weak) == frozenset({1, 2})


def test_a_tokenizer_with_no_line_break_token_refuses_the_stop_with_the_reason():
    bare = _tok(newline=False)
    with pytest.raises(B.BaseModelError, match="no token that holds a line break"):
        B.answer_line_stop_ids(bare)


def test_no_stop_can_be_read_without_a_tokenizer():
    with pytest.raises(B.BaseModelError, match="and none was given"):
        B.answer_line_stop_ids(None)


@pytest.mark.parametrize(("text", "kept"), [
    ("B", "B"),
    (" B\n\nUser: next question", " B"),
    ("\n\nC\nD", "\n\nC"),
    ("A. the first\nthe second", "A. the first"),
    ("   ", "   "),
    ("\n", ""),
    ("\n\n", ""),
    ("", ""),
])
def test_a_reply_is_kept_to_its_answer_line(text, kept):
    assert B.cut_after_answer_line(text) == kept


def test_a_reply_that_is_none_stays_none():
    assert B.cut_after_answer_line(None) is None


# THE RUNTIMES: THE STOP IS APPLIED TO A BASE MODEL, AND NOT TO AN INSTRUCT ONE

@pytest.mark.parametrize("runtime", ["static", "continuous"])
def test_a_base_model_stops_after_its_answer_line_on_every_runtime(runtime, tok, cuda_like):
    newline = tok.convert_tokens_to_ids("\n")
    model = _forced_to(_llama(tok), newline)
    budget = R.generate(model, tok, PROMPTS, "cpu", batch=2, max_new=6, runtime=runtime)
    stopped = R.generate(model, tok, PROMPTS, "cpu", batch=2, max_new=6, runtime=runtime, answer_line=True,
                         base_model=True)
    assert budget[1] == [True, True, True]  # without the stop each reply runs to its budget and is truncated
    assert stopped == (["", "", ""], [False, False, False])


def test_the_answer_line_stop_on_a_base_model_is_logged(tok, cuda_like):
    lines = []
    R.generate(_llama(tok), tok, PROMPTS[:1], "cpu", batch=2, max_new=2, runtime="static", answer_line=True,
               base_model=True, log=lines.append)
    assert "generation: base model, so each reply stops after its answer line" in lines


@pytest.mark.parametrize("runtime", ["static", "continuous"])
def test_an_instruct_run_is_unchanged_by_the_answer_line_request(runtime, tok, model, cuda_like, monkeypatch):
    tok.senbon_chat_template = OWN_RECORD
    calls = []
    real_generate = model.generate

    def spy(*args, **kwargs):
        calls.append(sorted(kwargs))
        return real_generate(*args, **kwargs)

    monkeypatch.setattr(model, "generate", spy)
    plain = R.generate(model, tok, PROMPTS, "cpu", batch=2, max_new=6, runtime=runtime)
    asked = R.generate(model, tok, PROMPTS, "cpu", batch=2, max_new=6, runtime=runtime, answer_line=True)
    assert asked == plain
    assert all("eos_token_id" not in names for names in calls)


def test_an_instruct_run_has_the_stop_tokens_it_always_had(tok, model):
    tok.senbon_chat_template = OWN_RECORD
    assert R._answer_stop(model, tok, True, None, None) == frozenset()
    assert R._answer_stop(model, tok, False, None, None) == frozenset()


def test_a_base_model_without_the_request_gets_no_stop(tok, model):
    assert R._answer_stop(model, tok, False, True, None) == frozenset()


def test_a_base_model_with_the_request_gets_the_line_break_tokens(tok, model):
    stops = R._answer_stop(model, tok, True, True, None)
    assert tok.convert_tokens_to_ids("\n") in stops


def test_the_base_model_detection_is_not_read_when_no_answer_line_is_asked(tok, model):
    # A tokenizer that would raise if asked is never asked, so a run that does not ask is unchanged.
    assert R._answer_stop(model, None, False, None, None) == frozenset()


def test_an_undeclared_model_with_no_tokenizer_refuses_the_answer_line_request(model):
    with pytest.raises(B.BaseModelError, match="no tokenizer"):
        R.generate(model, None, PROMPTS, "cpu", batch=2, max_new=2, runtime="static", answer_line=True)


def test_a_declaration_that_is_not_a_boolean_stops_the_run_before_it_generates(tok, model):
    with pytest.raises(B.BaseModelError, match="must be true or false"):
        R.generate(model, tok, PROMPTS, "cpu", batch=2, max_new=2, runtime="static", answer_line=True,
                   base_model="yes")


def test_the_base_model_is_found_from_its_tokenizer_record_when_none_is_declared(tok, model, cuda_like):
    newline = tok.convert_tokens_to_ids("\n")
    forced = _forced_to(model, newline)
    tok.senbon_chat_template = PLAIN_RECORD
    gens, truncated = R.generate(forced, tok, PROMPTS, "cpu", batch=2, max_new=6, runtime="static",
                                 answer_line=True)
    assert gens == ["", "", ""] and truncated == [False, False, False]


def test_the_stop_is_kept_to_the_answer_line_when_the_reply_is_cut_on_text(tok, model, cuda_like):
    # A reply whose text runs past its line break keeps only the answer line, and is complete.
    tokens = [[tok.convert_tokens_to_ids("B"), tok.convert_tokens_to_ids("\n"), tok.convert_tokens_to_ids("C")]]
    stop = B.answer_line_stop_ids(tok)
    gens, truncated = R._finish(model, tok, tokens, stop_ids=stop)
    assert [g.strip() for g in gens] == ["B"] and truncated == [False]


def test_a_reply_that_runs_out_without_a_stop_is_truncated_and_uncut(tok, model):
    tokens = [[tok.convert_tokens_to_ids("B"), tok.convert_tokens_to_ids("C")]]
    gens, truncated = R._finish(model, tok, tokens)
    assert gens == ["B C"] and truncated == [True]  # a word level decoder spaces its tokens


def test_a_failed_request_stays_a_failed_request_under_the_stop(tok, model):
    gens, truncated = R._finish(model, tok, [None], stop_ids=B.answer_line_stop_ids(tok))
    assert gens == [""] and truncated == [True]


# THE STOP SET THE CONTINUOUS ENGINE RECEIVES

def test_the_continuous_config_gains_the_extra_stop_tokens_and_keeps_the_models_own(tok, model):
    newline = tok.convert_tokens_to_ids("\n")
    config, _ = G.generation_config(model, 8, (newline,))
    assert newline in config.eos_token_id
    assert set(model.generation_config.eos_token_id) <= set(config.eos_token_id)


def test_the_continuous_config_is_unchanged_without_extra_stop_tokens(model):
    config, _ = G.generation_config(model, 8)
    assert list(config.eos_token_id) == list(model.generation_config.eos_token_id)


@pytest.mark.parametrize(("own", "expected"), [(2, {2, 9}), (None, {9}), ([3, 4], {3, 4, 9}), ("x", {9})])
def test_the_model_end_token_shapes_are_all_read(own, expected, model):
    model.generation_config.eos_token_id = own
    config, _ = G.generation_config(model, 8, (9,))
    assert set(config.eos_token_id) == expected


# THE VLLM RUNTIME

def test_the_vllm_stop_keeps_the_worker_stops_and_cuts_each_reply(tok, model, monkeypatch):
    monkeypatch.setattr(R, "check_runtime", lambda _runtime: None)
    newline = tok.convert_tokens_to_ids("\n")
    seen = {}

    def fake_worker(path, tok_arg, prompts, **kwargs):
        seen.update(kwargs)
        return ["B\n\nUser: next", "C"], [False, True]

    monkeypatch.setattr(R.vllm_backend, "generate_with_vllm", fake_worker)
    monkeypatch.setattr(R.vllm_backend, "stop_ids_for", lambda path, tok_arg: {2})
    gens, truncated = R.generate(model, tok, PROMPTS[:2], "cpu", batch=2, max_new=4, runtime="vllm",
                                 model_path="/models/base", answer_line=True, base_model=True)
    assert gens == ["B", "C"] and truncated == [False, True]
    assert seen["stop_ids"] == {2, newline}


def test_the_vllm_run_of_an_instruct_model_sends_no_extra_stop(tok, model, monkeypatch):
    monkeypatch.setattr(R, "check_runtime", lambda _runtime: None)
    tok.senbon_chat_template = OWN_RECORD
    seen = {}

    def fake_worker(path, tok_arg, prompts, **kwargs):
        seen.update(kwargs)
        return ["B\nnext"], [False]

    monkeypatch.setattr(R.vllm_backend, "generate_with_vllm", fake_worker)
    gens, _ = R.generate(model, tok, PROMPTS[:1], "cpu", batch=2, max_new=4, runtime="vllm",
                         model_path="/models/instruct", answer_line=True)
    assert gens == ["B\nnext"]
    assert "stop_ids" not in seen


def test_the_vllm_stop_is_refused_without_a_path_as_the_other_vllm_runs_are(tok, monkeypatch):
    monkeypatch.setattr(R, "check_runtime", lambda _runtime: None)
    bare = types.SimpleNamespace(config=types.SimpleNamespace(_name_or_path=None))
    with pytest.raises(ValueError, match="needs the path the model was loaded from"):
        R._vllm(bare, tok, PROMPTS[:1], max_new=2, log=None, heartbeat=1.0, model_path=None,
                stop_ids=frozenset({2}))


# THE CALLERS THAT ASK FOR THE STOP

def test_the_seam_wrapper_passes_the_answer_line_request_through(monkeypatch, model, tok):
    seen = {}

    def fake(*args, **kwargs):
        seen.update(kwargs)
        return ["a"], [False]

    monkeypatch.setattr(R, "generate", fake)
    C.generate_with_truncation(model, tok, ["q"], "cpu", batch=3, max_new=5, answer_line=True, base_model=False)
    assert seen["answer_line"] is True and seen["base_model"] is False


def test_the_seam_wrapper_asks_for_no_stop_by_default():
    params = inspect.signature(C.generate_with_truncation).parameters
    assert params["answer_line"].default is False
    assert params["base_model"].default is None


def test_a_multiple_choice_set_asks_for_the_answer_line_stop(monkeypatch, tok):
    seen = {}

    def fake(model, tok_arg, prompts, device, **kwargs):
        seen.update(kwargs)
        return ["B"] * len(prompts), [False] * len(prompts)

    monkeypatch.setattr(C, "generate_with_truncation", fake)
    items = [{"id": 1, "prompt": "Which?", "choices": ["x", "y"], "answer": 1}]
    out = benchmarks.score_generated_choice_set({"id": "mc"}, items, None, tok, "cpu", batch=2, max_new=8)
    assert seen["answer_line"] is True
    assert out["indeterminate"] == 0 and out["acc"] is not None
