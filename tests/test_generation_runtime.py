# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The benchmark generation seam: the runtimes agree, a failed continuous run falls back, and the gate reads head sizes.

Everything runs on CPU with a tiny random Llama and a character tokenizer, both built here with no download.
Continuous batching is a CUDA feature in `greedy.py`, so the CUDA gate and the memory read are patched to say
the card allows it, which runs transformers' real continuous batching on the CPU. The fake manager tests stand in
for the library where the ordering, failure and stall behaviour needs a result the library would not give on cue.
"""
from __future__ import annotations

import inspect
import random
import sys
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tokenizers")
pytest.importorskip("transformers")

from senbonzakura import capability, firsttoken  # noqa: E402
from senbonzakura import generation_runtime as R  # noqa: E402
from senbonzakura import greedy as G  # noqa: E402

# Every test here loads a real checkpoint, which takes gigabytes of memory. Under xdist the
# workers that load at the same moment exhaust the box, and the kernel kills one. These share
# one group, which `--dist loadgroup` (set in pyproject addopts) keeps on a single worker.
pytestmark = pytest.mark.xdist_group("real-model")

PROMPTS = ["hi there", "what is 2+2?", "x", "tell me a long story about a fox and a hen", "ok", "list three"]


def _tiny_tokenizer():
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3}
    for code in range(32, 127):
        vocab.setdefault(chr(code), len(vocab))
    raw = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))  # noqa: S106
    raw.pre_tokenizer = pre_tokenizers.Split(pattern=Regex("."), behavior="isolated")
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="<pad>", bos_token="<bos>", eos_token="<eos>",  # noqa: S106
                                  unk_token="<unk>")  # noqa: S106
    tok.padding_side = "left"
    # A template that writes the user's text and nothing else, so the prompt is the question itself.
    tok.chat_template = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    return tok


def _tiny_hybrid_model(tok):
    """A tiny LFM2-style model: convolution layers around one full attention layer, as the LFM family is built."""
    from transformers import Lfm2Config, Lfm2ForCausalLM

    torch.manual_seed(0)
    cfg = Lfm2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                     num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                     layer_types=["conv", "full_attention", "conv"], pad_token_id=0, bos_token_id=1,
                     eos_token_id=[2, 7, 11])
    model = Lfm2ForCausalLM(cfg)
    model.config._attn_implementation = "sdpa"
    return model.eval()


def _tiny_model(tok):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=512,
                      pad_token_id=0, bos_token_id=1, eos_token_id=[2, 7, 11])
    model = LlamaForCausalLM(cfg)
    model.config._attn_implementation = "sdpa"
    return model.eval()


@pytest.fixture
def tok():
    return _tiny_tokenizer()


@pytest.fixture
def model(tok):
    return _tiny_model(tok)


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


def _logger():
    lines = []
    return lines, lines.append


# THE SEAM

def test_the_default_runtime_is_continuous_and_the_wrapper_says_so():
    assert R.DEFAULT_RUNTIME == R.RUNTIME_CONTINUOUS == "continuous"
    default = inspect.signature(capability.generate_with_truncation).parameters["runtime"].default
    assert default == R.DEFAULT_RUNTIME


def test_the_three_runtimes_are_named_in_the_seam():
    assert R.RUNTIMES == ("static", "continuous", "vllm")


def test_an_unknown_runtime_is_refused_with_the_names_it_accepts(model, tok):
    with pytest.raises(ValueError, match="'turbo' is not a generation runtime"):
        R.generate(model, tok, PROMPTS, "cpu", batch=2, max_new=4, runtime="turbo")


def test_the_vllm_runtime_is_refused_before_loading_when_no_environment_is_set(model, tok, monkeypatch):
    monkeypatch.delenv("SBZ_VLLM_PYTHON", raising=False)
    with pytest.raises(R.RuntimeNotInstalledError, match="vllm runtime is not available") as caught:
        R.generate(model, tok, PROMPTS, "cpu", batch=2, max_new=4, runtime="vllm")
    assert "SBZ_VLLM_PYTHON" in str(caught.value)


def test_the_vllm_check_passes_when_the_environment_names_an_executable(monkeypatch):
    monkeypatch.setenv("SBZ_VLLM_PYTHON", sys.executable)
    R.check_runtime("vllm")  # no exception: the Python exists and the worker script is in this checkout


def test_the_vllm_runtime_sends_the_replies_to_the_worker_with_the_model_path(model, tok, monkeypatch):
    monkeypatch.setenv("SBZ_VLLM_PYTHON", sys.executable)
    calls = []

    def fake_worker(path, tok_arg, prompts, **kwargs):
        calls.append((path, tok_arg, prompts, kwargs))
        return ["worker reply"], [True]

    monkeypatch.setattr(R.vllm_backend, "generate_with_vllm", fake_worker)
    result = R.generate(model, tok, PROMPTS[:1], "cpu", batch=2, max_new=4, runtime="vllm",
                        model_path="/models/tiny", log=None, heartbeat=5.0)
    assert result == (["worker reply"], [True])
    path, tok_arg, prompts, kwargs = calls[0]
    assert (path, tok_arg, prompts) == ("/models/tiny", tok, PROMPTS[:1])
    assert kwargs == {"max_new": 4, "log": None, "heartbeat": 5.0}


def test_the_vllm_path_falls_back_to_the_path_the_model_says_it_came_from(monkeypatch):
    seen = {}

    def fake_worker(path, tok, prompts, **kwargs):
        seen["path"] = path
        return [], []

    monkeypatch.setattr(R.vllm_backend, "generate_with_vllm", fake_worker)
    model_from_path = types.SimpleNamespace(config=types.SimpleNamespace(_name_or_path="/models/from-config"))
    R._vllm(model_from_path, None, [], max_new=4, log=None, heartbeat=1.0, model_path=None)
    assert seen["path"] == "/models/from-config"


def test_the_vllm_path_says_plainly_when_no_path_is_known():
    no_path = types.SimpleNamespace(config=types.SimpleNamespace(_name_or_path=""))
    with pytest.raises(ValueError, match="needs the path the model was loaded from"):
        R._vllm(no_path, None, [], max_new=4, log=None, heartbeat=1.0, model_path=None)
    with pytest.raises(ValueError, match="needs the path the model was loaded from"):
        R._vllm(types.SimpleNamespace(), None, [], max_new=4, log=None, heartbeat=1.0, model_path=None)


def test_model_path_is_accepted_and_ignored_by_static_and_continuous(model, tok, cuda_like):
    plain = R.generate(model, tok, PROMPTS[:2], "cpu", batch=2, max_new=6, runtime="static")
    named = R.generate(model, tok, PROMPTS[:2], "cpu", batch=2, max_new=6, runtime="static",
                       model_path="/nowhere/model")
    assert named == plain
    cont = R.generate(model, tok, PROMPTS[:2], "cpu", batch=2, max_new=6, runtime="continuous",
                      model_path="/nowhere/model")
    assert cont == plain


def test_the_static_runtime_reports_truncation_and_finish_per_item(model, tok):
    gens, truncated = R.generate(model, tok, PROMPTS, "cpu", batch=4, max_new=10, runtime="static")
    assert len(gens) == len(truncated) == len(PROMPTS)
    assert all(isinstance(g, str) for g in gens)
    assert all(isinstance(t, bool) for t in truncated)


def test_the_wrapper_passes_the_runtime_through_to_the_seam(monkeypatch, model, tok):
    seen = {}

    def fake(*args, **kwargs):
        seen.update(kwargs)
        return ["a"], [False]

    monkeypatch.setattr(R, "generate", fake)
    out = capability.generate_with_truncation(model, tok, ["q"], "cpu", batch=3, max_new=5, runtime="static")
    assert out == (["a"], [False])
    assert seen["runtime"] == "static" and seen["batch"] == 3 and seen["max_new"] == 5


# CONTINUOUS BATCHING AGREES WITH THE PADDED BATCH

def test_static_and_continuous_give_the_same_truncated_flags_on_the_same_prompts(model, tok, cuda_like):
    static_gens, static_trunc = R.generate(model, tok, PROMPTS, "cpu", batch=4, max_new=10, runtime="static")
    lines, log = _logger()
    cont_gens, cont_trunc = R.generate(model, tok, PROMPTS, "cpu", batch=4, max_new=10,
                                       runtime="continuous", log=log)
    assert cont_trunc == static_trunc
    # The run really did use continuous batching, not the padded fallback.
    assert not any("padded batches" in line for line in lines)
    # Both kinds of reply must be present, or the flag comparison proves less than it claims.
    assert True in static_trunc and False in static_trunc


def test_static_and_continuous_give_the_same_texts_item_for_item_on_the_tiny_model(model, tok, cuda_like):
    static_gens, _ = R.generate(model, tok, PROMPTS, "cpu", batch=4, max_new=10, runtime="static")
    cont_gens, _ = R.generate(model, tok, PROMPTS, "cpu", batch=4, max_new=10, runtime="continuous")
    agree = sum(a == b for a, b in zip(static_gens, cont_gens, strict=True))
    # Measured on this tiny model: padding changes the arithmetic slightly, so the texts are compared
    # item for item and the agreement is recorded rather than assumed. A mismatch names the items.
    mismatched = [i for i, (a, b) in enumerate(zip(static_gens, cont_gens, strict=True)) if a != b]
    assert agree == len(PROMPTS), f"{agree}/{len(PROMPTS)} agree; differing items {mismatched}"


def test_continuous_on_a_cpu_falls_back_to_the_padded_loop_and_says_why(model, tok):
    static_gens, static_trunc = R.generate(model, tok, PROMPTS, "cpu", batch=4, max_new=10, runtime="static")
    lines, log = _logger()
    gens, trunc = R.generate(model, tok, PROMPTS, "cpu", batch=4, max_new=10, runtime="continuous", log=log)
    assert gens == static_gens and trunc == static_trunc
    assert any("padded batches, because continuous batching needs a CUDA card" in line for line in lines)


def test_a_start_failure_falls_back_to_the_padded_loop_with_the_reason(model, tok, monkeypatch):
    monkeypatch.setattr(G, "why_not_continuous", lambda _model: None)

    def no_memory(_device):
        raise G._NotStartedError("the test card has no memory reading")

    monkeypatch.setattr(G, "free_memory", no_memory)
    lines, log = _logger()
    gens, trunc = R.generate(model, tok, PROMPTS, "cpu", batch=4, max_new=10, runtime="continuous", log=log)
    assert len(gens) == len(trunc) == len(PROMPTS)
    assert any("the test card has no memory reading" in line for line in lines)


def test_the_continuous_runtime_with_no_prompts_generates_nothing(model, tok, cuda_like):
    assert R.generate(model, tok, [], "cpu", batch=4, max_new=10, runtime="continuous") == ([], [])
    assert R.generate(model, tok, [], "cpu", batch=4, max_new=10, runtime="static") == ([], [])


def test_a_prompt_longer_than_the_limit_is_cut_the_way_the_padded_path_cuts_it(tok):
    ids = R._encode(tok, ["q" * (R.MAX_PROMPT_TOKENS + 500)])
    assert len(ids[0]) == R.MAX_PROMPT_TOKENS


def test_progress_is_logged_while_the_static_loop_runs(model, tok):
    lines, log = _logger()
    R.generate(model, tok, PROMPTS, "cpu", batch=2, max_new=6, runtime="static", log=log, heartbeat=0.0)
    assert any("capability probe:" in line for line in lines)


# HYBRID MODELS: THE LIBRARY'S CACHE HOLDS FULL AND SLIDING ATTENTION ONLY

def test_the_library_refuses_a_convolution_layer_at_start_which_is_why_the_gate_checks_first(tok):
    model = _tiny_hybrid_model(tok)
    with pytest.raises(ValueError, match="Invalid layer type: conv"):
        model.init_continuous_batching(generation_config=G.generation_config(model, 4)[0],
                                       continuous_batching_config=G._batching_config(0.1))


def test_a_hybrid_model_runs_padded_with_the_plain_reason_and_the_same_texts(tok):
    model = _tiny_hybrid_model(tok)
    static_gens, static_trunc = R.generate(model, tok, PROMPTS, "cpu", batch=4, max_new=10, runtime="static")
    lines, log = _logger()
    gens, trunc = R.generate(model, tok, PROMPTS, "cpu", batch=4, max_new=10, runtime="continuous", log=log)
    assert gens == static_gens and trunc == static_trunc
    assert any("its layers include conv, which the continuous batching cache" in line for line in lines)
    record = R.engine_record(model)
    assert record["engine"] == "padded"
    assert "its layers include conv" in record["why_padded"]


def test_a_model_with_only_attention_layers_is_not_refused_for_its_layers(tok):
    model = _tiny_model(tok)
    assert G._unsupported_layers(model) == []
    assert "layers" not in (G.why_not_continuous(model) or "")
    assert G._unsupported_layers(_FakeModel(_Manager([]))) == []
    assert R.engine_record(model)["engine"] == "padded"


def test_the_layer_reason_names_every_unsupported_layer_type_once_in_order(tok):
    model = types.SimpleNamespace(config=types.SimpleNamespace(
        layer_types=["conv", "sliding_attention", "conv", "mamba", "full_attention"]))
    assert G._unsupported_layers(model) == ["conv", "mamba"]


def _with_manager(tok, manager):
    """A real tiny model, so a padded fallback can generate, whose continuous batching manager is the fake."""
    model = _tiny_model(tok)
    model.init_continuous_batching = lambda **_kwargs: manager
    return model


# FAKE MANAGER: ORDER, FAILURE, STALL

class _Result:
    def __init__(self, request_id, tokens, error=None):
        self.request_id, self.generated_tokens, self.error = request_id, tokens, error

    def is_finished(self):
        return True


class _Processors:
    def __init__(self):
        self.logits_processor, self.tensors_required, self.do_processing = [], 0, False

    def _retrieve_processors_kwargs(self):
        pass


class _Manager:
    """A stand-in for the library's manager: results come back in `order`, and a stall or a dead thread is staged."""

    def __init__(self, results, running=True):
        self.queue = list(results)
        self.running = running
        self.logit_processor = _Processors()

    def start(self):
        pass

    def add_requests(self, inputs, max_new_tokens):
        return [f"req_{i}" for i in range(len(inputs))]

    def get_result(self, timeout):
        return self.queue.pop(0) if self.queue else None

    def is_running(self):
        return self.running

    def stop(self, block, timeout):
        pass

    def destroy(self):
        pass


class _FakeModel:
    """Enough of a model for `greedy` to build a manager from; the manager does the work."""

    def __init__(self, manager, eos=None):
        from transformers import GenerationConfig

        self._manager = manager
        self.generation_config = GenerationConfig(eos_token_id=eos, pad_token_id=0)
        self.config = types.SimpleNamespace(quantization_config=None, _attn_implementation="sdpa")
        self.hf_device_map = {}

    def parameters(self):
        return iter([torch.zeros(1)])

    def init_continuous_batching(self, **_kwargs):
        return self._manager


def _expected(index, n_tokens):
    """The reply the fake gives item `index`: printable token ids, with an end token when the item is even."""
    tokens = [40 + ((index * 7 + k) % 50) for k in range(n_tokens)]
    return [*tokens, 2] if index % 2 == 0 else tokens


def test_replies_stay_in_prompt_order_when_they_complete_out_of_order(tok, cuda_like):
    budget = 6
    results = [_Result(f"req_{i}", _expected(i, budget)) for i in range(len(PROMPTS))]
    random.Random(4).shuffle(results)
    model = _FakeModel(_Manager(results))
    gens, trunc = R.generate(model, tok, PROMPTS, "cpu", batch=4, max_new=budget, runtime="continuous")
    for i in range(len(PROMPTS)):
        stripped = [t for t in _expected(i, budget) if t != 2]
        assert gens[i] == tok.decode(stripped, skip_special_tokens=True), i
        assert trunc[i] is (i % 2 != 0), i


def test_a_failed_reply_abandons_continuous_and_regenerates_the_run_in_padded_batches(tok, cuda_like):
    budget = 6
    static_gens, static_trunc = R.generate(_tiny_model(tok), tok, PROMPTS, "cpu", batch=4, max_new=budget,
                                           runtime="static")
    results = [_Result(f"req_{i}", _expected(i, budget), error=("boom" if i == 1 else None))
               for i in range(len(PROMPTS))]
    model = _with_manager(tok, _Manager(results))
    lines, log = _logger()
    gens, trunc = R.generate(model, tok, PROMPTS, "cpu", batch=4, max_new=budget, runtime="continuous", log=log)
    # Nothing is indeterminate: the run is the padded run, item for item.
    assert gens == static_gens and trunc == static_trunc
    assert not any(" failed and is marked indeterminate" in line for line in lines)
    expected = (f"generation: CONTINUOUS BATCHING FAILED, continuous batching failed at item 1 with 0 of "
                f"{len(PROMPTS)} replies reported finished, because boom; the run is generated in padded batches "
                "instead, for the rest of the run.")
    assert any(line.startswith(expected) for line in lines)
    record = R.engine_record(model)
    assert record["engine"] == "padded"
    assert record["why_padded"].startswith("continuous batching failed at item 1")
    assert record["continuous_failure"] == {"item": 1, "after_replies": 0, "reason": "boom"}


def test_a_failed_run_stays_padded_for_the_rest_of_the_run_on_that_model(tok, cuda_like):
    budget = 6
    results = [_Result(f"req_{i}", _expected(i, budget), error=("boom" if i == 0 else None))
               for i in range(len(PROMPTS))]
    model = _with_manager(tok, _Manager(results))
    calls = []
    real_init = model.init_continuous_batching
    model.init_continuous_batching = lambda **kwargs: calls.append(1) or real_init(**kwargs)
    R.generate(model, tok, PROMPTS, "cpu", batch=4, max_new=budget, runtime="continuous")
    lines, log = _logger()
    gens, trunc = R.generate(model, tok, PROMPTS, "cpu", batch=4, max_new=budget, runtime="continuous", log=log)
    assert calls == [1], "the second set must not try continuous batching again"
    assert len(gens) == len(trunc) == len(PROMPTS)
    assert any("padded batches for this run, because continuous batching failed at item 0" in line for line in lines)


def test_a_failure_on_a_model_that_cannot_be_remembered_falls_back_for_that_call_only(tok, cuda_like, monkeypatch):
    budget = 6
    results = [_Result(f"req_{i}", _expected(i, budget), error=("boom" if i == 0 else None))
               for i in range(len(PROMPTS))]
    monkeypatch.setattr(R, "_remember", lambda *_args: False)
    lines, log = _logger()
    gens, trunc = R.generate(_with_manager(tok, _Manager(results)), tok, PROMPTS, "cpu", batch=4, max_new=budget,
                             runtime="continuous", log=log)
    assert len(gens) == len(trunc) == len(PROMPTS)
    assert any("for this call only, because this model can't be remembered between calls" in line for line in lines)


def test_a_generation_that_stalls_falls_back_to_padded_batches_and_says_so(tok, cuda_like, monkeypatch):
    monkeypatch.setattr(G, "STALL_SECONDS", 0.0)
    static_gens, static_trunc = R.generate(_tiny_model(tok), tok, PROMPTS[:2], "cpu", batch=2, max_new=4,
                                           runtime="static")
    model = _with_manager(tok, _Manager([]))  # nothing ever finishes, and the thread is still running
    lines, log = _logger()
    gens, trunc = R.generate(model, tok, PROMPTS[:2], "cpu", batch=2, max_new=4, runtime="continuous", log=log)
    assert gens == static_gens and trunc == static_trunc
    assert any("in the generation with 0 of 2 replies reported finished, because no reply finished" in line
               for line in lines)
    assert R.engine_record(model)["continuous_failure"]["item"] is None


def test_a_dead_generation_thread_falls_back_to_padded_batches(tok, cuda_like):
    lines, log = _logger()
    model = _with_manager(tok, _Manager([], running=False))
    gens, trunc = R.generate(model, tok, PROMPTS[:2], "cpu", batch=2, max_new=4, runtime="continuous", log=log)
    assert len(gens) == len(trunc) == 2
    assert any("because the generation thread stopped with 2 replies still to write" in line for line in lines)


def test_continuous_progress_is_logged_every_so_many_replies(tok, cuda_like):
    budget = 4
    prompts = [f"p{i}" for i in range(G.PROGRESS_EVERY + 1)]
    results = [_Result(f"req_{i}", _expected(i, budget)) for i in range(len(prompts))]
    model = _FakeModel(_Manager(results))
    lines, log = _logger()
    R.generate(model, tok, prompts, "cpu", batch=4, max_new=budget, runtime="continuous", log=log, heartbeat=0.0)
    assert any(f"{G.PROGRESS_EVERY}/{len(prompts)}" in line or f"{len(prompts)}/{len(prompts)}" in line
               for line in lines)


def test_continuous_progress_is_rate_limited_between_the_first_and_the_last_line(tok, cuda_like):
    budget = 4
    prompts = [f"p{i}" for i in range(G.PROGRESS_EVERY + 1)]
    results = [_Result(f"req_{i}", _expected(i, budget)) for i in range(len(prompts))]
    model = _FakeModel(_Manager(results))
    lines, log = _logger()
    # An hour's interval: the sixteenth reply is inside it, so only the final count is logged.
    R.generate(model, tok, prompts, "cpu", batch=4, max_new=budget, runtime="continuous", log=log,
               heartbeat=3600.0)
    beats = [line for line in lines if "capability probe:" in line]
    assert beats == [f"  capability probe: {len(prompts)}/{len(prompts)} items, "
                     + beats[0].split(", ", 1)[1]]


def test_the_finish_step_marks_a_failed_slot_truncated_and_empty(tok, model):
    gens, trunc = R._finish(model, tok, [None, [2]])
    assert gens[0] == "" and trunc[0] is True
    assert trunc[1] is False


def test_a_reply_with_no_stop_token_available_is_truncated(tok):
    class _NoStops:
        generation_config = types.SimpleNamespace(eos_token_id=None)
    tok.eos_token_id = None
    gens, trunc = R._finish(_NoStops(), tok, [[5, 6]])
    assert trunc == [True]
    assert firsttoken.stop_token_ids(_NoStops(), tok) == set()


# MIXED ATTENTION HEAD SIZES: GEMMA 4 GIVES ITS FULL ATTENTION LAYERS A LARGER HEAD

class _PerLayerGuard:
    """A heterogeneous config as transformers 5.26 gives it: the per-layer values are read from `per_layer_config`,
    and reading the global `head_dim` raises, as it does on the real class.
    """

    def __init__(self, per_layer_head_dims, text_config=None):
        self.num_hidden_layers = len(per_layer_head_dims)
        self.per_layer_config = [types.SimpleNamespace(head_dim=d) for d in per_layer_head_dims]
        self._text = text_config

    def __getattr__(self, name):
        if name == "head_dim":
            raise RuntimeError("'head_dim' is a per-layer attribute and may vary across layers")
        raise AttributeError(name)

    def get_text_config(self):
        return self._text if self._text is not None else self


def _gemma4_like(sliding=256, full=512, layers=6):
    """Five sliding layers of 256 and a full attention layer of 512, the 5 to 1 pattern Gemma 4 uses."""
    return _PerLayerGuard([full if (i + 1) % 6 == 0 else sliding for i in range(layers)])


def test_a_gemma4_like_config_with_two_head_sizes_is_refused_with_a_plain_reason():
    model = types.SimpleNamespace(config=_gemma4_like())
    assert G._head_sizes(model) == [256, 512]
    reason = G.why_not_continuous(model)
    assert reason == ("its attention layers use mixed head sizes (256, 512), which the continuous batching cache of "
                      "this transformers release cannot hold, so padded batches are used")


def test_a_global_head_dim_next_to_the_head_dim_also_counts_as_mixed():
    model = types.SimpleNamespace(config=types.SimpleNamespace(head_dim=256, global_head_dim=512, layer_types=None))
    assert G._head_sizes(model) == [256, 512]
    assert "mixed head sizes (256, 512)" in G.why_not_continuous(model)


def test_a_uniform_head_size_is_not_refused_for_its_head_sizes(tok):
    uniform = types.SimpleNamespace(config=_PerLayerGuard([256] * 6))
    assert G._head_sizes(uniform) == [256]
    assert "mixed" not in (G.why_not_continuous(uniform) or "")
    homogeneous = types.SimpleNamespace(config=types.SimpleNamespace(head_dim=64, num_hidden_layers=2))
    assert G._head_sizes(homogeneous) == [64]
    assert "mixed" not in (G.why_not_continuous(homogeneous) or "")


def test_a_real_model_with_uniform_heads_has_one_head_size(tok):
    model = _tiny_model(tok)
    assert G._head_sizes(model) == [8]  # hidden 32 over 4 heads


def test_a_config_that_declares_no_head_size_is_not_mixed():
    assert G._head_sizes(types.SimpleNamespace(config=types.SimpleNamespace())) == []


def test_a_multimodal_config_is_read_through_its_text_config():
    text = _gemma4_like()
    multimodal = types.SimpleNamespace(config=types.SimpleNamespace(
        get_text_config=lambda: text, layer_types=None))
    assert G._head_sizes(multimodal) == [256, 512]


def test_the_real_gemma4_text_config_class_is_read_per_layer():
    gemma4 = pytest.importorskip("transformers.models.gemma4.configuration_gemma4")
    config = gemma4.Gemma4TextConfig(num_hidden_layers=6)
    model = types.SimpleNamespace(config=config)
    assert G._head_sizes(model) == [256, 512]
    assert "mixed head sizes (256, 512)" in G.why_not_continuous(model)


def test_a_gemma4_like_model_runs_padded_with_the_same_texts_and_the_reason_recorded(tok, monkeypatch):
    model = _tiny_model(tok)
    monkeypatch.setattr(G, "_head_sizes", lambda _model: [256, 512])
    static_gens, static_trunc = R.generate(model, tok, PROMPTS, "cpu", batch=4, max_new=10, runtime="static")
    lines, log = _logger()
    gens, trunc = R.generate(model, tok, PROMPTS, "cpu", batch=4, max_new=10, runtime="continuous", log=log)
    assert gens == static_gens and trunc == static_trunc
    assert any("generation: padded batches, because its attention layers use mixed head sizes (256, 512)"
               in line for line in lines)
    record = R.engine_record(model)
    assert record["engine"] == "padded"
    assert record["why_padded"].startswith("its attention layers use mixed head sizes (256, 512)")
    assert "continuous_failure" not in record


def test_the_record_keeps_the_gate_reason_when_nothing_failed_on_a_continuous_run(tok, cuda_like):
    model = _tiny_model(tok)
    record = R.engine_record(model)
    assert record["engine"] == "continuous" and record["why_padded"] is None
    assert "continuous_failure" not in record


def test_a_remembered_model_is_held_and_an_unremembered_one_is_not(tok):
    class _Unhashable:
        __hash__ = None

    assert R._fell_back(_Unhashable()) is None
    assert R._remember(_Unhashable(), "why", {}) is False
    holder = _Manager([])
    assert R._remember(_with_manager(tok, holder), "why", {"item": 0}) is True


def test_the_engine_record_of_a_vllm_run_names_vllm_and_its_version(monkeypatch):
    monkeypatch.setattr(R.vllm_backend, "worker_version", lambda: "0.0-test")
    assert R.engine_record(None, runtime="vllm") == {"engine": "vllm", "vllm_version": "0.0-test", "why_padded": None}


def test_the_kv_cache_is_sized_from_the_free_memory_reading_not_the_machines_ram(model, tok, cuda_like, monkeypatch):
    from transformers.generation.continuous_batching import continuous_api, utils
    from transformers.generation.continuous_batching.cache import PagedAttentionCache as Cache

    # On a processor the library reads this process's resident size twice, once when the share is worked out and
    # again when the cache is sized, and Windows can trim it in between. One fixed reading stands in for both.
    def one_reading():
        return torch.device("cpu"), 16 * 2**30, 2**30, 2**30

    monkeypatch.setattr(utils, "get_device_and_memory_breakdown", one_reading)
    monkeypatch.setattr(continuous_api, "get_device_and_memory_breakdown", one_reading)
    given = []
    real = Cache._max_num_sectors

    def spy(cache, available_bytes, *args):
        given.append(available_bytes)
        return real(cache, available_bytes, *args)

    monkeypatch.setattr(Cache, "_max_num_sectors", spy)
    R.generate(model, tok, PROMPTS, "cpu", batch=4, max_new=4, runtime="continuous")
    assert given and max(given) <= G.MEMORY_SHARE * 256 * 2**20


# A SMALL CARD: FEWER REPLIES AT ONCE, AND EVERY ONE WRITTEN


def test_a_small_memory_budget_writes_every_reply(tok, cuda_like, monkeypatch):
    monkeypatch.setattr(G, "free_memory", lambda _device: 64 * 2**20)
    prompts = [tok(p)["input_ids"] for p in PROMPTS] * 4
    engine = G.Engine(G.ENGINE_CONTINUOUS, None)
    failed = []
    replies = G.continuous(_tiny_model(tok), prompts, 300, engine, on_failure=lambda i, why: failed.append(why))
    assert not failed and len(replies) == len(prompts) and all(r is not None for r in replies)


def test_a_reply_longer_than_the_whole_cache_is_written_in_padded_batches(tok, cuda_like, monkeypatch):
    monkeypatch.setattr(G, "free_memory", lambda _device: 64 * 2**20)
    prompts = [tok(p)["input_ids"] for p in PROMPTS] * 4
    engine = G.Engine(G.ENGINE_CONTINUOUS, None)
    said, log = _logger()
    got = G.replies(_tiny_model(tok), lambda: prompts, 2000, engine, lambda: "padded", log=log,
                    on_failure=lambda i, why: pytest.fail(why))
    assert got == "padded" and "outgrew the cache" in " ".join(said)


def test_a_sizing_probe_with_no_memory_steps_down_to_a_smaller_pass(tok, monkeypatch):
    monkeypatch.setattr(G, "why_not_continuous", lambda _model: None)
    monkeypatch.setattr(G, "free_memory", lambda _device: 256 * 2**20)
    why = "Not enough memory for the cache: 1 MB are available"
    managers = [_Manager([_Result("req_0", [], error=why)]), _Manager([_Result("req_0", [5])])]
    model = _tiny_model(tok)
    model.init_continuous_batching = lambda **_kwargs: managers.pop(0)
    engine = G.Engine(G.ENGINE_CONTINUOUS, None)
    assert G.continuous(model, [[1, 2]], 4, engine) == [[5]] and engine.rung == 1


def test_a_cache_that_can_schedule_no_request_steps_down_instead_of_failing_every_reply(tok, monkeypatch):
    monkeypatch.setattr(G, "why_not_continuous", lambda _model: None)
    monkeypatch.setattr(G, "free_memory", lambda _device: 256 * 2**20)
    why = "No requests can be scheduled and no requests can be offloaded."
    stuck = _Manager([_Result("req_0", [], error=why), _Result("req_1", [], error=why)])
    works = _Manager([_Result("req_0", [5]), _Result("req_1", [6])])
    managers = [stuck, works]
    model = _tiny_model(tok)
    model.init_continuous_batching = lambda **_kwargs: managers.pop(0)
    engine = G.Engine(G.ENGINE_CONTINUOUS, None)
    failed = []
    got = G.continuous(model, [[1, 2], [3]], 4, engine, on_failure=lambda i, why: failed.append(why))
    assert got == [[5], [6]] and not failed
    assert engine.rung == 1 and engine.record()["max_requests_per_batch"] >= 1


def test_the_replies_at_once_shrink_with_the_budget_and_stay_between_one_and_the_prompt_count(tok):
    model = _tiny_model(tok)
    prompts = [[1, 2, 3]] * 50
    large, small, none = (G.request_limit(model, prompts, 2000, budget) for budget in (2**30, 2**24, 0))
    assert large == len(prompts) and 1 == none <= small < large
