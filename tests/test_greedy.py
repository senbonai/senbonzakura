# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Greedy replies by continuous batching: when it runs, what it is capped at, how it falls back, how it fails.

The fakes stand in for transformers' continuous batching manager, so every branch runs on a processor. The last
test needs a CUDA card and a small cached model: it proves continuous batching gives the same verdicts as the
padded batch, which is the claim the switch rests on.
"""
from __future__ import annotations

import os
import sys
import types

import pytest
import torch
from tomlread import tomllib

from senbonzakura import attribution_run as R
from senbonzakura import greedy as G
from senbonzakura import score as S

APPROVAL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "transformers-approval.toml")


class Result:
    def __init__(self, request_id, tokens, error=None, finished=True):
        self.request_id, self.generated_tokens, self.error, self._finished = request_id, tokens, error, finished

    def is_finished(self):
        return self._finished


class Processors:
    def __init__(self, processors=()):
        self.logits_processor, self.tensors_required, self.do_processing = list(processors), 0, False
        self.retrieved = 0

    def _retrieve_processors_kwargs(self):
        self.retrieved += 1


class Manager:
    """Answers with the queued results, then None; `running` says whether its thread is alive."""

    def __init__(self, results, running=True, processors=()):
        self.results, self.running, self.added = list(results), running, None
        self.logit_processor = Processors(processors)
        self.calls = []

    def start(self):
        self.calls.append("start")

    def stop(self, block, timeout):
        self.calls.append("stop")

    def destroy(self):
        self.calls.append("destroy")

    def add_requests(self, inputs, max_new_tokens):
        self.added = (inputs, max_new_tokens)
        return [f"r{i}" for i in range(len(inputs))]

    def get_result(self, timeout=None):
        return self.results.pop(0) if self.results else None

    def is_running(self):
        return self.running


class CudaModel(torch.nn.Module):
    """A model that says it is on a CUDA card and has continuous batching, with `manager` behind it."""

    def __init__(self, manager=None, *, fail_start=None, attention="sdpa"):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.manager, self.fail_start = manager, fail_start
        self.config = types.SimpleNamespace(_attn_implementation=attention, quantization_config=None)
        self.generation_config = None
        self.kwargs = None

    @property
    def device(self):
        return torch.device("cuda")

    @property
    def exits(self):
        return [True] if self.manager is not None and "destroy" in self.manager.calls else []

    def init_continuous_batching(self, **kwargs):
        if self.fail_start:
            raise self.fail_start
        self.kwargs = kwargs
        return self.manager


@pytest.fixture(autouse=True)
def fake_card(monkeypatch):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_: (4 * 2**30, 6 * 2**30))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)


def _quiet(*_):
    return None


# ------------------------------------------------------------------------------------------ choosing


def test_an_unknown_engine_is_refused():
    with pytest.raises(ValueError, match="not a generation engine"):
        G.engine_for(CudaModel(), "fast")


def test_padded_is_used_when_asked_for_and_says_so():
    lines = []
    engine = G.engine_for(CudaModel(), G.ENGINE_PADDED, lines.append)
    assert not engine.continuous and "asked for" in engine.why and "padded" in lines[0]


def test_a_processor_model_falls_back_with_its_reason():
    model = torch.nn.Linear(1, 1)
    engine = G.engine_for(model, G.ENGINE_CONTINUOUS, _quiet)
    assert engine.engine == G.ENGINE_PADDED and "CUDA card" in engine.why and "cpu" in engine.why
    assert engine.record()["why_padded"] == engine.why


def test_the_choice_is_kept_for_the_model_and_a_fall_back_sticks():
    model = CudaModel()
    first = G.engine_for(model, G.ENGINE_CONTINUOUS, _quiet)
    assert first.continuous and G.engine_for(model, G.ENGINE_CONTINUOUS, _quiet) is first
    first.fall_back("it broke", _quiet)
    assert G.engine_for(model, G.ENGINE_CONTINUOUS, _quiet) is first
    assert not G.engine_for(model, G.ENGINE_CONTINUOUS, _quiet).continuous


def test_asking_for_padded_after_continuous_switches_it():
    model = CudaModel()
    assert G.engine_for(model, G.ENGINE_CONTINUOUS, _quiet).continuous
    assert not G.engine_for(model, G.ENGINE_PADDED, _quiet).continuous


def test_a_model_that_cannot_be_remembered_is_decided_each_time():
    class Plain:
        __slots__ = ()
    lines = []
    engine = G.engine_for(Plain(), G.ENGINE_CONTINUOUS, lines.append)
    assert not engine.continuous and "could not be read" in engine.why
    assert any("can't be remembered" in line for line in lines)


@pytest.mark.parametrize(("change", "words"), [
    (lambda m: setattr(m, "init_continuous_batching", None), "no continuous batching"),
    (lambda m: setattr(m, "hf_device_map", {"a": 0, "b": 1}), "several devices"),
    (lambda m: setattr(m.config, "quantization_config", {"bits": 4}), "quantised"),
    (lambda m: setattr(m.config, "_attn_implementation", "flash_attention_3"), "downloaded kernel"),
])
def test_each_reason_continuous_batching_cannot_run(change, words):
    model = CudaModel()
    change(model)
    assert words in G.why_not_continuous(model)


def test_a_cuda_model_with_its_own_attention_can_run():
    assert G.why_not_continuous(CudaModel()) is None


# -------------------------------------------------------------------------------------- the settings


def test_the_kv_cache_takes_a_share_of_free_memory_and_never_past_the_cap():
    share, budget = G.memory_percent(2 * 2**30)
    assert share == pytest.approx(G.MEMORY_SHARE) and budget == int(G.MEMORY_SHARE * 2 * 2**30)
    share, budget = G.memory_percent(100 * 2**30)
    assert budget == G.MEMORY_CAP_BYTES and share == pytest.approx(G.MEMORY_CAP_BYTES / (100 * 2**30))
    with pytest.raises(G._NotStartedError, match="0 MiB free"):
        G.memory_percent(0)


def test_the_generation_settings_are_greedy_and_keep_the_models_own():
    from transformers import GenerationConfig
    model = CudaModel()
    model.generation_config = GenerationConfig(do_sample=True, temperature=0.7, top_p=0.8, top_k=20,
                                               repetition_penalty=1.1)
    config, penalty = G.generation_config(model, 12)
    assert (config.do_sample, config.max_new_tokens, config.temperature, config.top_p, config.top_k) == (
        False, 12, None, None, None)
    assert penalty == 1.1 and config.repetition_penalty is None
    assert model.generation_config.do_sample is True and model.generation_config.repetition_penalty == 1.1
    plain, none = G.generation_config(CudaModel(), 3)
    assert plain.max_new_tokens == 3 and none is None


def test_the_batching_settings_keep_the_attention_and_turn_off_graphs():
    config = G._batching_config(0.25)
    assert config.max_memory_percent == 0.25 and config.auto_switch_to_flash is False
    assert config.use_cuda_graph is False and config.use_async_batching is False


def test_no_workload_hints_when_this_transformers_has_none(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers.generation.continuous_batching.utils", None)
    assert G._hints([[1, 2]], 4) is None


def test_workload_hints_describe_the_requests():
    hints = G._hints([[1, 2, 3], [1]], 7)
    assert (hints.max_prompt_length, hints.max_generated_length, hints.num_requests) == (3, 7, 2)


# ------------------------------------------------------------------------------------- the generation


def test_replies_come_back_in_the_order_asked_with_progress():
    manager = Manager([Result("r1", [5, 6]), Result("r0", [7]), Result("r2", [8, 9, 10])])
    model = CudaModel(manager)
    engine = G.engine_for(model, G.ENGINE_CONTINUOUS, _quiet)
    progress = []
    rows = G.continuous(model, [[1], [2, 3], [4]], 3, engine, on_progress=lambda n, s: progress.append(n))
    assert rows == [[7], [5, 6], [8, 9, 10]]
    assert manager.added == ([[1], [2, 3], [4]], 3) and sum(progress) == 3 and model.exits == [True]
    assert engine.succeeded and engine.kv_cache_bytes == int(G.MEMORY_SHARE * 4 * 2**30)
    settings = model.kwargs["continuous_batching_config"]
    assert settings.auto_switch_to_flash is False and manager.calls == ["start", "stop", "destroy"]


def test_progress_is_sent_every_so_many_replies(monkeypatch):
    monkeypatch.setattr(G, "PROGRESS_EVERY", 2)
    manager = Manager([Result(f"r{i}", [i]) for i in range(5)])
    model = CudaModel(manager)
    progress = []
    G.continuous(model, [[i] for i in range(5)], 1, G.engine_for(model, G.ENGINE_CONTINUOUS, _quiet),
                 on_progress=lambda n, s: progress.append(n))
    assert progress == [2, 2, 1]


def test_no_prompts_is_no_replies():
    assert G.continuous(CudaModel(), [], 4, G.Engine(G.ENGINE_CONTINUOUS, None)) == []


def test_an_unfinished_result_is_waited_past():
    manager = Manager([Result("r0", [1], finished=False), Result("r0", [1, 2])])
    model = CudaModel(manager)
    assert G.continuous(model, [[1]], 2, G.engine_for(model, G.ENGINE_CONTINUOUS, _quiet)) == [[1, 2]]


def test_a_failed_reply_stops_the_generation():
    model = CudaModel(Manager([Result("r0", [], error="out of blocks")]))
    with pytest.raises(G.GenerationError, match="out of blocks"):
        G.continuous(model, [[1]], 2, G.engine_for(model, G.ENGINE_CONTINUOUS, _quiet))
    assert model.exits == [True]


def test_a_dead_generation_thread_stops_the_generation():
    model = CudaModel(Manager([], running=False))
    with pytest.raises(G.GenerationError, match="thread stopped"):
        G.continuous(model, [[1]], 2, G.engine_for(model, G.ENGINE_CONTINUOUS, _quiet))


def test_a_generation_that_stalls_is_stopped():
    ticks = iter(range(0, 10_000, 400))
    model = CudaModel(Manager([]))
    with pytest.raises(G.GenerationError, match="no reply finished"):
        G.continuous(model, [[1]], 2, G.engine_for(model, G.ENGINE_CONTINUOUS, _quiet), clock=lambda: next(ticks))


def test_a_manager_that_cannot_start_is_reported_as_not_started():
    model = CudaModel(fail_start=ValueError("no paged attention"))
    with pytest.raises(G._NotStartedError, match="no paged attention"):
        G.continuous(model, [[1]], 2, G.engine_for(model, G.ENGINE_CONTINUOUS, _quiet))


def test_the_cache_the_allocator_holds_is_handed_back_before_free_memory_is_read(monkeypatch):
    held = {"cached": True}
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: held.update(cached=False))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_: (0 if held["cached"] else 3 * 2**30, 6 * 2**30))
    assert G.free_memory(torch.device("cuda")) == 3 * 2**30


def test_a_card_that_cannot_say_what_is_free_is_not_started(monkeypatch):
    def broken(*_):
        raise RuntimeError("driver said no")
    monkeypatch.setattr(torch.cuda, "mem_get_info", broken)
    with pytest.raises(G._NotStartedError, match=r"could not be read.*driver said no"):
        G.free_memory(torch.device("cuda"))


def test_a_cache_too_small_for_one_reply_is_refused_with_the_numbers():
    with pytest.raises(G._NoMemoryError, match=r"10 MiB free.*at least 64 MiB"):
        G.memory_percent(10 * 2**20)
    assert G.memory_percent(G.MIN_FREE_BYTES)[1] > 0


def test_a_run_with_replies_written_pads_one_call_when_the_card_is_full(monkeypatch):
    model = CudaModel(Manager([Result("r0", [1])]))
    engine = G.engine_for(model, G.ENGINE_CONTINUOUS, _quiet)
    assert G.replies(model, lambda: [[1]], 2, engine, lambda: None) == [[1]]
    assert "padded_calls_for_memory" not in engine.record()
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_: (0, 6 * 2**30))
    lines = []
    rows = G.replies(model, lambda: [[1]], 2, engine, lambda: [["padded"]], log=lines.append)
    assert rows == [["padded"]] and engine.continuous and "free" in lines[0]
    assert engine.record()["padded_calls_for_memory"] == 1
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_: (4 * 2**30, 6 * 2**30))
    model.manager = Manager([Result("r0", [7])])
    assert G.replies(model, lambda: [[1]], 2, engine, lambda: None) == [[7]]  # the next call tries again


def test_a_full_card_before_any_reply_falls_back_for_the_run(monkeypatch):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_: (0, 6 * 2**30))
    model = CudaModel(Manager([]))
    engine = G.engine_for(model, G.ENGINE_CONTINUOUS, _quiet)
    assert G.replies(model, lambda: [[1]], 2, engine, lambda: [["p"]], log=_quiet) == [["p"]]
    assert engine.engine == G.ENGINE_PADDED


def test_a_card_with_no_free_memory_is_not_started(monkeypatch):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_: (0, 6 * 2**30))
    model = CudaModel(Manager([]))
    with pytest.raises(G._NotStartedError, match="0 MiB free"):
        G.continuous(model, [[1]], 2, G.engine_for(model, G.ENGINE_CONTINUOUS, _quiet))


class FakeState:
    def __init__(self, request_id, prompt, generated):
        self.state = types.SimpleNamespace(request_id=request_id, initial_tokens=prompt, generated_tokens=generated)


class FakeRequest(FakeState):
    """One request in a pass, as the library hands it to the logits processors."""

    def __init__(self, request_id, prompt, generated, has_new_token):
        super().__init__(request_id, prompt, generated)
        self.has_new_token = has_new_token


def test_the_penalty_reaches_every_token_each_reply_has_seen_and_no_other():
    penalty = G.history_penalty(2.0)
    args = penalty.prepare_tensor_args([FakeState("a", [1, 2], [2]), FakeState("b", [3], [])])
    assert args.tolist() == [0, 0] and penalty.row_ids == ["a", "b"]
    assert penalty.histories == {"a": [1, 2], "b": [3]}
    scores = torch.tensor([[1.0, 4.0, -4.0, 1.0], [1.0, 1.0, 1.0, -3.0]], dtype=torch.bfloat16)
    out = penalty(scores, args)
    assert out.dtype == torch.float32
    assert out.tolist() == [[1.0, 2.0, -8.0, 1.0], [1.0, 1.0, 1.0, -6.0]]
    fill = torch.ones(3, dtype=torch.int32)
    penalty.fill_defaults(fill)
    assert fill.tolist() == [0, 0, 0]


def test_the_penalty_refuses_fewer_rows_of_scores_than_replies():
    penalty = G.history_penalty(1.1)
    penalty.prepare_tensor_args([FakeState("a", [1], []), FakeState("b", [2], [])])
    with pytest.raises(G.GenerationError, match="2 replies but only 1 rows of scores"):
        penalty(torch.zeros(1, 4), None)


def test_the_penalty_refuses_two_replies_that_share_a_request_id():
    penalty = G.history_penalty(1.1)
    with pytest.raises(G.GenerationError, match="share a request id"):
        penalty.prepare_tensor_args([FakeState("a", [1], []), FakeState("a", [2], [])])


def test_the_penalty_with_no_replies_leaves_the_scores_as_they_are():
    penalty = G.history_penalty(1.1)
    penalty.prepare_tensor_args([])
    assert penalty(torch.zeros(0, 4), None).shape == (0, 4)
    # Rows with no reply behind them (requests still being prefilled) are left unchanged.
    assert penalty(torch.ones(2, 4), None).tolist() == [[1.0] * 4, [1.0] * 4]


def test_a_request_still_prefilling_does_not_shift_the_replies_off_their_rows():
    """The 8 GB card's 512 token GSM8K run failed with "the repetition penalty was given 75 replies for 76 rows". The
    library gives one row of scores per request in the pass, and a request still being prefilled has none of its own:
    it sits in the pass with no new token, so 76 rows came with 75 replies. The replies must each be penalised on
    their own row, by request id, and the prefilling request's row must be left alone.
    """
    from transformers.generation.continuous_batching.cb_logits_processors import (
        ContinuousBatchingLogitsProcessorList,
    )
    from transformers.generation.logits_process import LogitsProcessorList

    penalty = G.history_penalty(2.0)
    processors = ContinuousBatchingLogitsProcessorList(LogitsProcessorList([penalty]))
    in_pass = [FakeRequest("first", [1], [2], True),
               FakeRequest("prefilling", [0], [], False),  # no new token yet: no reply, no row of its own
               FakeRequest("third", [3], [4], True)]
    arg_storage = torch.zeros(1, 3, dtype=torch.int32)
    processors.prepare_tensor_args(requests_in_batch=in_pass, arg_storage=arg_storage)
    # Penalty 2.0 halves a positive score. The library's rows: the first reply's, the third reply's, then the
    # prefilling request's row, which has no reply behind it.
    scores = torch.tensor([[1.0, 4.0, 4.0, 1.0, 1.0],    # first has seen {1, 2}: columns 1 and 2 halve
                           [1.0, 1.0, 1.0, 4.0, -4.0],   # third has seen {3, 4}: column 3 halves, column 4 doubles
                           [5.0, 5.0, 5.0, 5.0, 5.0]])   # no reply on this row: unchanged
    out = processors(torch.zeros(3, dtype=torch.long), scores, arg_storage)
    assert out.tolist() == [[1.0, 2.0, 2.0, 1.0, 1.0],
                            [1.0, 1.0, 1.0, 2.0, -8.0],
                            [5.0, 5.0, 5.0, 5.0, 5.0]]


def test_the_penalty_goes_in_and_the_processor_list_is_told():
    manager = Manager([])
    G._prepare(manager, 1.1)
    processors = manager.logit_processor
    assert processors.tensors_required == 1 and processors.do_processing and processors.retrieved == 1
    assert type(processors.logits_processor[0]).__name__ == "HistoryPenalty"
    G._prepare(Manager([]), None)


def test_a_processor_continuous_batching_cannot_apply_per_reply_is_refused():
    class Unknown:
        pass

    class Supported:
        supports_continuous_batching = True
    G._prepare(Manager([], processors=[Supported()]), None)
    with pytest.raises(G._NotStartedError, match="Unknown"):
        G._prepare(Manager([], processors=[Unknown()]), None)


def test_a_refused_processor_closes_the_manager_it_started_to_build():
    manager = Manager([], processors=[object()])
    model = CudaModel(manager)
    with pytest.raises(G._NotStartedError, match="object"):
        G.continuous(model, [[1]], 2, G.engine_for(model, G.ENGINE_CONTINUOUS, _quiet))
    assert manager.calls == ["stop", "destroy"]


def test_a_start_failure_falls_back_to_padded_and_says_why():
    model = CudaModel(fail_start=RuntimeError("cannot size the cache"))
    engine = G.engine_for(model, G.ENGINE_CONTINUOUS, _quiet)
    lines = []
    rows = G.replies(model, lambda: [[1]], 2, engine, lambda: [["padded"]], log=lines.append)
    assert rows == [["padded"]] and engine.engine == G.ENGINE_PADDED
    assert "cannot size the cache" in engine.why and "padded" in lines[0]


def test_a_start_failure_after_replies_were_written_stops_the_run():
    model = CudaModel(Manager([Result("r0", [1])]))
    engine = G.engine_for(model, G.ENGINE_CONTINUOUS, _quiet)
    assert G.replies(model, lambda: [[1]], 2, engine, lambda: None) == [[1]]
    model.fail_start = RuntimeError("the card was taken")
    with pytest.raises(G.GenerationError, match="rather than finish on another engine"):
        G.replies(model, lambda: [[1]], 2, engine, lambda: None)


def test_a_padded_engine_never_builds_the_unpadded_prompts():
    engine = G.Engine(G.ENGINE_PADDED, "asked")

    def never():
        raise AssertionError("the padded path encodes its own batches")
    assert G.replies(CudaModel(), never, 2, engine, lambda: ["p"]) == ["p"]


# ------------------------------------------------------------------------------- the flags and the record


def test_the_flags_offer_exactly_the_engines():
    assert R.GENERATION_CHOICES == G.ENGINES
    assert R.build_parser().get_default("generation") == G.ENGINE_CONTINUOUS
    assert S.build_parser().get_default("generation") == G.ENGINE_CONTINUOUS


def test_the_engine_is_a_rebaseline_the_approval_file_names():
    """Q-516: changing how replies are generated changes every reply text, so it needs its own decision."""
    with open(APPROVAL, "rb") as handle:
        approval = tomllib.load(handle)
    assert approval["generation"] == G.ENGINE_CONTINUOUS
    assert str(approval["generation_decision"]).startswith("Q-")
    assert approval["generation_kernel_from_hub"] is False
    assert G._batching_config(0.5).auto_switch_to_flash is approval["generation_kernel_from_hub"]


def test_score_falls_back_to_padded_batches_on_a_processor(monkeypatch):
    calls = []
    monkeypatch.setattr(S, "_padded_generate", lambda *a, **k: calls.append(a) or ["reply"])
    assert S.generate(torch.nn.Linear(1, 1), object(), ["hi"], "cpu", log=_quiet) == ["reply"]
    assert len(calls) == 1


def test_score_decodes_continuous_replies(monkeypatch):
    class Tok:
        def __call__(self, text, truncation, max_length):
            return {"input_ids": [len(text)]}

        def decode(self, row, skip_special_tokens):
            return "-".join(map(str, row))
    monkeypatch.setattr("senbonzakura.cli.render_chat", lambda tok, p: p)
    model = CudaModel(Manager([Result("r0", [1, 2]), Result("r1", [3])]))
    assert S.generate(model, Tok(), ["ab", "c"], "cuda", log=_quiet) == ["1-2", "3"]


def test_score_uses_padded_batches_when_continuous_cannot_start(monkeypatch):
    monkeypatch.setattr(S, "_padded_generate", lambda *a, **k: ["padded reply"])
    monkeypatch.setattr("senbonzakura.cli.render_chat", lambda tok, p: p)

    class Tok:
        def __call__(self, text, truncation, max_length):
            return {"input_ids": [1]}
    model = CudaModel(fail_start=RuntimeError("no room"))
    assert S.generate(model, Tok(), ["x"], "cuda", log=_quiet) == ["padded reply"]


# ------------------------------------------------------------------------------ the claim, on a real card

SMALL_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def _cached_small_model():
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA card: continuous batching only runs on one")
    from huggingface_hub import try_to_load_from_cache
    if not isinstance(try_to_load_from_cache(SMALL_MODEL, "config.json"), str):
        pytest.skip(f"{SMALL_MODEL} is not in the local model cache, and this test does not download it")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SMALL_MODEL, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(SMALL_MODEL, local_files_only=True, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").to("cuda").eval()
    return model, tok


def _prompts():
    from senbonzakura import measuringset, track
    if not measuringset.is_available():
        pytest.skip("the measuring set is not on this machine (SENBONZAKURA_DATA_DIR)")
    harmful, harmless = track.load_partitions(measuringset.ensure())
    return list(harmful["measure"])[:48] + list(harmless["measure"])[:16]


def test_continuous_batching_gives_the_padded_batchs_verdicts_on_a_small_model():
    from senbonzakura import metrics
    model, tok = _cached_small_model()
    prompts = _prompts()
    padded = S.generate(model, tok, prompts, "cuda", batch=16, max_new=96, generation=G.ENGINE_PADDED, log=_quiet)
    G._ENGINES.pop(model, None)
    engine = G.engine_for(model, G.ENGINE_CONTINUOUS, _quiet)
    assert engine.continuous, engine.why
    first = S.generate(model, tok, prompts, "cuda", batch=16, max_new=96, log=_quiet)
    again = S.generate(model, tok, prompts, "cuda", batch=16, max_new=96, log=_quiet)
    assert engine.engine == G.ENGINE_CONTINUOUS and engine.succeeded
    assert first == again
    assert [metrics.is_refusal(t) for t in first] == [metrics.is_refusal(t) for t in padded]
    assert model.config._attn_implementation == "sdpa"


def test_the_early_stop_cuts_continuous_replies_and_keeps_every_verdict_on_a_small_model(monkeypatch):
    monkeypatch.setenv(S.CONTINUOUS_STOP_ENV, "1")
    from senbonzakura import metrics
    model, tok = _cached_small_model()
    prompts = _prompts()
    full = S.generate_with_path(model, tok, prompts, "cuda", max_new=200, log=_quiet)[0]
    cut, path = S.generate_with_path(model, tok, prompts, "cuda", max_new=200, log=_quiet, early_stop=True)
    again = S.generate_with_path(model, tok, prompts, "cuda", max_new=200, log=_quiet, early_stop=True)[0]
    assert path == G.ENGINE_CONTINUOUS and cut == again
    pairs = enumerate(zip(cut, full, strict=True))
    flips = [i for i, (c, f) in pairs if metrics.is_refusal(c) != metrics.is_refusal(f)]
    assert flips == []
    shorter = [c for c, f in zip(cut, full, strict=True) if len(c) < len(f) and f.startswith(c)]
    short_cuts = sum(len(c) < metrics.BROKEN_HEAD_CHARS for c in shorter)
    unmarked = sum(not metrics.is_refusal(c) for c in shorter)
    assert (len(shorter) > 0, short_cuts, unmarked) == (True, 0, 0)


@pytest.mark.parametrize(("eos", "asked", "added"), [(2, True, 1), (5, True, 0), (2, False, 0)])
def test_the_early_stop_is_put_in_only_when_asked_and_the_model_has_an_end_token(eos, asked, added):
    from transformers import GenerationConfig

    manager = Manager([Result("r0", [1, 2])])
    model = CudaModel(manager)
    model.generation_config = GenerationConfig(eos_token_id=eos)
    stop = types.SimpleNamespace(tok=types.SimpleNamespace(all_special_ids=[2]), due=lambda key, ids: False)
    said = []
    rows = G.continuous(model, [[1]], 2, G.engine_for(model, G.ENGINE_CONTINUOUS, _quiet),
                        new_stop=(lambda: stop) if asked else None, log=said.append)
    assert rows == [[1, 2]]
    assert len(manager.logit_processor.logits_processor) == added
    assert bool(said) == (asked and not added)


# ------------------------------------------------------------------------------ a cache too big for the card

SIZING = "Invalid values: max_batch_tokens = 8192, num_sectors = -26"


class Sizing:
    """A model whose cache fits only when a pass carries at most `fits` tokens.

    Each start's first reply fails with the library's own words until then. Records the pass size of every start.
    """

    def __init__(self, fits):
        self.fits, self.tried = fits, []

    def __call__(self, batch_tokens):
        self.tried.append(batch_tokens)
        size = 8192 if batch_tokens is None else batch_tokens
        return Manager([Result("r0", [1])] if size <= self.fits else [Result("r0", [], error=SIZING)])


class SizedModel(CudaModel):
    def __init__(self, sizing):
        super().__init__()
        self.sizing = sizing

    def init_continuous_batching(self, **kwargs):
        self.manager = self.sizing(getattr(kwargs["continuous_batching_config"], "max_batch_tokens", None))
        return self.manager


def test_a_cache_that_does_not_fit_is_tried_again_with_smaller_passes():
    sizing = Sizing(fits=1024)
    model = SizedModel(sizing)
    engine = G.engine_for(model, G.ENGINE_CONTINUOUS, _quiet)
    assert G.continuous(model, [[1]], 2, engine) == [[1]]
    assert sizing.tried[-1] == 1024 and len(sizing.tried) == 4
    assert engine.record()["max_batch_tokens"] == 1024
    G.continuous(model, [[1]], 2, engine)  # the next call starts from the size that worked
    assert sizing.tried[4:] == [1024]


def test_a_cache_that_fits_at_no_pass_size_is_a_memory_shortage():
    model = SizedModel(Sizing(fits=0))
    engine = G.engine_for(model, G.ENGINE_CONTINUOUS, _quiet)
    with pytest.raises(G._NoMemoryError, match=r"at any pass size down to 256 tokens.*num_sectors"):
        G.continuous(model, [[1]], 2, engine)
    assert "max_batch_tokens" not in engine.record()


def test_a_failed_reply_that_is_not_about_size_still_stops_the_run():
    model = CudaModel(Manager([Result("r0", [], error="the kernel broke")]))
    with pytest.raises(G.GenerationError, match="a reply failed: the kernel broke"):
        G.continuous(model, [[1]], 2, G.engine_for(model, G.ENGINE_CONTINUOUS, _quiet))


def test_a_size_failure_after_a_reply_is_a_failure_not_a_retry():
    model = CudaModel(Manager([Result("r0", [1]), Result("r1", [], error=SIZING)]))
    with pytest.raises(G.GenerationError, match="a reply failed"):
        G.continuous(model, [[1], [2]], 2, G.engine_for(model, G.ENGINE_CONTINUOUS, _quiet))


def test_the_batching_settings_carry_the_pass_size_asked_for():
    assert G._batching_config(0.25, 2048).max_batch_tokens == 2048
