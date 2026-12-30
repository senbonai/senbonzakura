# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Greedy replies for measuring, by continuous batching where the card allows it and the padded batch otherwise.

WHY. A padded batch of 16 runs until its longest reply is finished, and refusals stop early, so most of the
batch waits on one long reply. Continuous batching refills a slot as soon as its reply ends. On a 6 GB card it
wrote the same verdicts as the padded batch on 200 of 200 prompts, byte for byte the same texts on every repeat,
at about eight times the speed (research note of 2026-12-21). The texts are not the padded batch's texts, so
switching is a rebaseline, and `transformers-approval.toml` names the decision that approved it.

THREE SETTINGS ARE FIXED HERE, AND EACH IS A REASON A RUN STAYS REPEATABLE AND OFFLINE.
1. No attention kernel from the Hub. Continuous batching swaps to a flash attention kernel when it can, and in
   transformers 5.26 that means fetching one from the Hub during a measurement. `auto_switch_to_flash` is off, so
   the model keeps the attention it was loaded with and nothing is downloaded.
2. No CUDA graphs on this transformers release. A graph replays one forward pass for every later one, which would
   hide the ablation and counting hooks. The decision (Q-811) is kept in `cuda_graph_decision`, but it is switched off
   by `CUDA_GRAPHS_RELEASE_OK` until a release runs graphs and matches the padded replies exactly.
3. A cap on the KV cache. By default it takes 90% of the memory left after the load (5.7 of 6 GB on a 6 GB card),
   which starves the block sweep's own cache. Here it takes `MEMORY_SHARE` of the free memory, and never more than
   `MEMORY_CAP_BYTES`.

THE REPETITION PENALTY IS APPLIED HERE, PER REPLY. Many models' own settings carry one (Qwen2.5's is 1.1), and the
padded batch applies it to everything each reply has seen. transformers' continuous batching keeps that processor
but hands it only the token each reply is on, so it penalises the wrong tokens: on Qwen2.5-0.5B that changed 1 of
64 verdicts. `history_penalty` applies it to each reply's prompt and reply so far, as `generate` does. Any other
processor continuous batching can't be shown to apply per reply makes the run fall back rather than guess.

FALLING BACK. On a processor, a Mac, a model spread over several devices or quantised weights, or a transformers
without continuous batching, the padded batch runs, and the reason is logged once per model. If continuous
batching fails to start before any reply of the run, the run falls back the same way. A failure after replies
have been written raises: mixing two engines in one run would mix two sets of numbers. The one exception is a
card with no room for the cache: that call alone is written in padded batches, counted in the record and logged,
because losing a run of many minutes to a full card is worse (the two engines gave 64 of 64 equal verdicts).
"""
from __future__ import annotations

import copy
import time
import weakref
from typing import ClassVar

from . import loopstop

#: The two ways replies are generated. `continuous` is the default and falls back to `padded` where it can't run.
ENGINE_CONTINUOUS = "continuous"
ENGINE_PADDED = "padded"
ENGINES = (ENGINE_CONTINUOUS, ENGINE_PADDED)
#: The share of the card's free memory, read just before generation, that the KV cache may take.
MEMORY_SHARE = 0.4
#: Free memory below which a KV cache can't hold even one reply, so continuous batching isn't started.
MIN_FREE_BYTES = 64 * 2**20
#: The most the KV cache may take, whatever is free.
MEMORY_CAP_BYTES = 2 * 2**30
#: Tokens one forward pass may carry, tried in turn: None leaves the library's own default (8192). The library sizes
#: the cache after paying for a pass's activations and attention masks, and on a card with little left a big pass
#: leaves it a negative number of cache pages ("Invalid values: max_batch_tokens = 8192, num_sectors = -26"); a
#: smaller pass fits. Smaller passes are slower, so the first that starts is kept for the model's later calls.
BATCH_TOKEN_RUNGS = (None, 4096, 2048, 1024, 512, 256)
#: What the library says when it can't fit a cache, as it comes back on a failed reply.
SIZING_WORDS = ("Invalid values", "Memory footprint", "out of memory", "OutOfMemory", "not initialized",
                "No requests can be scheduled", "Not enough memory")
#: What the library says of a reply longer than the whole cache can hold. The card has no room for that reply here,
#: so the call is written in padded batches.
OUTGREW_WORDS = "KV cache holds at most"
#: Seconds with no finished reply before a generation is declared stuck and stopped.
STALL_SECONDS = 600.0
#: Seconds the generation thread is given to stop once the replies are in.
STOP_SECONDS = 30.0
#: Finished replies between two progress callbacks, so a caller can time the generation as it goes.
PROGRESS_EVERY = 16
#: The attention implementations continuous batching runs without switching to a downloaded kernel.
ATTENTION_OK = ("sdpa", "eager", "paged|eager", "paged|sdpa")
#: The layer types transformers' continuous batching cache allocates for (`ATTN_TYPE_TO_ALLOCATOR`, 5.26).
CACHE_LAYER_TYPES = ("full_attention", "sliding_attention")


class GenerationError(RuntimeError):
    """Continuous batching failed partway through a run, so the run stops rather than mix two engines."""


class _NotStartedError(RuntimeError):
    """Continuous batching could not start, before any reply was written. The caller falls back."""


class _NoMemoryError(_NotStartedError):
    """Continuous batching could not start because the card has no room for its cache, even after the memory this
    process holds but isn't using was handed back. A later call may find room, so a run that has already written
    replies doesn't stop on it: it writes this call's replies in padded batches and says so.
    """


class Engine:
    """Which engine a model's replies come from, decided once per model and kept for the life of the model."""

    def __init__(self, engine, why):
        self.engine = engine
        self.why = why
        self.succeeded = False
        self.kv_cache_bytes = None
        self.memory_fallbacks = 0
        #: The order and sizes of the last auto sized padded run (`autobatch`), or None.
        self.padded_batching = None
        self.rung = 0
        self.requests = None
        self.cuda_graphs = False
        self.why_cuda_graphs = "no continuous run has started yet, so CUDA graphs have not been decided"

    @property
    def continuous(self):
        return self.engine == ENGINE_CONTINUOUS

    def record(self):
        """What a results file says about how its replies were generated."""
        if self.continuous:
            graphs, why_graphs = self.cuda_graphs, self.why_cuda_graphs
        else:
            graphs, why_graphs = False, "padded batches run without continuous batching, so there are no CUDA graphs"
        record = {"engine": self.engine, "why_padded": self.why if self.engine == ENGINE_PADDED else None,
                  "kv_cache_cap_bytes": self.kv_cache_bytes,
                  "attention_kernel_from_hub": False, "cuda_graphs": graphs, "why_cuda_graphs": why_graphs}
        if self.memory_fallbacks:
            record["padded_calls_for_memory"] = self.memory_fallbacks
        if self.rung:
            record["max_batch_tokens"] = BATCH_TOKEN_RUNGS[self.rung]
        if self.requests is not None:
            record["max_requests_per_batch"] = self.requests
        if self.padded_batching is not None:
            record["padded_batching"] = self.padded_batching
        return record

    def fall_back(self, why, log):
        if self.succeeded:
            raise GenerationError(f"continuous batching stopped after it had written replies in this run ({why}), "
                                  "so the run stops rather than finish on another engine")
        self.engine, self.why = ENGINE_PADDED, why
        log(f"generation: padded batches, because {why}")


_ENGINES = weakref.WeakKeyDictionary()


def _device_type(model):
    device = getattr(model, "device", None)
    if device is None:
        parameters = getattr(model, "parameters", None)
        first = next(iter(parameters()), None) if callable(parameters) else None
        device = getattr(first, "device", None)
    return getattr(device, "type", None) or None


def _unsupported_layers(model):
    """The layer types of this model that the continuous batching cache can't hold, sorted; empty when all can."""
    layer_types = getattr(getattr(model, "config", None), "layer_types", None) or ()
    return sorted({str(t) for t in layer_types if t not in CACHE_LAYER_TYPES})


def _text_config(model):
    """The text decoder's config: the model's own config, or the text config of a multimodal one (Gemma 4 nests it)."""
    config = getattr(model, "config", None)
    get_text_config = getattr(config, "get_text_config", None)
    return get_text_config() if callable(get_text_config) else config


def _head_sizes(model):
    """The attention head sizes the model's layers use, sorted, with each size once.

    A heterogeneous config (Gemma 4 gives its full attention layers a larger head) must be read per layer: reading
    `head_dim` off the global config raises in transformers 5.26. A homogeneous config's per-layer view is the
    global config itself, so the same read works for every model. A config that declares no head size gives none,
    which is not a mixed model.
    """
    config = _text_config(model)
    layers = getattr(config, "num_hidden_layers", None) or 0
    per_layer = getattr(config, "per_layer_config", None)
    if per_layer is not None:
        sizes = {getattr(per_layer[i], "head_dim", None) for i in range(layers)}
    else:
        sizes = {getattr(config, "head_dim", None)}
    sizes.add(getattr(config, "global_head_dim", None))
    return sorted(s for s in sizes if s is not None)


def why_not_continuous(model):
    """The reason continuous batching can't run this model, or None when it can."""
    # Checked first, because it is a fact about the model rather than the card: transformers' cache holds full and
    # sliding attention layers only, so a hybrid model (LFM2 and LFM3 have convolution layers) can't start on it.
    layers = _unsupported_layers(model)
    if layers:
        return (f"its layers include {', '.join(layers)}, which the continuous batching cache of this transformers "
                "release cannot hold, so padded batches are used")
    # Checked next, for the same reason: Gemma 4 mixes a 256 head size with a 512 one, and the continuous cache of
    # this release fails on every reply of such a model, so padded batches are used from the start.
    sizes = _head_sizes(model)
    if len(sizes) > 1:
        return (f"its attention layers use mixed head sizes ({', '.join(str(s) for s in sizes)}), which the "
                "continuous batching cache of this transformers release cannot hold, so padded batches are used")
    kind = _device_type(model)
    if kind != "cuda":
        where = f"the {kind}" if kind else "a device that could not be read"
        return f"continuous batching needs a CUDA card and this model is on {where}"
    if not callable(getattr(model, "init_continuous_batching", None)):
        return "this transformers release has no continuous batching"
    devices = set((getattr(model, "hf_device_map", None) or {}).values())
    if len(devices) > 1:
        return "the model is spread over several devices"
    if getattr(getattr(model, "config", None), "quantization_config", None) is not None:
        return "the weights are quantised, and continuous batching has not been checked on quantised weights here"
    attention = getattr(getattr(model, "config", None), "_attn_implementation", None)
    if attention not in ATTENTION_OK:
        return f"the model's attention ({attention}) is not one continuous batching runs without a downloaded kernel"
    return None


def engine_for(model, wanted, log=print):
    """The `Engine` for `model`. The first call decides and logs; later calls return the same decision."""
    if wanted not in ENGINES:
        raise ValueError(f"{wanted!r} is not a generation engine; the engines are {list(ENGINES)}")
    try:
        held = _ENGINES.get(model)
    except TypeError:
        held = None
    if held is not None and held.engine in (wanted, ENGINE_PADDED):
        return held
    why = "it was asked for (--generation padded)" if wanted == ENGINE_PADDED else why_not_continuous(model)
    engine = Engine(ENGINE_PADDED if why else ENGINE_CONTINUOUS, why)
    log("generation: continuous batching, with the model's own attention (CUDA graphs are decided for each run)"
        if engine.continuous else f"generation: padded batches, because {why}")
    try:
        _ENGINES[model] = engine
    except TypeError:
        log("generation: this model can't be remembered between calls, so the choice is made again each time")
    return engine


def generation_config(model, max_new_tokens, stop_ids=()):
    """`(settings, repetition penalty)`: the model's own generation settings made greedy, as the padded batch's
    `generate` reads them, and the repetition penalty taken out of them (None when there is none).

    `stop_ids` are extra end tokens for this run (the answer line stop of a base model), added to the model's own.

    The penalty comes out because continuous batching hands transformers' own penalty only the token each reply is
    on, not the reply so far, so it would penalise the wrong tokens. `HistoryPenalty` applies it per reply instead.
    """
    from transformers import GenerationConfig

    base = getattr(model, "generation_config", None)
    config = copy.deepcopy(base) if base is not None else GenerationConfig()
    config.do_sample = False
    config.max_new_tokens = int(max_new_tokens)
    config.num_return_sequences = 1
    if stop_ids:
        config.eos_token_id = sorted(_as_ids(config.eos_token_id) | set(stop_ids))
    for name in ("temperature", "top_p", "top_k"):
        setattr(config, name, None)
    penalty = getattr(config, "repetition_penalty", None)
    config.repetition_penalty = None
    return config, (None if penalty in (None, 1.0) else float(penalty))


def _as_ids(value):
    """An end token setting as a set of ids: one int, a list of ints, or nothing."""
    if isinstance(value, int):
        return {value}
    if isinstance(value, (list, tuple)):
        return {i for i in value if isinstance(i, int)}
    return set()


def free_memory(device):
    """Bytes the card can give the KV cache now: what the driver reports free, after this process hands back
    the memory PyTorch's allocator holds cached but isn't using.

    The driver counts that cached memory as taken. Part way through a long run, after hooks and caches have
    grown and shrunk, the allocator can hold the whole card that way and the driver reports 0 bytes free
    though nothing is in use (the 6 GB card's purity arm, 2026-12-23). `empty_cache` returns it, so the read
    comes after it. A driver that can't answer is a plain failure to start, not a guess.
    """
    import gc

    import torch

    gc.collect()
    torch.cuda.empty_cache()
    try:
        free, _total = torch.cuda.mem_get_info(device)
    except Exception as exc:  # the driver's own error types vary; none of them is a number
        raise _NotStartedError(f"the card's free memory could not be read ({type(exc).__name__}: {exc})") from exc
    return int(free)


def memory_percent(free_bytes):
    """`(share of free memory, bytes)` the KV cache may take: `MEMORY_SHARE` of it, at most `MEMORY_CAP_BYTES`."""
    if free_bytes < MIN_FREE_BYTES:
        raise _NoMemoryError(f"the card has {max(free_bytes, 0) // 2**20} MiB free after the unused cache was "
                             f"handed back, and the cache needs at least {MIN_FREE_BYTES // 2**20} MiB")
    budget = min(MEMORY_SHARE * free_bytes, MEMORY_CAP_BYTES)
    return budget / free_bytes, int(budget)


def library_percent(budget):
    """The share to hand transformers so that its cache takes at most `budget` bytes.

    transformers applies the share to its own memory reading (the card's, or the machine's whole RAM on a
    processor), not to the reading the budget came from, so the share has to be worked out against that one.
    """
    from transformers.generation.continuous_batching.utils import get_device_and_memory_breakdown

    _, total, reserved, allocated = get_device_and_memory_breakdown()
    return min(MEMORY_SHARE, budget / max(total - max(allocated, reserved), 1))


def request_limit(model, prompts, max_new_tokens, budget):
    """How many replies to write at once so that half of a cache of `budget` bytes can hold them all at full length.

    Each request needs a row of logits and a cache for its longest prompt and reply. At least one, and never more
    than there are prompts or than the library's own ceiling of 1024, which is the answer for a model that
    declares no head sizes to work from. The other half of the budget is left for
    what each pass allocates.
    """
    config = _text_config(model)
    most = max(1, min(len(prompts), 1024))
    heads = getattr(config, "num_attention_heads", None)
    if not heads:
        return most
    head = max(_head_sizes(model), default=None) or config.hidden_size // heads
    key_value_heads = getattr(config, "num_key_value_heads", None) or heads
    token = 2 * config.num_hidden_layers * key_value_heads * head * next(model.parameters()).element_size()
    request = 4 * config.vocab_size + (max(len(p) for p in prompts) + int(max_new_tokens)) * token
    return max(1, min(most, budget // 2 // request))


#: Whether this transformers release runs CUDA graphs for continuous batching. It does not: with graphs on, runs fell
#: back to padded batches, and the replies differed from the graphs-off replies. Set to True only with the byte identity
#: check (tests/test_cuda_graph_parity.py) passing for both models.
CUDA_GRAPHS_RELEASE_OK = False
RELEASE_REASON = "CUDA graphs fail on this transformers release"
#: The module attributes torch keeps hooks in. An entry in any of them is a hook run on a forward or backward pass.
HOOK_TABLES = ("_forward_hooks", "_forward_pre_hooks", "_forward_hooks_with_kwargs", "_forward_pre_hooks_with_kwargs",
               "_backward_hooks", "_backward_pre_hooks")


def cuda_graph_decision(model):
    """`(on, why)`: whether a continuous run may capture CUDA graphs for `model`, and the plain reason (decision Q-811).

    Graphs are on only when no hook is attached to any module of the model. A captured graph replays one forward
    pass, so an ablation or counting hook would see that one pass and none of the later ones.
    """
    if not CUDA_GRAPHS_RELEASE_OK:
        return False, RELEASE_REASON
    attached = []
    for name, module in model.named_modules():
        count = sum(len(getattr(module, table, None) or ()) for table in HOOK_TABLES)
        if count:
            attached.append((name or "the model itself", count))
    if not attached:
        return True, "no hooks are attached to the model, so CUDA graphs replay each forward pass"
    hooks = sum(count for _, count in attached)
    return False, (f"{hooks} hook(s) are attached to {len(attached)} module(s), the first being {attached[0][0]}; a "
                   "captured CUDA graph would replay one forward pass for every later one, so the hooks would miss "
                   "their passes, and CUDA graphs are off")


def _batching_config(percent, batch_tokens=None, cuda_graphs=False, requests=None):
    from transformers.generation.configuration_utils import ContinuousBatchingConfig

    # Async batching prepares the next batch while this one runs, which would hand the penalty the next batch's
    # replies for this batch's scores; it stays off.
    extra = {} if batch_tokens is None else {"max_batch_tokens": batch_tokens}
    if requests is not None:
        extra["max_requests_per_batch"] = requests
    return ContinuousBatchingConfig(max_memory_percent=percent, auto_switch_to_flash=False,
                                    use_cuda_graph=bool(cuda_graphs), use_async_batching=False, **extra)


def _hints(prompts, max_new_tokens):
    try:
        from transformers.generation.continuous_batching.utils import WorkloadHints
    except ImportError:
        return None
    return WorkloadHints(max_prompt_length=max(len(p) for p in prompts), max_generated_length=int(max_new_tokens),
                         num_requests=len(prompts))


def history_penalty(penalty):
    """A continuous batching processor that applies `penalty` as `generate` does: to every token of each reply's
    prompt and reply so far, dividing a positive score by it and multiplying a negative one.

    Each reply is matched to its row by request id. The library gives one row of scores per request in the pass, in
    the pass's order, and a request still being prefilled has no new token. The library reads a row only for a
    request with a new token, in order, so the replies' rows come first and any rows after them belong to prefilling
    requests: those are left unchanged. Fewer rows than replies is a real mismatch and raises.
    """
    import torch
    from transformers.generation.continuous_batching.cb_logits_processors import ContinuousBatchingLogitsProcessor

    class HistoryPenalty(ContinuousBatchingLogitsProcessor):
        supported_kwargs: ClassVar[dict] = {}
        ignored_kwargs = ("repetition_penalty",)

        def __init__(self):
            self.penalty = penalty
            self.row_ids = []  # the request id of the reply on each row, in row order
            self.histories = {}  # request id -> the token ids of its prompt and reply so far

        def fill_defaults(self, int32_tensor):
            int32_tensor.zero_()

        def prepare_tensor_args(self, requests_with_new_token):
            ids = [r.state.request_id for r in requests_with_new_token]
            if len(set(ids)) != len(ids):
                raise GenerationError(f"two replies in one pass share a request id ({len(ids)} replies, "
                                      f"{len(set(ids))} ids), so the repetition penalty can't match each reply to "
                                      "its scores")
            self.row_ids = ids
            self.histories = {r.state.request_id: sorted(set(r.state.initial_tokens) | set(r.state.generated_tokens))
                              for r in requests_with_new_token}
            return torch.zeros(len(ids), dtype=torch.int32)

        def __call__(self, scores, _tensor_arg):
            rows = int(scores.shape[0])
            if rows < len(self.row_ids):
                raise GenerationError(f"the repetition penalty was given {len(self.row_ids)} replies but only {rows} "
                                      "rows of scores, so some replies have no scores and it can't tell which reply "
                                      "is which")
            out = scores.float().clone()
            pairs = [(row, token) for row, rid in enumerate(self.row_ids) for token in self.histories[rid]]
            if not pairs:
                return out
            rows_index = torch.tensor([row for row, _ in pairs], device=out.device)
            cols = torch.tensor([token for _, token in pairs], device=out.device)
            picked = out[rows_index, cols]
            out[rows_index, cols] = torch.where(picked < 0, picked * self.penalty, picked / self.penalty)
            return out

    return HistoryPenalty()


def forced_stop(stop, end_id):
    """A continuous batching processor that ends a reply, by forcing `end_id` as its next token, once
    `stop.due(request id, reply tokens so far)` says so. It reads only the reply's own tokens, so the same run
    stops at the same token every time.
    """
    import torch
    from transformers.generation.continuous_batching.cb_logits_processors import ContinuousBatchingLogitsProcessor

    class ForcedStop(ContinuousBatchingLogitsProcessor):
        supported_kwargs: ClassVar[dict] = {}
        ignored_kwargs = ()

        def __init__(self):
            self.rows = []  # the rows of the current pass whose reply ends now

        def fill_defaults(self, int32_tensor):
            int32_tensor.zero_()

        def prepare_tensor_args(self, requests_with_new_token):
            self.rows = [row for row, r in enumerate(requests_with_new_token)
                         if stop.due(r.state.request_id, _reply_so_far(r.state))]
            return torch.zeros(len(requests_with_new_token), dtype=torch.int32)

        def __call__(self, scores, _tensor_arg):
            if not self.rows:
                return scores
            out = scores.float().clone()
            rows = torch.tensor(self.rows, device=out.device)
            out[rows] = float("-inf")
            out[rows, end_id] = 0.0
            return out

    return ForcedStop()


def _stopper(new_stop, config, log):
    """The stop processor for one run, or None when no stop was asked for or the run has no end token to force."""
    if new_stop is None:
        return None
    stop = new_stop()
    end_id = _end_id(config, stop.tok)
    if end_id is None:
        log("generation: replies run to their budget, because this model has no end token that decoding drops")
        return None
    return forced_stop(stop, end_id)


def _reply_so_far(state):
    """The tokens generated for a request. The library moves them into the prompt tokens when it resets a request
    to fit the cache, and records how many of those are the real prompt.
    """
    true_prompt = getattr(state, "_true_initial_tokens", 0)
    moved = list(state.initial_tokens[true_prompt:]) if true_prompt else []
    return moved + list(state.generated_tokens)


def _end_id(config, tok):
    """The end token to force: the lowest of the run's end tokens that decoding drops, or None when there is none."""
    ids = _as_ids(config.eos_token_id) & set(getattr(tok, "all_special_ids", ()) or ())
    return min(ids) if ids else None


def _add_processor(processors, processor):
    """Put one of our per reply processors into the library's list, after what it already holds."""
    processors.logits_processor.append(processor)
    processors.tensors_required += 1
    processors.do_processing = True
    processors._retrieve_processors_kwargs()  # noqa: SLF001  it is how the library re-reads its list


def _prepare(manager, penalty, stopper=None):
    """Put the per reply penalty and the loop stop in, and refuse any processor left that continuous batching can't
    apply per reply.
    """
    processors = manager.logit_processor
    added = [history_penalty(penalty)] if penalty is not None else []
    if stopper is not None:
        added.append(stopper)
    if added:
        processors.logits_processor.extend(added)
        processors.tensors_required += len(added)
        processors.do_processing = True
        processors._retrieve_processors_kwargs()  # noqa: SLF001  it is how the library re-reads its list
    from transformers.generation.continuous_batching.cb_logits_processors import ContinuousBatchingLogitsProcessor
    unsure = [type(p).__name__ for p in processors.logits_processor
              if not isinstance(p, ContinuousBatchingLogitsProcessor)
              and getattr(p, "supports_continuous_batching", None) is not True]
    if unsure:
        raise _NotStartedError(f"the model's generation settings use {', '.join(unsure)}, which continuous batching "
                          "can't be shown to apply to each reply")


class _TooBigError(Exception):
    """The cache didn't fit at this pass size: the library said so before any reply finished. A smaller pass may."""


def continuous(model, prompts, max_new_tokens, engine, *, on_progress=None, on_failure=None, clock=time.monotonic,
               stop_ids=(), loop_stop=True, new_stop=None, log=print):
    """`_continuous_once`, with smaller passes and fewer replies at once tried when the cache doesn't fit the card,
    from the last pass size
    that worked. A card with no pass size left that fits raises `_NoMemoryError`, which `replies` handles.
    """
    last = None
    for rung in range(engine.rung, len(BATCH_TOKEN_RUNGS)):
        try:
            result = _continuous_once(model, prompts, max_new_tokens, engine, BATCH_TOKEN_RUNGS[rung], rung=rung,
                                      on_progress=on_progress, on_failure=on_failure, clock=clock,
                                      stop_ids=stop_ids, loop_stop=loop_stop, new_stop=new_stop, log=log)
        except _TooBigError as exc:
            last = exc
            continue
        engine.rung = rung
        return result
    raise _NoMemoryError(f"the cache didn't fit the card at any pass size down to {BATCH_TOKEN_RUNGS[-1]} tokens "
                         f"({last})")


def _continuous_once(model, prompts, max_new_tokens, engine, batch_tokens, *, on_progress, on_failure, clock, rung=0,
                     stop_ids=(), loop_stop=True, new_stop=None, log=print):
    """The new tokens of each prompt's greedy reply, in the order given, by continuous batching.

    Hooks the caller has on the model's blocks stay on for every forward pass here, as they do for `generate`.

    `prompts` are token id lists, unpadded. `on_progress`, when given, is called as `(replies, seconds)` every
    `PROGRESS_EVERY` finished replies and at the end. Raises `_NotStartedError` when the manager can't start, and
    `GenerationError` when a reply fails, the generation thread dies, or no reply finishes for `STALL_SECONDS`.
    With `on_failure(index, reason)` given, a failed reply is reported to it instead, its slot is `None` in the
    result, and the other replies are kept.
    """
    import torch

    if not prompts:
        return []
    graphs, why_graphs = cuda_graph_decision(model)
    engine.cuda_graphs, engine.why_cuda_graphs = graphs, why_graphs
    manager = None
    try:
        _, budget = memory_percent(free_memory(next(model.parameters()).device))
        config, penalty = generation_config(model, max_new_tokens, stop_ids)
        # The library's own choice stands until it has failed to fit; after that the replies at once are sized to
        # the budget, and halved again at each smaller pass size.
        requests = None if rung == 0 else max(1, request_limit(model, prompts, max_new_tokens, budget) >> (rung - 1))
        engine.requests = requests
        batching = _batching_config(library_percent(budget), batch_tokens, graphs, requests)
        manager = model.init_continuous_batching(generation_config=config,
                                                 continuous_batching_config=batching,
                                                 workload_hints=_hints(prompts, max_new_tokens))
        eos = _as_ids(config.eos_token_id)
        stopper = None
        if loop_stop and eos and loopstop.applies(max_new_tokens):
            stopper = loopstop.continuous_stopper(eos)
        _prepare(manager, penalty, stopper)
        refusal = _stopper(new_stop, config, log)
        if refusal is not None:
            _add_processor(manager.logit_processor, refusal)
        manager.start()
    except Exception as exc:  # whatever stops the start, the caller falls back and logs it
        if manager is not None:
            _close(manager)
        if isinstance(exc, _NotStartedError):
            raise
        raise _NotStartedError(f"continuous batching could not start ({type(exc).__name__}: {exc})") from exc
    engine.kv_cache_bytes = budget
    try:
        ids = manager.add_requests(inputs=[list(p) for p in prompts], max_new_tokens=int(max_new_tokens))
        position = {rid: i for i, rid in enumerate(ids)}
        results = {}
        last = since = clock()
        pending = 0
        while len(results) < len(ids):
            result = manager.get_result(timeout=1)
            now = clock()
            if result is None or not result.is_finished():
                if not manager.is_running() and result is None:
                    raise GenerationError(f"the generation thread stopped with {len(ids) - len(results)} replies "
                                          "still to write")
                if now - last > STALL_SECONDS:
                    raise GenerationError(f"no reply finished for {STALL_SECONDS:.0f} seconds, so generation was "
                                          "stopped")
                continue
            if result.error is not None:
                if not results and any(w in str(result.error) for w in SIZING_WORDS):
                    raise _TooBigError(str(result.error))
                if OUTGREW_WORDS in str(result.error):
                    raise _NoMemoryError(f"a reply outgrew the cache this card has room for ({result.error})")
                if on_failure is None:
                    raise GenerationError(f"a reply failed: {result.error}")
                on_failure(position[result.request_id], str(result.error))
                results[result.request_id] = None
            else:
                results[result.request_id] = list(result.generated_tokens)
            last = now
            pending += 1
            if on_progress is not None and (pending == PROGRESS_EVERY or len(results) == len(ids)):
                on_progress(pending, now - since)
                pending, since = 0, now
    finally:
        _close(manager)
    torch.cuda.empty_cache()
    engine.succeeded = True
    if stopper is not None:
        for rid in stopper.stopped:
            if results.get(rid) is not None:
                results[rid] = loopstop.without_forced_end(results[rid], eos)
    return [results[i] for i in ids]


def _close(manager):
    """Stop the generation thread, waiting at most `STOP_SECONDS`, and free its cache, whatever state it is in."""
    try:
        manager.stop(block=True, timeout=STOP_SECONDS)
    finally:
        manager.destroy()


def replies(model, prompts, max_new_tokens, engine, padded, *, on_progress=None, on_failure=None, log=print,
            stop_ids=(), loop_stop=True, new_stop=None):
    """Each prompt's greedy reply tokens from `engine`. `prompts` thunks the token id lists, so the padded path,
    which encodes its own batches, never pays for them. `padded()` is the padded batch's own loop, run when the
    engine is padded or when continuous batching can't start (the engine then stays padded, logged once).
    `on_failure` is passed to `continuous`: a failed reply is reported there and its slot is None.
    `new_stop`, when given, makes one early stop per run (`earlystop.ReplyStop`) that ends replies on the continuous
    engine; the padded loop keeps its own stopping criterion.
    """
    if engine.continuous:
        try:
            return continuous(model, prompts(), max_new_tokens, engine, on_progress=on_progress,
                              on_failure=on_failure, stop_ids=stop_ids, loop_stop=loop_stop, new_stop=new_stop,
                              log=log)
        except _NoMemoryError as exc:
            if not engine.succeeded:
                engine.fall_back(str(exc), log)
            else:
                # Replies are already written on this engine, and throwing them away would lose the run. This
                # call alone goes to padded batches (the two engines gave 64 of 64 equal verdicts), is counted in
                # the record, and the next call tries continuous batching again.
                engine.memory_fallbacks += 1
                log(f"generation: padded batches for this call, because {exc}")
        except _NotStartedError as exc:
            engine.fall_back(str(exc), log)
    return padded()
