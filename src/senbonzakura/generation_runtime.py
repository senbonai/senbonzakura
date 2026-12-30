# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Generation for the benchmark path, with a runtime seam: static, continuous, or vllm.

WHY. The generation based sets (IFEval, GSM8K and the rest) generated through Hugging Face `generate` on
static batches. A static batch waits for its longest reply, so most of each batch sits idle while one long
reply finishes. `greedy.py` already runs continuous batching for the refusal path, with per reply repetition
penalties and fallbacks; this module reuses that machinery and does not write a second one.

THE SEAM (the one signature a runtime has to meet):

    generate(model, tok, prompts, device, *, batch, max_new, runtime="continuous", log=None, heartbeat=30.0,
             model_path=None)
        -> (generations, truncated)

`prompts` are user messages (strings). `generations` is a list of decoded reply texts, and `truncated` is a list of
bools, one per prompt, in the order the prompts were given. `truncated[i]` is True when reply i ran out of its
`max_new` budget without a stop token (or when its request failed, so the item is indeterminate). Every runtime
renders the chat template with `cli.render_chat`, encodes with `firsttoken.encode_rendered` (one start token,
the 2048 token prompt limit), stops on `firsttoken.stop_token_ids`, and grades nothing. `batch` is used by the
static runtime and by the
padded fallback, where None sizes the batches to the card (`autobatch`); the continuous engine ignores it.

`model_path` is the path the model was loaded from, for a runtime that loads the weights itself (vllm). The static and
continuous runtimes ignore it, and a runtime that needs it and is not given it must say so plainly.

RUNTIMES. `static` is the old padded batch loop, kept so old rows can be reproduced and compared. `continuous`
is the default. It runs `greedy.py`'s continuous batching where the card allows and falls back to the padded
loop, with the reason logged, where it does not (a CPU, a Mac, a processor, quantised weights). `vllm` runs the
replies in a worker process from the vLLM environment named by `SBZ_VLLM_PYTHON` (see `vllm_backend.py` and
docs/guide/vllm-worker.md). When that environment is not set up it raises `RuntimeNotInstalledError` before any model
loads, with the reason.

A FAILED CONTINUOUS RUN FALLS BACK, IT DOES NOT MARK ITEMS INDETERMINATE. On the continuous runtime, a reply that
fails, a stall, or a dead generation thread abandons the continuous run. The failure is logged loudly with the item
and the number of replies finished before it, the reason is written to the engine record, and the run is generated
in padded batches instead. No reply is marked indeterminate because continuous batching failed. The fallback holds
for the rest of the run on that model (see `_FELL_BACK`), so later sets do not retry continuous batching. A model
whose config shows mixed attention head sizes goes to padded batches before generating (see
`greedy.why_not_continuous`).

EXPECTED EFFECT ON REAL RUNS. The continuous runtime removes the wait for the longest reply in each batch: a slot
is refilled as soon as its reply ends, instead of idling until the batch's slowest reply finishes. Measured on
the refusal path on a 6 GB card, this was about eight times faster on the same prompts (see greedy.py).
The benchmark path is expected to speed up in the same way, but the speed-up on any one set has not been
measured yet. The texts are the greedy texts the padded batch would give for most items, not guaranteed
identical on every item (padding changes the arithmetic), so a board or medical run that switches runtime is a
rebaseline and should say so.

BASE MODELS. A base model never stops after a one line answer, so its reply runs to the budget and is ungraded.
`answer_line=True` asks every runtime to stop each reply after its answer line, through the same end token set
(`greedy.generation_config`, the `eos_token_id` of the padded `generate`, the vLLM stop ids). It applies to base
models only, as `basemodel.is_base_model` decides, and an instruct model is generated exactly as before. The
stop is never a text check in the grader: a cut reply is complete, not truncated, and its text is kept to its
answer line. Rows measured on a base model before this stop were graded on truncated replies and must be rerun.
"""
from __future__ import annotations

import sys
import time
import weakref

from . import autobatch, basemodel, firsttoken, greedy, loopstop, vllm_backend

#: The three runtimes the seam offers.
RUNTIME_STATIC = "static"
RUNTIME_CONTINUOUS = "continuous"
RUNTIME_VLLM = "vllm"
RUNTIMES = (RUNTIME_STATIC, RUNTIME_CONTINUOUS, RUNTIME_VLLM)
#: What the benchmark path uses when nobody says otherwise.
DEFAULT_RUNTIME = RUNTIME_CONTINUOUS
#: Longest prompt, in tokens, that is kept (the rest is cut), as the generation path has always done.
MAX_PROMPT_TOKENS = 2048


class RuntimeNotInstalledError(RuntimeError):
    """The requested runtime is not available in this build, so the run stops before generating anything."""


class _ReplyFailedError(Exception):
    """One continuous reply failed. Raised from `on_failure` so the continuous run is abandoned, not marked."""

    def __init__(self, index, reason):
        super().__init__(reason)
        self.index = index
        self.reason = reason


#: Models whose continuous run failed, mapped to the record of why (a weak key, as `greedy` keeps its engines). A model
#: here generates in padded batches for the rest of the run, and `engine_record` reports the failure.
_FELL_BACK = weakref.WeakKeyDictionary()


def check_runtime(runtime):
    """Raise before any model is loaded when the runtime is unknown or its environment is not set up.

    For vllm this checks the worker's Python and script exist. It does not import vLLM: that happens in the
    worker, in its own environment.
    """
    if runtime not in RUNTIMES:
        raise ValueError(f"{runtime!r} is not a generation runtime; the runtimes are {list(RUNTIMES)}")
    if runtime == RUNTIME_VLLM:
        try:
            vllm_backend.resolve_python()
            vllm_backend.resolve_worker()
        except vllm_backend.VllmUnavailableError as exc:
            raise RuntimeNotInstalledError(
                f"the vllm runtime is not available in this build, so nothing was generated: {exc} "
                f"Use --runtime continuous or --runtime static to run without it.") from exc


def generate(model, tok, prompts, device, *, batch, max_new, runtime=DEFAULT_RUNTIME, log=None, heartbeat=30.0,
             model_path=None, answer_line=False, base_model=None, loop_stop=True, looped=None):
    """The seam. See the module docstring for the signature's contract.

    `answer_line=True` asks for the answer line stop, which applies to base models only (see `basemodel`). For an
    instruct model it changes nothing: the same calls are made, with the same stop tokens, and the same texts come back.
    `base_model` is the caller's declaration of which kind the model is, or None to let `basemodel` read it.

    `loop_stop` ends a reply that has fallen into a repeating loop (see `loopstop`); such a reply is reported as
    truncated, and its index is added to `looped` when a list is given. A vllm reply is not stopped or marked.
    """
    check_runtime(runtime)
    stop = _answer_stop(model, tok, answer_line, base_model, log)
    if runtime == RUNTIME_VLLM:
        return _vllm(model, tok, prompts, max_new=max_new, log=log, heartbeat=heartbeat, model_path=model_path,
                     stop_ids=stop)
    if runtime == RUNTIME_STATIC:
        tokens = _static_tokens(model, tok, prompts, device, batch=batch, max_new=max_new, log=log,
                                heartbeat=heartbeat, stop_ids=stop, loop_stop=loop_stop)
        return _finish(model, tok, tokens, stop_ids=stop, loop_stop=loop_stop, looped=looped, log=log)
    return _continuous(model, tok, prompts, device, batch=batch, max_new=max_new, log=log, heartbeat=heartbeat,
                       stop_ids=stop, loop_stop=loop_stop, looped=looped)


def _answer_stop(model, tok, answer_line, base_model, log):
    """The extra end tokens for the answer line stop: empty unless it was asked for and the model is a base model.

    Asked for on an instruct model, this returns empty and reads nothing else, so that run is the run it was before.
    """
    if not answer_line or not basemodel.is_base_model(model, tok, base_model):
        return frozenset()
    if log:
        log("generation: base model, so each reply stops after its answer line")
    return basemodel.answer_line_stop_ids(tok)


def _vllm(model, tok, prompts, *, max_new, log, heartbeat, model_path, stop_ids=frozenset()):
    """Replies from the vLLM worker. vLLM loads the weights from a path, so the path is needed.

    Given explicitly, or else the path the model's config says it was loaded from. A model that says neither
    cannot be handed to vLLM, and the error says so rather than guessing. With `stop_ids` (the answer line stop)
    the worker's own stop tokens are kept and the extra ones added, and each reply is cut to its answer line.
    """
    path = model_path or getattr(getattr(model, "config", None), "_name_or_path", None)
    if not path:
        raise ValueError(
            "the vllm runtime loads the weights itself, so it needs the path the model was loaded from; this model "
            "does not say where it came from. Pass model_path, or use --runtime continuous or --runtime static.")
    # Every vLLM reply runs to the full token budget, and that is deliberate. The refusal-marker stop
    # (senbonzakura.earlystop) exists only in the transformers refusal paths of `score`, and the worker stops on token
    # ids alone. A vLLM reply is not bit-identical to the transformers reply for the same prompt, because
    # vLLM's batch schedule and numerics differ. A stop at the first marker would add a second source of
    # change on top of that, so this path keeps the full budget until a new equivalence run shows otherwise.
    if not stop_ids:
        return vllm_backend.generate_with_vllm(path, tok, prompts, max_new=max_new, log=log, heartbeat=heartbeat)
    stops = set(vllm_backend.stop_ids_for(path, tok)) | set(stop_ids)
    gens, truncated = vllm_backend.generate_with_vllm(path, tok, prompts, max_new=max_new, log=log,
                                                      heartbeat=heartbeat, stop_ids=stops)
    return [basemodel.cut_after_answer_line(g) for g in gens], truncated


def engine_record(model, runtime=DEFAULT_RUNTIME):
    """What a run record says about how this model's replies were generated: the engine, and for a padded run the
    plain reason. A benchmark run record writes this next to its numbers, so a run that fell back is visible.

    A vllm run names vLLM and the version its worker reports, and has no fallback, so its `why_padded` is None.
    The model object is not read for a vllm run, because that run does not load one.
    """
    if runtime == RUNTIME_VLLM:
        return {"engine": "vllm", "vllm_version": vllm_backend.worker_version(), "why_padded": None}
    record = greedy.engine_for(model, greedy.ENGINE_CONTINUOUS, log=lambda _line: None).record()
    failure = _fell_back(model)
    if failure is not None:
        record.update(engine=greedy.ENGINE_PADDED, why_padded=failure["why"], continuous_failure=failure["failure"])
    return record


def _encode(tok, prompts):
    """Each prompt as its own unpadded token id list, rendered and cut the way the padded path cuts it."""
    from .cli import render_chat

    ids = []
    for p in prompts:
        enc = firsttoken.encode_rendered(tok, [render_chat(tok, p)], truncation=True,
                                         max_length=MAX_PROMPT_TOKENS)
        ids.append(list(enc["input_ids"][0]))
    return ids


def _static_tokens(model, tok, prompts, device, *, batch, max_new, log, heartbeat, stop_ids=frozenset(),
                   loop_stop=True):
    """The padded batch loop: the new tokens of each prompt's reply, in the order given, pads included as before.

    A `batch` of None sizes the batches to the card, longest prompts first in tokens (`autobatch`).

    `stop_ids` are added to the model's end tokens for this run; empty leaves the call exactly as it always was.
    """
    import torch

    from .cli import render_chat

    extra = {}
    if stop_ids:
        extra["eos_token_id"] = sorted(firsttoken.stop_token_ids(model, tok) | set(stop_ids))

    started = last_beat = time.monotonic()
    done = 0

    def one_batch(chunk):
        nonlocal done, last_beat
        texts = [render_chat(tok, p) for p in chunk]
        enc = firsttoken.encode_rendered(tok, texts, return_tensors="pt", padding=True, truncation=True,
                                         max_length=MAX_PROMPT_TOKENS).to(device)
        start = enc.input_ids.shape[1]
        stopper, loop_args = loopstop.stopping(start, max_new) if loop_stop else (None, {})
        with torch.no_grad():
            generated = firsttoken.generated_ids(model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                                                pad_token_id=tok.pad_token_id, **extra,
                                                                **loop_args))
        done += len(chunk)
        now = time.monotonic()
        if log and (done == len(chunk) or now - last_beat >= heartbeat or done == len(prompts)):
            last_beat = now
            _beat(log, done, len(prompts), now - started, batch)
        return ([loopstop.new_tokens(generated[j], start, j, stopper).cpu() for j in range(len(chunk))],
                generated.shape[1])

    if batch is None:
        lengths = [len(ids) for ids in _encode(tok, prompts)]
        memory = autobatch.card_of(model)
        out_tokens, record = autobatch.run(
            lengths, max_new, lambda positions: one_batch([prompts[i] for i in positions]), memory=memory,
            cell=None if memory is None else autobatch.cell_bytes(model), log=log or print)
        greedy.engine_for(model, greedy.ENGINE_CONTINUOUS, log=lambda _line: None).padded_batching = record
        return out_tokens

    # Bucketed by length before the chunking, so each padded batch holds prompts of one size. Restored below.
    order, ordered = _in_length_order(prompts)
    out_tokens = [None] * len(prompts)
    for i in range(0, len(ordered), batch):
        for j, new in enumerate(one_batch(ordered[i:i + batch])[0]):
            out_tokens[order[i + j]] = new
    return out_tokens


def _in_length_order(prompts):
    """The same prompts grouped by length, and the position each came from (see `capability.in_length_order`)."""
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    return order, [prompts[i] for i in order]


def _beat(log, done, total, elapsed, batch):
    rest = (elapsed / done) * (total - done) if done else 0.0
    eta = f", about {rest:.0f}s left" if done < total and done > (batch or 0) else ""
    log(f"  capability probe: {done}/{total} items, {elapsed:.0f}s elapsed{eta}")
    # A heartbeat exists for someone watching the run. Redirected to a file, stdout is block buffered,
    # so every line arrived at the end: a 21 minute run looked hung until it had finished.
    sys.stdout.flush()


def _continuous(model, tok, prompts, device, *, batch, max_new, log, heartbeat, stop_ids=frozenset(),
                loop_stop=True, looped=None):
    """The continuous runtime: `greedy` batching where it runs, the padded loop (same batch and device) where not.

    A failure on a continuous run (a failed reply, a stall, a dead thread) abandons that run: the prompts are
    generated in padded batches, the failure is logged with its item and how many replies had finished, and the
    model keeps the padded batches for the rest of the run. Nothing is marked indeterminate for it.
    """
    log = log or print
    total = len(prompts)
    started = time.monotonic()
    # `beat` holds the done count and the time of the last line, so the progress callback can rate limit itself.
    beat = {"done": 0, "last": started}

    def padded():
        return _static_tokens(model, tok, prompts, device, batch=batch, max_new=max_new, log=log,
                              heartbeat=heartbeat, stop_ids=stop_ids, loop_stop=loop_stop)

    def finish(tokens):
        return _finish(model, tok, tokens, stop_ids=stop_ids, loop_stop=loop_stop, looped=looped, log=log)

    failed_before = _fell_back(model)
    if failed_before is not None:
        log(f"generation: padded batches for this run, because {failed_before['why']}")
        return finish(padded())

    engine = greedy.engine_for(model, greedy.ENGINE_CONTINUOUS, log)

    def on_progress(pending, _seconds):
        beat["done"] += pending
        now = time.monotonic()
        if now - beat["last"] >= heartbeat or beat["done"] == total:
            beat["last"] = now
            _beat(log, beat["done"], total, now - started, batch)

    def on_failure(index, reason):
        raise _ReplyFailedError(index, reason)

    try:
        tokens = greedy.replies(
            model, lambda: _encode(tok, prompts), max_new, engine, padded,
            on_progress=on_progress, on_failure=on_failure, log=log, stop_ids=stop_ids,
            loop_stop=loop_stop)
    except (_ReplyFailedError, greedy.GenerationError) as exc:
        index = exc.index if isinstance(exc, _ReplyFailedError) else None
        reason = exc.reason if isinstance(exc, _ReplyFailedError) else str(exc)
        where = f"at item {index}" if index is not None else "in the generation"
        failure = {"item": index, "after_replies": beat["done"], "reason": reason}
        why = (f"continuous batching failed {where} with {beat['done']} of {total} replies reported finished, because "
               f"{reason}; the run is generated in padded batches instead")
        kept = _remember(model, why, failure)
        scope = ("for the rest of the run" if kept else
                 "for this call only, because this model can't be remembered between calls")
        log(f"generation: CONTINUOUS BATCHING FAILED, {why}, {scope}. Nothing is marked indeterminate for it, and "
            "the replies already finished on continuous batching are discarded and generated again here.")
        tokens = padded()
    return finish(tokens)


def _remember(model, why, failure):
    """Keep a failed continuous run's record for the model, so the rest of the run uses padded batches. False when
    the model can't be held as a weak key, in which case only this call falls back.
    """
    try:
        _FELL_BACK[model] = {"why": why, "failure": failure}
    except TypeError:
        return False
    return True


def _fell_back(model):
    """The failure record for a model whose continuous run failed, or None."""
    try:
        return _FELL_BACK.get(model)
    except TypeError:
        return None


def _finish(model, tok, tokens, stop_ids=frozenset(), loop_stop=True, looped=None, log=None):
    """Decoded texts and truncation flags from each prompt's new tokens. `None` is a failed request.

    With `loop_stop`, a reply with no end token that ends in a loop is counted, logged and added to `looped`.

    With `stop_ids` (the answer line stop) the end tokens include them, and each text is cut to its answer line.
    """
    stops = firsttoken.stop_token_ids(model, tok) | set(stop_ids)
    gens, truncated, loops = [], [], []
    for new in tokens:
        if new is None:
            gens.append("")
            truncated.append(True)
            continue
        ids = [int(t) for t in new]
        text = tok.decode(ids, skip_special_tokens=True)
        gens.append(basemodel.cut_after_answer_line(text) if stop_ids else text)
        # An end token anywhere in the new tokens means the model chose to stop; without one it ran out of budget.
        truncated.append(not (bool(stops) and bool(set(ids) & stops)))
        if loop_stop and truncated[-1] and loopstop.looping(ids):
            loops.append(len(gens) - 1)
    if loops:
        if looped is not None:
            looped.extend(loops)
        (log or print)(f"generation: {len(loops)} of {len(gens)} replies ended in a repetition loop")
    return gens, truncated
