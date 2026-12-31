# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Padded batches sized to the card, longest prompts first, with the results in the order the prompts were given.

The sizes follow from the card's free memory at the start (rounded down to `FREE_STEP_BYTES`), the model's shape, the
prompt lengths and the peak memory PyTorch's allocator counted for each batch, never from timing. So the same card
with the same free memory and the same input gives the same sizes. Greedy replies can depend on the batch they were
written in, so the sizes are logged and recorded for the result file. A later run given that result (`read_replay`)
writes the same prompts in the same batches, and refuses rather than pick another size.
"""
from __future__ import annotations

import hashlib
import json
import weakref
from dataclasses import dataclass, field

from . import greedy
from .resources import _is_oom

#: The share of the card's total memory left unused, and the least it may be in bytes.
MARGIN_SHARE = 0.10
MARGIN_FLOOR_BYTES = 2**30
#: The fewest and the most replies a batch may hold.
MIN_BATCH = 1
MAX_BATCH = 256
#: Free memory is rounded down to this, so a small difference between two runs gives the same sizes.
FREE_STEP_BYTES = 512 * 2**20
#: A batch is at most this many times the one before it.
MAX_GROWTH = 2
#: The size where the card's memory can't be read: a processor, a Mac, or a model spread over several devices.
FIXED_BATCH = 16
#: The first size's guess of a batch's peak memory, as a multiple of its key and value cache alone.
ACTIVATION_FACTOR = 2
#: The one order batches are filled in, as a record names it.
ORDER = "longest first"
#: The limits a result file is read within: its size, the batched passes it records and the batches of each.
MAX_RESULT_BYTES = 64 * 2**20
MAX_RECORDED_PASSES = 1000
MAX_RECORDED_BATCHES = 1_000_000


class ReplayError(SystemExit):
    """A recorded run can't be repeated exactly, so the command ends here with the reason."""


@dataclass
class BatchLog:
    """The batched passes a model has made in this run, and the recorded ones still to be repeated (or None)."""

    replay: list | None = None
    passes: list = field(default_factory=list)

    def take(self):
        if self.replay is None:
            return None
        if len(self.passes) >= len(self.replay):
            raise ReplayError(f"the record holds {len(self.replay)} batched passes and this run needs another, so it "
                              "is not the same run. Run it without --replay-batches")
        return self.replay[len(self.passes)]


_LOGS = weakref.WeakKeyDictionary()


def start(model, replay=None):
    """A fresh `BatchLog` for one run on `model`, repeating `replay` when it is given."""
    book = BatchLog(replay)
    try:
        _LOGS[model] = book
    except TypeError:
        if replay is not None:
            raise ReplayError("this model can't be followed between calls, so its batches can't be replayed") from None
    return book


def _log_of(model):
    try:
        return _LOGS.get(model) or start(model)
    except TypeError:
        return BatchLog()


def records(model):
    """What each auto sized pass on `model` did since `start`, in order; empty when none was auto sized."""
    return list(_log_of(model).passes)


def finish(model):
    """Refuse a replay that didn't use every recorded pass."""
    book = _log_of(model)
    if book.replay is not None and len(book.passes) != len(book.replay):
        raise ReplayError(f"the record holds {len(book.replay)} batched passes and this run made "
                          f"{len(book.passes)}, so it is not the same run, and its result is not written")


def refuse_continuous(model, generation, log=print):
    """Refuse a replay on a model whose replies would be written by continuous batching, which has no sizes."""
    if greedy.engine_for(model, generation, log).continuous:
        raise ReplayError("this run would write its replies by continuous batching, which has no batch sizes to "
                          "repeat. Run it without --replay-batches, or on the card and software of the recorded run")


def _whole(value, least):
    return type(value) is int and value >= least


def _checked_pass(entry):
    if not isinstance(entry, dict) or entry.get("order") != ORDER:
        return False
    sizes, digest = entry.get("sizes"), entry.get("input_digest")
    return (isinstance(sizes, list) and len(sizes) <= MAX_RECORDED_BATCHES and all(_whole(s, 1) for s in sizes)
            and isinstance(digest, str) and len(digest) == 64)


def read_replay(path, behaviour=None):
    """The recorded passes in the result file at `path`, from its `generation` block (of `behaviour`, in a set of
    several). Raises `ReplayError` with the reason when the file can't be repeated.
    """
    try:
        with open(path, "rb") as f:
            raw = f.read(MAX_RESULT_BYTES + 1)
        if len(raw) > MAX_RESULT_BYTES:
            raise ReplayError(f"--replay-batches {path} is over {MAX_RESULT_BYTES // 2**20} MiB, too large to be a "
                              "result file")
        document = json.loads(raw)
    except (OSError, ValueError, RecursionError) as e:
        raise ReplayError(f"--replay-batches {path} can't be read as a result file ({type(e).__name__}: {e})") from e
    if isinstance(document, dict) and isinstance(document.get("behaviours"), dict):
        if behaviour not in document["behaviours"]:
            raise ReplayError(f"--replay-batches {path} holds several behaviours "
                              f"({', '.join(sorted(document['behaviours']))}). Name one of them with --behaviour")
        document = document["behaviours"][behaviour]
    generation = document.get("generation") if isinstance(document, dict) else None
    passes = generation.get("padded_batching") if isinstance(generation, dict) else None
    if passes is None:
        raise ReplayError(f"--replay-batches {path} records no auto sized batches. A run with a fixed --batch repeats "
                          "by passing the same --batch")
    if not isinstance(passes, list) or not 0 < len(passes) <= MAX_RECORDED_PASSES \
            or not all(_checked_pass(p) for p in passes):
        raise ReplayError(f"--replay-batches {path} has a batch record that is damaged, so nothing can be repeated")
    return passes


def input_digest(inputs, max_new):
    """What a record is tied to: the prompts' tokens, in the order given, and the reply budget."""
    body = json.dumps([int(max_new), inputs], separators=(",", ":"), default=lambda ids: ids.tolist())
    return hashlib.sha256(body.encode()).hexdigest()


def run_for(model, inputs, max_new, generate, *, log=print):
    """`run` for a model and its prompts' token ids: sized to its card or replayed, and recorded in its log."""
    book = _log_of(model)
    replay = book.take()
    memory = None if replay is not None else card_of(model)
    results, record = run(
        [len(ids) for ids in inputs], max_new, generate, memory=memory,
        cell=None if memory is None else cell_bytes(model), log=log, replay=replay,
        digest=input_digest(inputs, max_new))
    book.passes.append(record)
    return results


@dataclass(frozen=True)
class Settings:
    margin_share: float = MARGIN_SHARE
    margin_floor_bytes: int = MARGIN_FLOOR_BYTES
    min_batch: int = MIN_BATCH
    max_batch: int = MAX_BATCH
    free_step_bytes: int = FREE_STEP_BYTES

    def margin(self, total):
        return max(int(total * self.margin_share), self.margin_floor_bytes)

    def clamp(self, size, ceiling):
        return max(self.min_batch, min(int(size), ceiling))


class CardMemory:
    """What one CUDA card says about its memory. `used` is the peak since `start`, above what was held then."""

    def __init__(self, device):
        self.device = device
        self._base = 0

    def free_total(self):
        import torch

        self.release()
        return torch.cuda.mem_get_info(self.device)

    def start(self):
        import torch

        torch.cuda.reset_peak_memory_stats(self.device)
        self._base = torch.cuda.memory_allocated(self.device)

    def used(self):
        import torch

        return max(torch.cuda.max_memory_allocated(self.device) - self._base, 0)

    def release(self):
        import gc

        import torch

        gc.collect()
        torch.cuda.empty_cache()


def longest_first(lengths):
    """The positions of `lengths`, longest first, ties in their given order."""
    return sorted(range(len(lengths)), key=lambda i: -lengths[i])


def card_of(model):
    """The `CardMemory` to size batches against, or None when the model is not on exactly one CUDA card."""
    if greedy._device_type(model) != "cuda":  # noqa: SLF001  the engine's own reading of where the model is
        return None
    if len(set((getattr(model, "hf_device_map", None) or {}).values())) > 1:
        return None
    return CardMemory(next(model.parameters()).device)


def cell_bytes(model):
    """A guess of the bytes one token position of one reply takes, or None when the model declares too little."""
    config = greedy._text_config(model)  # noqa: SLF001
    heads = getattr(config, "num_attention_heads", None)
    layers = getattr(config, "num_hidden_layers", None)
    hidden = getattr(config, "hidden_size", None)
    if not heads or not layers or not hidden:
        return None
    head = max(greedy._head_sizes(model), default=None) or hidden // heads  # noqa: SLF001
    key_value_heads = getattr(config, "num_key_value_heads", None) or heads
    size = next(model.parameters()).element_size()
    return ACTIVATION_FACTOR * 2 * layers * key_value_heads * head * size


def _repeat(order, generate, replay, digest, log):
    """`run` with the recorded sizes and nothing chosen here."""
    sizes = list(replay["sizes"])
    if replay["input_digest"] != digest or sum(sizes) != len(order):
        raise ReplayError("these are not the prompts and reply budget the batches were recorded for, so the replies "
                          "can't be repeated. Give the same set, --n, --skip and --max-new, and a model with the "
                          "same tokenizer")
    log(f"generation: padded batches replayed from a record, {len(sizes)} of them")
    results = [None] * len(order)
    at = 0
    for size in sizes:
        positions = order[at:at + size]
        out_of_memory = False
        try:
            written, _ = generate(positions)
        except Exception as exc:
            if not _is_oom(exc):
                raise
            out_of_memory = True
        if out_of_memory:
            raise ReplayError(f"the card can't fit the recorded batch of {size} (from reply {at + 1} of {len(order)}). "
                              "Another size would change the replies, so this run stops. Free memory on the card, or "
                              "run without --replay-batches")
        for position, result in zip(positions, written, strict=True):
            results[position] = result
        at += size
    return results, {**replay, "sizes": sizes, "oom_retries": 0, "replayed": True}


def run(lengths, max_new, generate, *, memory, cell=None, log=print, settings=None, replay=None, digest=None):
    """`(results, record)`: one result per prompt, in the order of `lengths`.

    `generate(positions)` writes the replies of those prompts in one padded batch and returns `(results, width)`,
    `width` being the token positions each row reached (padded prompt and new tokens). `memory` is a `CardMemory`, or
    None for fixed batches of `FIXED_BATCH`. An out of memory error halves the batch, writes the same prompts again
    and keeps later batches no bigger than that; at a batch of one it is raised.

    `replay` is a recorded pass: its sizes are used as they are, `memory` is not read, and a different input or a
    batch the card can't fit raises `ReplayError`. `digest` names the input, for the record.
    """
    if replay is not None:
        return _repeat(longest_first(lengths), generate, replay, digest, log)
    settings = settings or Settings()
    order = longest_first(lengths)
    results = [None] * len(lengths)
    record = {"order": ORDER, "sizes": [], "oom_retries": 0, "input_digest": digest}
    if not order:
        return results, record

    def width(at):
        return lengths[order[at]] + max_new

    ceiling = settings.max_batch
    free = budget = margin = 0
    if memory is None:
        size = FIXED_BATCH
        log(f"generation: padded batches of {size}, because there is no single CUDA card to size them against")
    else:
        free, total = memory.free_total()
        free -= free % settings.free_step_bytes
        margin = settings.margin(total)
        budget = max(free - margin, 0)
        record.update(free_bytes=free, margin_bytes=margin)
        size = settings.clamp(budget // (cell * width(0)) if cell else FIXED_BATCH, ceiling)
        log(f"generation: padded batch starts at {size}, from {free / 2**30:.1f} GiB free less a margin of "
            f"{margin / 2**30:.1f} GiB")

    at = 0
    while at < len(order):
        positions = order[at:at + size]
        if memory is not None:
            memory.start()
        out_of_memory = None
        try:
            written, reached = generate(positions)
        except Exception as exc:
            if not _is_oom(exc) or len(positions) <= 1:
                raise
            out_of_memory = str(exc).split("\n")[0]
        if out_of_memory is not None:
            # Outside the except block, where the traceback no longer holds the failed batch's tensors.
            if memory is not None:
                memory.release()
            size = ceiling = max(settings.min_batch, len(positions) // 2)
            record["oom_retries"] += 1
            log(f"generation: padded batch of {len(positions)} ran out of memory, halved to {size} and written again "
                f"from reply {at + 1} of {len(order)} ({out_of_memory})")
            continue
        for position, result in zip(positions, written, strict=True):
            results[position] = result
        record["sizes"].append(len(positions))
        at += len(positions)
        if memory is None or at >= len(order):
            continue
        used = memory.used()
        if used <= 0:
            continue
        headroom = free - used
        fit = budget // max(int(used / (len(positions) * reached) * width(at)), 1)
        if headroom < margin:
            wanted, why = min(fit, len(positions) - 1), "it left less than the margin"
        else:
            wanted, why = min(fit, size * MAX_GROWTH), "it left room"
        wanted = settings.clamp(wanted, ceiling)
        if wanted != size:
            log(f"generation: padded batch {size} to {wanted}, because a batch of {len(positions)} peaked at "
                f"{used / 2**30:.2f} GiB and {why} (headroom {headroom / 2**30:.2f} GiB)")
            size = wanted
    return results, record
