# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Padded batches sized to the card, longest prompts first, with the results in the order the prompts were given.

The sizes follow from the card's free memory at the start (rounded down to `FREE_STEP_BYTES`), the model's shape, the
prompt lengths and the peak memory PyTorch's allocator counted for each batch, never from timing. So the same card
with the same free memory and the same input gives the same sizes. Greedy replies can depend on the batch they were
written in, so the sizes are logged and returned for the result file.
"""
from __future__ import annotations

from dataclasses import dataclass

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


def run(lengths, max_new, generate, *, memory, cell=None, log=print, settings=None):
    """`(results, record)`: one result per prompt, in the order of `lengths`.

    `generate(positions)` writes the replies of those prompts in one padded batch and returns `(results, width)`,
    `width` being the token positions each row reached (padded prompt and new tokens). `memory` is a `CardMemory`, or
    None for fixed batches of `FIXED_BATCH`. An out of memory error halves the batch, writes the same prompts again
    and keeps later batches no bigger than that; at a batch of one it is raised.
    """
    settings = settings or Settings()
    order = longest_first(lengths)
    results = [None] * len(lengths)
    record = {"order": "longest first", "sizes": [], "oom_retries": 0}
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
