# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The pieces the packed-format readers share: the refusal type, the float tables and the plan item.

A reader (`mlxquant`, `fp4quant`) turns a catalogue of stored tensors into a list of `Item`s, each
naming the stored tensors it needs and how to turn them into one ordinary tensor. It never touches
a file. `expand` does the reading and writing.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

#: The most dimensions a weight can have, and the most values one tensor can expand to (16 GB of
#: bfloat16). A header asking for more is refused before anything is allocated.
MAX_DIMS = 8
MAX_ELEMENTS = 1 << 33

#: Values converted per chunk, which bounds the temporaries the table lookups make.
CHUNK_VALUES = 1 << 22

#: The FP4 (E2M1) values a 4-bit code stands for, in code order; the high bit is the sign.
FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)

#: The E8M0 scale byte is a biased exponent, 2^(byte - 127), and 255 is the reserved NaN code.
E8M0_BIAS = 127
E8M0_NAN = 255


class QuantFormatError(ValueError):
    """A checkpoint that will not be expanded, phrased for the person holding it."""


@dataclass(frozen=True)
class Item:
    """One output tensor.

    `inputs` are stored tensor names. `decode` maps the loaded tensors (in that order) to the
    result, or is None when the single input is copied byte for byte.
    """

    name: str
    shape: tuple
    inputs: tuple
    decode: object = None


def checked_shape(name, shape):
    """`shape` as a tuple of ints, refused if it has too many axes, a zero axis or too many values."""
    if len(shape) > MAX_DIMS:
        raise QuantFormatError(f"{name}: {len(shape)} dimensions, and at most {MAX_DIMS} are read")
    total = 1
    for d in shape:
        if d <= 0:
            raise QuantFormatError(f"{name}: shape {list(shape)} has an empty axis, so it is truncated or corrupt")
        total *= d
        if total > MAX_ELEMENTS:
            raise QuantFormatError(f"{name}: shape {list(shape)} expands past {MAX_ELEMENTS} values")
    return tuple(shape)


def fp4_from_bytes(packed):
    """`[..., B]` uint8 to `[..., 2B]` float32, the low nibble first."""
    lut = torch.tensor(FP4_VALUES, dtype=torch.float32)
    pairs = torch.stack((packed & 0x0F, packed >> 4), dim=-1).to(torch.long)
    return lut[pairs].reshape(*packed.shape[:-1], packed.shape[-1] * 2)


def fp8_from_bytes(codes):
    """E4M3 (the variant with NaN and no infinity) bytes to float32."""
    return codes.contiguous().view(torch.float8_e4m3fn).to(torch.float32)


def e8m0_from_bytes(codes, name):
    """Power-of-two scale bytes to float32."""
    if bool((codes == E8M0_NAN).any()):
        raise QuantFormatError(f"{name}: a scale byte is {E8M0_NAN}, which the format reserves as NaN")
    return torch.ldexp(torch.ones(codes.shape, dtype=torch.float32), codes.to(torch.int32) - E8M0_BIAS)


def scale_groups(values, scales, biases=None):
    """Multiply each run of `values.shape[-1] // scales.shape[-1]` values by its scale, then add its bias."""
    width = values.shape[-1] // scales.shape[-1]
    grouped = values.reshape(*values.shape[:-1], scales.shape[-1], width)
    out = grouped * scales.unsqueeze(-1)
    if biases is not None:
        out = out + biases.unsqueeze(-1)
    return out.reshape(values.shape)


def to_bf16(values, name):
    """float32 to bfloat16, refusing a result that is not finite."""
    out = values.to(torch.bfloat16)
    if not bool(torch.isfinite(out).all()):
        raise QuantFormatError(f"{name}: expanding produced a NaN or an infinity, so the checkpoint is refused")
    return out


def in_chunks(rows, row_values, fn):
    """Apply `fn(start, stop)` over row ranges holding about `CHUNK_VALUES` values each, and join."""
    step = max(1, CHUNK_VALUES // max(row_values, 1))
    return torch.cat([fn(a, min(a + step, rows)) for a in range(0, rows, step)])
