# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Read MLX packed quantised weights.

An MLX quantised module stores `<module>.weight` as uint32 words, `<module>.scales` with one entry
per group along the last axis and, in the affine mode, `<module>.biases` beside them. The bit
layout follows MLX's own kernels (`mlx/backend/cpu/quantized.cpp` and `quantize` in
`mlx/ops.cpp`, MIT licence, Apple Inc.):

* affine: `bits` wide unsigned values packed least significant bit first, value = scale*q + bias;
* mxfp4 and nvfp4: two FP4 values per byte, low nibble first, scaled by an E8M0 or E4M3 byte;
* mxfp8: one E4M3 value per byte, scaled by an E8M0 byte per 32.

An nvfp4 layer may also hold one scale per tensor: `global_scale` (MLX's own encoding, divided
by 448*6) or `weight_scale_2` (kept from the NVIDIA checkpoint it was converted from, a plain
multiplier).
"""
from __future__ import annotations

import torch

from .quantcommon import (
    Item,
    QuantFormatError,
    checked_shape,
    e8m0_from_bytes,
    fp4_from_bytes,
    fp8_from_bytes,
    in_chunks,
    scale_groups,
    to_bf16,
)

AFFINE_BITS = (1, 2, 3, 4, 5, 6, 8)
MODES = ("affine", "mxfp4", "mxfp8", "nvfp4")

#: (mode): (bits, group size), fixed by MLX for the float modes.
FLOAT_MODES = {"nvfp4": (4, 16), "mxfp4": (4, 32), "mxfp8": (8, 32)}

#: MLX's own nvfp4 `global_scale` is stored against this constant (FP8 E4M3 max times FP4 max).
NVFP4_GLOBAL_DIVISOR = 448.0 * 6.0

_SCALE_TENSORS = (".scales", ".biases", ".global_scale", ".weight_scale_2")
_FLOAT_DTYPES = ("BF16", "F16", "F32")


def is_block(block):
    """Whether a config's quantisation block is MLX's: integer bits and group size, no method name."""
    return (isinstance(block, dict) and not block.get("quant_method")
            and all(type(block.get(k)) is int for k in ("bits", "group_size")))


def unpack_bits(packed, bits):
    """`[..., B]` uint8 holding `bits` wide values, least significant first, to `[..., B*8//bits]`."""
    nbytes = packed.shape[-1]
    count = nbytes * 8 // bits
    start = torch.arange(count) * bits
    index, shift = start // 8, (start % 8).to(torch.int32)
    padded = torch.cat((packed, packed.new_zeros(*packed.shape[:-1], 1)), dim=-1).to(torch.int32)
    pairs = padded[..., index] | (padded[..., index + 1] << 8)
    return (pairs >> shift) & ((1 << bits) - 1)


def _override(block, module):
    """The per-module settings for `module`, under the name it has or one with the prefix changed."""
    for key in (module, f"language_model.{module}", module.removeprefix("language_model.")):
        found = block.get(key)
        if isinstance(found, dict):
            return found
    return None


def resolve_settings(module, words, scales_dtype, groups, block):
    """`(mode, bits, group_size)` for one module, checked against the shapes actually stored.

    `words` and `groups` are the lengths of the weight's and the scales' last axes. A config that
    disagrees with the shapes is refused, because unpacking at the wrong width gives numbers that
    look like weights and are not.
    """
    own = _override(block, module)
    if scales_dtype == "U8":
        for mode, (bits, size) in FLOAT_MODES.items():
            if words * 32 == groups * size * bits:
                declared = (own or block).get("mode")
                if declared in FLOAT_MODES and declared != mode:
                    raise QuantFormatError(f"{module}: the config says {declared} but the shapes are {mode}'s")
                return mode, bits, size
        raise QuantFormatError(f"{module}: {words} words and {groups} byte scales fit no MLX float mode")
    for settings in (own, block):
        if not settings or settings.get("mode", "affine") != "affine":
            continue
        bits, size = settings.get("bits"), settings.get("group_size")
        if bits in AFFINE_BITS and type(size) is int and size > 0 and words * 32 == groups * size * bits:
            return "affine", bits, size
    raise QuantFormatError(
        f"{module}: {words} words and {groups} scales don't match the bits and group size the config gives")


def _decode_affine(bits, name):
    def decode(weight, scales, biases):
        rows = weight.reshape(-1, weight.shape[-1])
        s = scales.to(torch.float32).reshape(rows.shape[0], -1)
        b = biases.to(torch.float32).reshape(rows.shape[0], -1)
        values = rows.shape[1] * 32 // bits

        def chunk(a, z):
            q = unpack_bits(rows[a:z].contiguous().view(torch.uint8), bits).to(torch.float32)
            return to_bf16(scale_groups(q, s[a:z], b[a:z]), name)
        out = in_chunks(rows.shape[0], values, chunk)
        return out.reshape(*weight.shape[:-1], values)
    return decode


def _decode_float(mode, name, divisors=()):
    def decode(weight, scales, *tensor_scales):
        rows = weight.reshape(-1, weight.shape[-1])
        stored = scales.reshape(rows.shape[0], -1)
        values = rows.shape[1] * 32 // FLOAT_MODES[mode][0]

        def chunk(a, z):
            raw = rows[a:z].contiguous().view(torch.uint8)
            v = fp8_from_bytes(raw) if mode == "mxfp8" else fp4_from_bytes(raw)
            s = fp8_from_bytes(stored[a:z]) if mode == "nvfp4" else e8m0_from_bytes(stored[a:z], name)
            return scale_groups(v, s)
        out = in_chunks(rows.shape[0], values, chunk).reshape(*weight.shape[:-1], values)
        for tensor, divisor in zip(tensor_scales, divisors, strict=True):
            f = tensor.to(torch.float32) / divisor
            out = out * (f.reshape(()) if f.numel() == 1 else f.reshape(-1, *([1] * (out.dim() - 1))))
        return to_bf16(out, name)
    return decode


def read(catalogue, block):
    """The `Item`s that turn an MLX checkpoint's tensors into ordinary ones.

    `catalogue` is `{name: (dtype, shape)}`; `block` is the config's quantisation block.
    """
    mode = block.get("mode", "affine")
    if mode not in MODES:
        raise QuantFormatError(f"MLX quantisation mode {mode!r} isn't one of {', '.join(MODES)}")
    modules = {name[: -len(".scales")] for name in catalogue if name.endswith(".scales")}
    if not modules:
        raise QuantFormatError("the config says the weights are MLX quantised, but no tensor has scales")
    used = set()
    items = []
    for module in sorted(modules):
        item = _read_module(catalogue, block, module)
        used.update(item.inputs)
        items.append(item)
    for name, (dtype, shape) in catalogue.items():
        if name in used:
            continue
        if name.endswith(_SCALE_TENSORS) or (dtype == "U32" and name.endswith(".weight")):
            raise QuantFormatError(f"{name}: a packed or scale tensor with no matching weight and scales")
        items.append(Item(name, tuple(shape), (name,)))
    return items


def _read_module(catalogue, block, module):
    weight, scales = f"{module}.weight", f"{module}.scales"
    if weight not in catalogue:
        raise QuantFormatError(f"{scales} has no {weight} beside it")
    wdtype, wshape = catalogue[weight]
    sdtype, sshape = catalogue[scales]
    if wdtype != "U32":
        raise QuantFormatError(f"{weight} is {wdtype}, and MLX packs quantised weights into U32")
    checked_shape(weight, wshape)
    checked_shape(scales, sshape)
    if len(wshape) < 2 or len(sshape) != len(wshape) or list(sshape[:-1]) != list(wshape[:-1]):
        raise QuantFormatError(f"{module}: weight {list(wshape)} and scales {list(sshape)} don't line up")
    mode, bits, size = resolve_settings(module, wshape[-1], sdtype, sshape[-1], block)
    out_shape = checked_shape(module, (*wshape[:-1], sshape[-1] * size))
    inputs = [weight, scales]
    if mode == "affine":
        biases = f"{module}.biases"
        if sdtype not in _FLOAT_DTYPES or catalogue.get(biases, (None, None))[1] != sshape:
            raise QuantFormatError(f"{module}: affine quantisation needs float scales and biases of the same shape")
        if catalogue[biases][0] not in _FLOAT_DTYPES:
            raise QuantFormatError(f"{biases} is {catalogue[biases][0]}, not a float")
        return Item(f"{module}.weight", out_shape, (*inputs, biases), _decode_affine(bits, module))
    divisors = []
    for suffix, divisor in ((".global_scale", NVFP4_GLOBAL_DIVISOR), (".weight_scale_2", 1.0)):
        name = module + suffix
        if name not in catalogue:
            continue
        dtype, shape = catalogue[name]
        checked_shape(name, shape)
        size_ok = not shape or shape in ([1], [wshape[0]])
        if mode != "nvfp4" or dtype not in _FLOAT_DTYPES or not size_ok:
            raise QuantFormatError(f"{name}: a {dtype} tensor scale of shape {shape} on a {mode} layer")
        divisors.append(divisor)
        inputs.append(name)
    return Item(f"{module}.weight", out_shape, tuple(inputs), _decode_float(mode, module, divisors))
