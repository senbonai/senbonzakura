# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Read NVIDIA Model Optimizer packed weights: NVFP4, FP4 and the FP8 layers beside them.

A quantised weight is stored with its scales beside it, as `<weight>_scale`. Which format it is
follows from the two dtypes and the shapes, and both are checked:

| weight   | scale                    | format | value                                   |
|----------|--------------------------|--------|-----------------------------------------|
| U8       | E4M3, one per 16         | NVFP4  | fp4 * scale * the per-tensor factor     |
| U8       | U8 (E8M0), per 32        | MXFP4  | fp4 * 2^(scale - 127)                   |
| E4M3     | U8 (E8M0), per 32        | MXFP8  | fp8 * 2^(scale - 127)                   |
| E4M3     | float, one/per row/block | FP8    | fp8 * scale                             |

`input_scale`, `output_scale`, `k_scale` and `v_scale` calibrate activations and are dropped.

NVFP4 block scales can also be stored compressed (`csf` and `csf_32x2_v1`). Those layouts follow
the description and reference decoder in vLLM's `quantization/utils/nvfp4_utils.py`
(Apache 2.0, the vLLM project).
"""
from __future__ import annotations

import re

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

METHODS = ("modelopt", "modelopt_fp4", "modelopt_mixed")

_DROPPED = (".input_scale", ".output_scale", ".k_scale", ".v_scale")
_SCALE_SUFFIXES = ("_scale_inv", "_scale")
_CALIBRATION = ("_amax", "_outer_scale_denominator")
_FLOAT_DTYPES = ("BF16", "F16", "F32")
CSF_STREAMS = ("nvfp4_csf_fixed", "nvfp4_csf_exceptions")
CSF32_STREAMS = ("csf32_bases", "csf32_codes", "csf32_page_bases", "csf32_offsets", "csf32_exceptions")
_STREAM_DTYPES = {"nvfp4_csf_fixed": "U8", "nvfp4_csf_exceptions": "U32", "csf32_bases": "U8",
                  "csf32_codes": "U8", "csf32_page_bases": "U32", "csf32_offsets": "U16",
                  "csf32_exceptions": "U16"}

#: A row base plus a 4-bit code has to stay a byte.
_MAX_BASE = 255 - 15


# ----------------------------------------------------------------------------- compressed scales

def csf_shape(name, fixed_shape):
    """The `[rows, cols]` a `csf` fixed stream of this shape decodes to."""
    if len(fixed_shape) != 2 or fixed_shape[1] % 16 or fixed_shape[1] < 32:
        raise QuantFormatError(f"{name}: compressed scale stream of shape {list(fixed_shape)}")
    rows, cols = fixed_shape[0] * 16, (fixed_shape[1] // 16 - 1) * 2
    if rows * cols > 1 << 24:
        raise QuantFormatError(f"{name}: {rows}x{cols} scales, more than a 24 bit exception position can address")
    return rows, cols


def decode_csf(fixed, exceptions, name="csf"):
    """Rebuild a scale matrix from `csf`: per 16-row slab a base byte per row, then 4-bit codes.

    Each exception word holds a flat position in its low 24 bits and the byte that replaces it in
    its high 8.
    """
    rows, cols = csf_shape(name, fixed.shape)
    bases = fixed[:, :16].reshape(rows, 1)
    if bool((bases > _MAX_BASE).any()):
        raise QuantFormatError(f"{name}: a compressed scale row base is above {_MAX_BASE}")
    packed = fixed[:, 16:].reshape(rows, cols // 2)
    codes = torch.stack((packed & 0x0F, packed >> 4), dim=-1).reshape(rows, cols)
    out = (bases + codes).reshape(-1)
    words = exceptions.reshape(-1).to(torch.int64) & 0xFFFFFFFF
    positions = words & 0xFFFFFF
    if positions.numel():
        if bool(positions[-1] >= rows * cols) or bool((positions[1:] <= positions[:-1]).any()):
            raise QuantFormatError(f"{name}: compressed scale exceptions aren't increasing and in range")
        out[positions] = (words >> 24).to(torch.uint8)
    return out.reshape(rows, cols)


def _csf32_layout(rows, cols):
    """For each 32x2 block in storage order: its first row, first column, width and page."""
    blocks = []
    tiles_per_row = -(-cols // 4)
    for tile_r in range(-(-rows // 128)):
        for tile_c in range(tiles_per_row):
            page = (tile_r * tiles_per_row + tile_c) // 32
            for pair in range(2):
                for block in range(4):
                    r0, c0 = 128 * tile_r + 32 * block, 4 * tile_c + 2 * pair
                    if r0 < rows and c0 < cols:
                        blocks.append((r0, c0, min(cols - c0, 2), page))
    return torch.tensor(blocks, dtype=torch.int64).unbind(dim=1)


def csf32_shape(name, bases_shape, codes_shape):
    """The `[rows, cols]` a `csf_32x2_v1` base and code stream decode to."""
    rows, codes = torch.Size(bases_shape).numel(), torch.Size(codes_shape).numel()
    cols = 2 * codes // max(rows, 1)
    if rows == 0 or rows % 32 or cols == 0 or rows * cols != 2 * codes:
        raise QuantFormatError(f"{name}: compressed scale streams of {rows} rows and {codes} code bytes")
    return rows, cols


def decode_csf32(bases, codes, page_bases, offsets, exceptions, name="csf_32x2_v1"):
    """Rebuild a scale matrix from `csf_32x2_v1`: 4-bit codes over 32x2 blocks in 128x4 tiles.

    Exception words hold the position inside the block in the low byte and the scale byte in the
    high one; `offsets` gives, per page of 32 tiles, a 0 then each block's exception end, and
    `page_bases` the byte offset of the page's first exception.
    """
    rows, cols = csf32_shape(name, bases.shape, codes.shape)
    r0, c0, width, page = _csf32_layout(rows, cols)
    pages = int(page[-1]) + 1
    base = bases.reshape(-1)
    origins = page_bases.reshape(-1).to(torch.int64)
    index = offsets.reshape(-1).to(torch.int64) & 0xFFFF
    words = exceptions.reshape(-1).to(torch.int64) & 0xFFFF
    if origins.numel() != pages or index.numel() != r0.numel() + pages:
        raise QuantFormatError(f"{name}: compressed scale index sizes don't match the matrix")
    if bool((base > _MAX_BASE).any()):
        raise QuantFormatError(f"{name}: a compressed scale row base is above {_MAX_BASE}")

    i = torch.arange(32).reshape(1, 32, 1)
    j = torch.arange(2).reshape(1, 1, 2)
    cells = (r0.reshape(-1, 1, 1) + i) * cols + c0.reshape(-1, 1, 1) + j
    cells = cells[(j < width.reshape(-1, 1, 1)).expand_as(cells)]
    packed = codes.reshape(-1)
    values = torch.stack((packed & 0x0F, packed >> 4), dim=-1).reshape(-1)
    out = torch.empty(rows * cols, dtype=torch.uint8)
    out[cells] = values + base[cells // cols]

    first = torch.ones_like(page, dtype=torch.bool)
    first[1:] = page[1:] != page[:-1]
    first = first.nonzero().reshape(-1)
    ends = origins[page] // 2 + index[torch.arange(r0.numel()) + page + 1]
    starts = torch.cat((ends.new_zeros(1), ends[:-1]))
    if (bool((index[first + torch.arange(pages)] != 0).any()) or bool((origins != 2 * starts[first]).any())
            or bool((ends < starts).any()) or bool((ends - starts > 32 * width).any())
            or int(ends[-1]) != words.numel()):
        raise QuantFormatError(f"{name}: compressed scale exception index is inconsistent")
    block = torch.repeat_interleave(torch.arange(r0.numel()), ends - starts)
    pos = words & 0xFF
    if (bool((pos >= 64).any()) or bool((pos % 2 >= width[block]).any())
            or bool(((pos[1:] <= pos[:-1]) & (block[1:] == block[:-1])).any())):
        raise QuantFormatError(f"{name}: compressed scale exceptions aren't increasing and in range")
    out[(r0[block] + pos // 2) * cols + c0[block] + pos % 2] = (words >> 8).to(torch.uint8)
    return out.reshape(rows, cols)


# ----------------------------------------------------------------------------- the reader

def _weight_of(name, catalogue):
    """The weight a scale or compressed scale stream belongs to, or None when `name` is neither."""
    base, _, last = name.rpartition(".")
    if last in CSF_STREAMS or last in CSF32_STREAMS:
        name = base
    for suffix in _SCALE_SUFFIXES:
        if name.endswith(suffix):
            weight = name[: -len(suffix)]
            if weight.endswith((".weight", "_weight")):
                return weight
            if catalogue.get(weight, ("",))[0].startswith(("U8", "F8")):
                return weight
    return None


def _shards_of(catalogue, weight):
    """The pieces of a weight stored in shards under one shared scale."""
    if not weight.endswith(".weight"):
        return []
    pattern = re.compile(re.escape(weight[: -len(".weight")]) + r"\.shards?[_.]\d+\.weight")
    return sorted(n for n in catalogue if pattern.fullmatch(n))


def read(catalogue, algo="unknown"):
    """The `Item`s that turn a Model Optimizer checkpoint's tensors into ordinary ones.

    `catalogue` is `{name: (dtype, shape)}`; `algo` is the config's `quant_algo`, used to name what
    was found when a layer is in a form this reader has no rule for.
    """
    quantised = {}
    for name in catalogue:
        weight = _weight_of(name, catalogue)
        if weight is not None:
            quantised.setdefault(weight, []).append(name)

    used = set()
    items = []
    for weight in sorted(quantised):
        shards = [] if weight in catalogue else _shards_of(catalogue, weight)
        for target in shards or [weight]:
            item = _read_weight(catalogue, weight, target, quantised[weight], algo)
            items.append(item)
            used.update(item.inputs)

    for name, (dtype, shape) in catalogue.items():
        if name in used or name.endswith(_DROPPED) or _is_calibration(name, quantised):
            continue
        if (dtype == "U8" and len(shape) >= 2) or dtype.startswith("F8") or name.endswith("weight_scale_2"):
            raise QuantFormatError(
                f"{name}: a packed {dtype} tensor in a form this reader has no rule for "
                f"(the checkpoint's quant_algo is {algo})")
        items.append(Item(name, tuple(shape), (name,)))
    return items


def _is_calibration(name, quantised):
    return any(name.endswith(s) and name[: -len(s)] in quantised for s in _CALIBRATION)


def _read_weight(catalogue, weight, target, scale_names, algo):
    if target not in catalogue:
        raise QuantFormatError(f"{scale_names[0]} has no {weight} beside it")
    wdtype, wshape = catalogue[target]
    checked_shape(target, wshape)
    if len(wshape) < 2:
        raise QuantFormatError(f"{target} has shape {list(wshape)}, too few dimensions for a packed weight")
    scale_inputs, sdtype, sshape, unpack = _read_scale(catalogue, weight, scale_names)
    if target != weight and torch.Size(sshape).numel() != 1:
        raise QuantFormatError(f"{weight}: a weight stored in shards needs one shared scale, not {sshape}")
    factors = _read_factors(catalogue, weight, wshape[0])

    groups = sshape[-1] if sshape else 0
    lined_up = len(sshape) == len(wshape) and list(sshape[:-1]) == list(wshape[:-1])
    if wdtype == "U8" and sdtype == "F8_E4M3" and lined_up and wshape[-1] == 8 * groups:
        out_shape, form = (*wshape[:-1], 2 * wshape[-1]), "nvfp4"
    elif wdtype == "U8" and sdtype == "U8" and lined_up and wshape[-1] == 16 * groups:
        out_shape, form = (*wshape[:-1], 2 * wshape[-1]), "mxfp4"
    elif wdtype == "F8_E4M3" and sdtype == "U8" and lined_up and wshape[-1] == 32 * groups:
        out_shape, form = tuple(wshape), "mxfp8"
    elif wdtype == "F8_E4M3" and sdtype in _FLOAT_DTYPES and _fits_blocks(sshape, wshape):
        out_shape, form = tuple(wshape), "fp8"
    else:
        raise QuantFormatError(
            f"{weight}: a {wdtype} weight of shape {list(wshape)} with {sdtype} scales of shape {list(sshape)} "
            f"is no format this reader knows (the checkpoint's quant_algo is {algo})")
    if factors and form != "nvfp4":
        if factors[0].endswith("_scale_2"):
            raise QuantFormatError(f"{factors[0]}: a second scale on a {form} layer")
        factors = []

    decode = _decoder(form, unpack, len(scale_inputs), target)
    return Item(target, checked_shape(target, out_shape), (target, *scale_inputs, *factors), decode)


def _read_factors(catalogue, weight, rows):
    """The names of the per-tensor or per-expert multipliers of an NVFP4 weight.

    Either `<weight>_scale_2`, or `<weight>_amax` over `<weight>_outer_scale_denominator`, which is
    how Inkling's expert weights are stored (the arithmetic is that of transformers'
    `Inkling2LoopDequantizeExperts`, Apache 2.0, Hugging Face).
    """
    names = [f"{weight}_scale_2"]
    if names[0] not in catalogue:
        names = [f"{weight}_amax", f"{weight}_outer_scale_denominator"]
        if not all(n in catalogue for n in names):
            return []
    for name in names:
        dtype, shape = catalogue[name]
        if dtype not in _FLOAT_DTYPES or shape not in ([], [1], [rows]):
            raise QuantFormatError(f"{name}: a {dtype} tensor of shape {shape}")
    return names


def _fits_blocks(sshape, wshape):
    """Whether float scales of this shape cover the weight: one, one per row, or a grid of blocks."""
    total = torch.Size(sshape).numel()
    if total == 1 or (total == wshape[0] and sshape[0] == wshape[0]):
        return True
    return (len(sshape) == 2 and len(wshape) == 2 and total > 0
            and wshape[0] % sshape[0] == 0 and wshape[1] % sshape[1] == 0)


def _read_scale(catalogue, weight, names):
    """`(stream names, decoded dtype, decoded shape, unpack)` for a weight's scale, however stored."""
    packed = {n.rpartition(".")[2]: n for n in names if n.rpartition(".")[2] in CSF_STREAMS + CSF32_STREAMS}
    plain = [n for n in names if n not in packed.values()]
    if len(plain) + bool(packed) != 1:
        raise QuantFormatError(f"{weight}: more than one weight scale is stored")
    if plain:
        dtype, shape = catalogue[plain[0]]
        return plain, dtype, list(shape), lambda s: s
    for streams, shape_of, unpack in ((CSF_STREAMS, _shape_csf, decode_csf),
                                      (CSF32_STREAMS, _shape_csf32, decode_csf32)):
        if set(packed) == set(streams):
            for stream in streams:
                if catalogue[packed[stream]][0] != _STREAM_DTYPES[stream]:
                    raise QuantFormatError(f"{packed[stream]} is {catalogue[packed[stream]][0]}")
            shape = shape_of(catalogue, weight, packed)
            return [packed[s] for s in streams], "F8_E4M3", list(shape), unpack
    raise QuantFormatError(f"{weight}: compressed scale streams {sorted(packed)} aren't a complete set")


def _shape_csf(catalogue, weight, packed):
    return csf_shape(weight, catalogue[packed["nvfp4_csf_fixed"]][1])


def _shape_csf32(catalogue, weight, packed):
    return csf32_shape(weight, catalogue[packed["csf32_bases"]][1], catalogue[packed["csf32_codes"]][1])


def _per_row(values, ndim):
    return values.reshape(()) if values.numel() == 1 else values.reshape(-1, *([1] * (ndim - 1)))


def _fp8_scaled(weight, scale):
    values = fp8_from_bytes(weight)
    scale = scale.to(torch.float32)
    if scale.numel() == 1 or (scale.shape[0] == weight.shape[0] and scale.numel() == weight.shape[0]):
        return values * _per_row(scale, weight.dim())
    rows, cols = (w // s for w, s in zip(weight.shape, scale.shape, strict=True))
    return values * scale.repeat_interleave(rows, 0).repeat_interleave(cols, 1)


def _decoder(form, unpack, streams, name):
    def decode(weight, *rest):
        scale = unpack(*rest[:streams])
        if form == "fp8":
            return to_bf16(_fp8_scaled(weight, scale), name)
        rows = weight.reshape(-1, weight.shape[-1])
        stored = scale.reshape(rows.shape[0], -1)
        values = rows.shape[1] * (2 if form in ("nvfp4", "mxfp4") else 1)

        def chunk(a, z):
            v = fp8_from_bytes(rows[a:z]) if form == "mxfp8" else fp4_from_bytes(rows[a:z])
            s = fp8_from_bytes(stored[a:z]) if form == "nvfp4" else e8m0_from_bytes(stored[a:z], name)
            return scale_groups(v, s)
        out = in_chunks(rows.shape[0], values, chunk).reshape(*weight.shape[:-1], values)
        factors = [t.to(torch.float32) for t in rest[streams:]]
        if factors:
            factor = factors[0] if len(factors) == 1 else factors[0] / factors[1]
            out = out * _per_row(factor, out.dim())
        return to_bf16(out, name)
    return decode
