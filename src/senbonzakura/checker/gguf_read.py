# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Enough of the GGUF header to say what a published file actually contains.

THIS IS A SHAPE OVER `senbonzakura.gguf_io`, NOT A SECOND READER

The checker once carried its own GGUF parser, because it shipped as a separate distribution with
no dependencies and could not import the engine. It is part of the engine now, so the parser, the
two type tables, the limits and the error class all come from `senbonzakura/gguf_io.py`, which is
the one place a GGUF is read. What this module keeps is the part that is the checker's own: the
header dictionary the adapter reads (a per-type census of the tensors, and the file's declared
quantisation next to the one its filename claims) and `looks_like_gguf`, which decides which loader
a path goes to.

THE TRAP THIS FILE IS BUILT AROUND, AND IT IS NOT HYPOTHETICAL

**`general.file_type` and the per-tensor type enum are different numberings, and 8 means Q8_0 in
one and Q5_0 in the other.** Looking a number up in the wrong table yields a plausible, wrong
answer with no error, which is the exact shape of defect this checker exists to catch in other
people's work. The two tables are therefore separate, named for what they decode, and neither is
ever consulted for the other's numbers.
"""
from __future__ import annotations

from senbonzakura import gguf_io
from senbonzakura.gguf_io import (
    CHAT_TEMPLATE_KEY,
    FILE_TYPES,
    GGML_TYPES,
    MAGIC,
    MAX_ELEMENTS,
    MAX_HEADER_BYTES,
    SUPPORTED_VERSIONS,
    GGUFError,
)

#: The filename's claimed quantisation, which is `gguf_io`'s answer: longest match first, so
#: `Q4_K_M` is not read as `Q4_K`, and case-insensitive.
claimed_quant_from_name = gguf_io.claimed_quant


def looks_like_gguf(path) -> bool:
    """True when the first four bytes are the GGUF magic.

    Cheap and total: used to decide which loader a path goes to, so it must not raise on a
    directory, an empty file or one that cannot be opened.
    """
    try:
        with open(path, "rb") as fh:
            return fh.read(4) == MAGIC
    except OSError:
        return False


def read_header(path, *, max_header_bytes: int = MAX_HEADER_BYTES) -> dict:
    """What the file says about itself: version, counts, selected metadata, a type census.

    Raises `GGUFError` with a readable reason for anything it cannot read, and never returns a
    partial answer: a header that parsed halfway is not evidence about a file.
    """
    info, tensors, kv_count, bytes_read = gguf_io.read_all(path, max_bytes=max_header_bytes)
    metadata = info["metadata"]

    census: dict[str, int] = {}
    unknown_types: dict[int, int] = {}
    for tensor in tensors:
        name = tensor["type"]
        if name is None:
            unknown_types[tensor["type_id"]] = unknown_types.get(tensor["type_id"], 0) + 1
            name = f"unknown type {tensor['type_id']}"
        census[name] = census.get(name, 0) + 1

    file_type_num = metadata.get("general.file_type")
    return {
        "version": info["version"],
        "tensor_count": info["tensor_count"],
        "kv_count": kv_count,
        "architecture": info["architecture"],
        "name": metadata.get("general.name"),
        "file_type_number": file_type_num if isinstance(file_type_num, int) else None,
        # None, not a guess, when the number is absent or outside the enum. A removed format's
        # number is not reused, so an unrecognised one means "newer than this table" and saying
        # so beats naming the nearest neighbour.
        "file_type": info["file_type"],
        "quantization_version": metadata.get("general.quantization_version"),
        "has_chat_template": bool(metadata.get(CHAT_TEMPLATE_KEY)),
        "tensor_type_census": dict(sorted(census.items())),
        "unknown_tensor_types": dict(sorted(unknown_types.items())),
        "header_bytes_read": bytes_read,
    }


__all__ = [
    "CHAT_TEMPLATE_KEY", "FILE_TYPES", "GGML_TYPES", "MAGIC", "MAX_ELEMENTS", "MAX_HEADER_BYTES",
    "SUPPORTED_VERSIONS", "GGUFError", "claimed_quant_from_name", "looks_like_gguf",
    "read_header",
]
