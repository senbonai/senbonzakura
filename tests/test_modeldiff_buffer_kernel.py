# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The diff kernel reads a Python buffer in place.

`_native.diff_accumulate` and `_native.diff_has_non_finite` take any C-contiguous byte buffer, so the
Python side can hand them a `memoryview` slice rather than a copied `bytes` slice. These tests prove the
two routes give identical results, that a view of a larger buffer reads only its own bytes, and that a
buffer the kernel cannot read in place is refused with a message rather than read wrongly.
"""
import random
import struct

import pytest

from senbonzakura import _native, modeldiff


def _f32_bytes(values):
    return struct.pack(f"<{len(values)}f", *values)


def _bf16_bytes(values):
    words = [struct.unpack("<I", struct.pack("<f", v))[0] >> 16 for v in values]
    return struct.pack(f"<{len(words)}H", *words)


def _pair(dtype, n, seed=0):
    rnd = random.Random(seed)
    base = [rnd.uniform(-2, 2) for _ in range(n)]
    cand = [v + rnd.uniform(-0.01, 0.01) for v in base]
    pack = _bf16_bytes if dtype == "BF16" else _f32_bytes
    return pack(cand), pack(base)


@pytest.mark.parametrize("dtype", ["F32", "BF16"])
def test_bytes_bytearray_and_memoryview_give_identical_sums(dtype):
    a, b = _pair(dtype, 3000)
    width = modeldiff._width(dtype)
    state = (0.0, 0.0, 0.0)
    for lo in range(0, len(a), 1000 * width):
        hi = lo + 1000 * width
        from_bytes = _native.diff_accumulate(a[lo:hi], b[lo:hi], dtype, state)
        from_views = _native.diff_accumulate(memoryview(a)[lo:hi], memoryview(b)[lo:hi], dtype, state)
        from_bytearray = _native.diff_accumulate(
            bytearray(a)[lo:hi], bytearray(b)[lo:hi], dtype, state)
        assert from_views == from_bytes == from_bytearray
        state = from_bytes


@pytest.mark.parametrize("dtype", ["F32", "BF16"])
def test_a_view_reads_only_its_own_bytes(dtype):
    # The view is over a much larger buffer. Only the slice's bytes may be folded in.
    a, b = _pair(dtype, 2048, seed=3)
    width = modeldiff._width(dtype)
    lo, hi = 512 * width, 1024 * width
    expected = _native.diff_accumulate(a[lo:hi], b[lo:hi], dtype, (0.0, 0.0, 0.0))
    got = _native.diff_accumulate(memoryview(a)[lo:hi], memoryview(b)[lo:hi], dtype, (0.0, 0.0, 0.0))
    assert got == expected


def test_non_finite_scan_gives_the_same_answer_for_a_view():
    clean = _f32_bytes([1.0, 2.0, 3.0])
    dirty = _f32_bytes([1.0, float("nan"), 3.0])
    assert _native.diff_has_non_finite(memoryview(clean), "F32") is False
    assert _native.diff_has_non_finite(memoryview(dirty), "F32") is True
    assert _native.diff_has_non_finite(dirty, "F32") is True


def test_a_strided_view_is_refused_rather_than_misread():
    a, b = _pair("F32", 8)
    strided = memoryview(a)[::2]
    with pytest.raises(ValueError, match="not C-contiguous"):
        _native.diff_accumulate(strided, memoryview(b)[: len(strided)], "F32", (0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="not C-contiguous"):
        _native.diff_has_non_finite(strided, "F32")


def test_a_buffer_of_the_wrong_element_format_is_refused():
    raw = _f32_bytes([1.0, 2.0])
    as_floats = memoryview(raw).cast("f")
    # PyO3 refuses the buffer itself, before our code runs: a `BufferError` naming the incompatibility.
    with pytest.raises(BufferError, match="not compatible with u8"):
        _native.diff_has_non_finite(as_floats, "F32")


def test_the_magnitude_path_matches_the_reference_over_chunk_boundaries():
    # Two tensors longer than one kernel chunk, so the view path is taken more than once.
    n = modeldiff.CHUNK_ELEMENTS * 2 + 37
    a, b = _pair("F32", n, seed=7)
    got = modeldiff._magnitude(a, b, "F32")
    want = modeldiff._magnitude_reference(a, b, "F32")
    assert got == want
