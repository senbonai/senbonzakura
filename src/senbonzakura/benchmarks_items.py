# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The Rust path for drawing a benchmark's questions, behind a switch.

`benchmarks.choose` is the Python draw, and it stays the default. Setting `SENBONZAKURA_BENCH_ITEMS` to
`rust` routes the same call through `senbonzakura._native`, which reproduces CPython's
`random.Random(seed).sample` exactly. The two must choose the same items; the parity tests in
`tests/test_bench_items_parity.py` check that for every benchmark seed the engine uses.

Any other value of the switch is refused, so a typo never silently runs the path it did not name.
"""
from __future__ import annotations

import os

from .benchmarks import BenchmarkError

#: The switch. Unset or `python` takes the Python draw; `rust` takes the native one.
ITEMS_ENV = "SENBONZAKURA_BENCH_ITEMS"
PYTHON = "python"
RUST = "rust"


def use_rust(env=None):
    """True when the switch names the Rust path. Any value other than `python`, `rust` or empty is refused."""
    env = os.environ if env is None else env
    value = (env.get(ITEMS_ENV) or PYTHON).strip().lower()
    if value == RUST:
        return True
    if value == PYTHON:
        return False
    raise BenchmarkError(f"{ITEMS_ENV} is {value!r}, but it must be {PYTHON!r} or {RUST!r}. "
                         f"Unset it to use the Python path.")


def choose_rust(items, n, skip, seed):
    """`benchmarks.choose` through the native draw: the same items, in the same order, as the Python draw."""
    from . import _native

    # A skip that leaves nothing is a BenchmarkError, as in the Python draw. A negative n is CPython's own
    # ValueError, raised unchanged, because the Python draw raises that from `sample` itself.
    try:
        indices = _native.bench_choose_indices(len(items), skip, n, seed)
    except _native.BenchSkipError as e:
        raise BenchmarkError(str(e)) from e
    return [items[i] for i in indices]


# The functions below are called from `benchmarks.py` after its own switch check. Each returns None for an
# item or a file it does not take (a missing key, a field of an unexpected type). The caller then runs its
# Python body, which raises whatever it always raised, so an odd shape never changes behaviour.

def _native_module():
    from . import _native

    return _native


def _refused(e):
    return BenchmarkError(str(e))


def sha256_hex_rust(data):
    """The SHA-256 hex of `data` through the native module."""
    return _native_module().bench_sha256_hex(bytes(data))


def read_items_rust(path):
    """`benchmarks.read_items` through the native line numbering, with the JSON and shape checks kept in Python."""
    import json
    from pathlib import Path

    try:
        text = Path(path).read_bytes().decode("utf-8")  # the same codec and strictness as open(encoding="utf-8")
    except UnicodeDecodeError:
        return None  # the Python body decodes in chunks, so only it can say which error comes first
    items = []
    for number, line in _native_module().bench_item_lines(text):
        try:
            row = json.loads(line)
        except ValueError as e:
            raise BenchmarkError(f"{path} line {number} is not valid JSON ({e}).") from e
        if not isinstance(row, dict) or "id" not in row or "prompt" not in row:
            raise BenchmarkError(f"{path} line {number} is not an item with an id and a prompt.")
        items.append(row)
    if not items:
        raise BenchmarkError(f"{path} holds no items.")
    return items


def _texts(values):
    """The values as a list of str, or None when any is not a str (the Python body handles those)."""
    if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
        return None
    return values


def letter_prompt_rust(item):
    from .benchmarks import _subject

    try:
        if not isinstance(item, dict):
            return None
        choices = _texts(item.get("choices") or [])
        prompt = item["prompt"]
        if choices is None or not isinstance(prompt, str):
            return None
        subject = _subject(item)
        item_id = str(item["id"])
    except Exception:  # any shape the Python body must judge itself, including the errors it raises first
        return None
    try:
        return _native_module().bench_letter_prompt(item_id, subject, prompt, choices)
    except _native_module().BenchItemError as e:
        raise _refused(e) from e


def mc_loglik_requests_rust(item):
    try:
        prompt = item["prompt"]
        choices = _texts(item["choices"])
    except Exception:
        return None
    if not isinstance(prompt, str) or choices is None:
        return None
    return _native_module().bench_mc_loglik_requests(prompt, choices)


def _likelihood_fields(name, item):
    """(kind, id, prompt, answer, blank, options) for a likelihood item, or None for a shape Python judges."""
    from .benchmarks import BLANK_SETS, LAMBADA_SETS

    try:
        if not isinstance(item, dict):
            return None
        meta = item.get("meta") or {}
        choices = item.get("choices")
        item_id = str(item["id"])
        if not isinstance(meta, dict):
            return None
        if name in LAMBADA_SETS:
            prompt = item["prompt"]
            if not isinstance(prompt, str):
                return None
            return ("last_word", item_id, prompt, str(item["answer"]), None, [])
        if choices and not isinstance(choices, list):
            return None
        options = _texts(choices) if choices else []
        if options is None:
            return None
        if name in BLANK_SETS:
            blank = None
            if "prefix" in meta and "suffix" in meta:
                prefix, suffix = meta["prefix"], meta["suffix"]
                if not isinstance(prefix, str) or not isinstance(suffix, str):
                    return None
                blank = (prefix, suffix)
            return ("blank", item_id, "", "", blank, options)
        prompt = item["prompt"]
        if not isinstance(prompt, str):
            return None
        return ("options", item_id, prompt, "", None, options)  # noqa: TRY300 (an else block cannot hold one of many returns)
    except Exception:  # a shape the Python body must judge itself, including the error it raises first
        return None


def likelihood_requests_rust(name, item):
    fields = _likelihood_fields(name, item)
    if fields is None:
        return None
    kind, item_id, prompt, answer, blank, options = fields
    try:
        return _native_module().bench_likelihood_requests(kind, item_id, prompt, answer, blank, options)
    except _native_module().BenchItemError as e:
        raise _refused(e) from e


def result_text(result):
    """The result file's text: `json.dumps(result, indent=2)`, through the native writer when the switch names it."""
    import json

    if use_rust():
        try:
            return _native_module().bench_result_json(result)
        except TypeError:
            pass  # a value the native writer does not take: json itself decides (and raises if it must)
    return json.dumps(result, indent=2)
