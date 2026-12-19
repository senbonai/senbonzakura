# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The drift base cache is safetensors, and a pickle left by an older build is never opened.

The cache used to be a PyTorch pickle, and its path comes from a command-line
flag. The booby-trapped fixture writes a marker file from its `__reduce__`.
"""

import pathlib

import pytest
import torch

from senbonzakura import cli, drift, firsttoken


def _write_marker(path):
    pathlib.Path(path).write_text("the pickle ran", encoding="utf-8")


class _Trap:
    def __init__(self, marker):
        self.marker = str(marker)

    def __reduce__(self):
        return (_write_marker, (self.marker,))


def _args(tmp_path, cache, batch=4):
    return drift.build_parser().parse_args(
        [
            "--model",
            "cand",
            "--base",
            "base",
            "--prompts",
            str(tmp_path / "p.txt"),
            "--out",
            str(tmp_path / "o.json"),
            "--base-cache",
            str(cache),
            "--batch",
            str(batch),
        ]
    )


@pytest.fixture
def base_stubs(monkeypatch):
    """A base model that is cheap to fake: the first-token pass returns a known tensor."""
    calls = []
    lp = torch.arange(8, dtype=torch.float32).reshape(4, 2) / 10

    def fake_first_token(model, tok, prompts, batch=16, log=None):
        calls.append(len(prompts))
        return lp

    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **k: (object(), object()))
    monkeypatch.setattr(firsttoken, "first_token_logprobs", fake_first_token)
    return calls, lp


def test_drift_cache_round_trip_safetensors(tmp_path, base_stubs):
    calls, lp = base_stubs
    cache = tmp_path / "base.safetensors"

    first = drift.load_base_logprobs(_args(tmp_path, cache), ["a", "b", "c", "d"], "fp-1", log=lambda _s: None)
    assert calls == [4] and torch.equal(first, lp)

    said = []
    second = drift.load_base_logprobs(_args(tmp_path, cache), ["a", "b", "c", "d"], "fp-1", log=said.append)
    assert calls == [4], "the second run recomputed the base instead of reading the cache"
    assert torch.equal(second, lp)
    assert any("reusing" in s for s in said)


def test_the_written_cache_is_a_safetensors_file_with_its_key_in_the_header(tmp_path, base_stubs):
    cache = tmp_path / "base.safetensors"
    drift.load_base_logprobs(_args(tmp_path, cache), ["a"], "fp-1", log=lambda _s: None)

    from safetensors import safe_open

    with safe_open(str(cache), framework="pt", device="cpu") as f:
        assert set(f.keys()) == {"logprobs"}
        assert f.metadata()["schema"] == drift.CACHE_SCHEMA
        assert f.metadata()["fingerprint"] == "fp-1" and f.metadata()["batch"] == "4"


def test_a_legacy_pickle_cache_is_not_opened_and_the_base_is_recomputed(tmp_path, base_stubs):
    calls, lp = base_stubs
    marker = tmp_path / "marker.txt"
    cache = tmp_path / "base.safetensors"
    torch.save({"schema": drift.CACHE_SCHEMA, "fingerprint": "fp-1", "batch": 4, "logprobs": _Trap(marker)}, cache)

    said = []
    out = drift.load_base_logprobs(_args(tmp_path, cache), ["a", "b", "c", "d"], "fp-1", log=said.append)

    assert not marker.exists(), "the legacy cache's pickle was opened"
    assert calls == [4] and torch.equal(out, lp)
    assert any("could not be read as a safetensors cache" in s for s in said)


def test_a_cache_that_is_not_safetensors_at_all_is_ignored(tmp_path, base_stubs):
    calls, _lp = base_stubs
    cache = tmp_path / "base.safetensors"
    cache.write_bytes(b"not a cache, just some text in a file")

    drift.load_base_logprobs(_args(tmp_path, cache), ["a"], "fp-1", log=lambda _s: None)

    assert calls == [1]
