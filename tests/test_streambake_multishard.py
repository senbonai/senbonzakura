# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The streamed bake on a checkpoint split across shards, with an index.

WHY THIS FILE EXISTS

Every other streamed-bake test uses one shard. A real checkpoint is many, and the bake edits each
tensor where it sits: a layer's `down_proj` and its bias can live in different files, a shard can hold
nothing but readers, and the index is the thing a loader follows. None of that was exercised, and the
index was not read at all by the streamed path (it globbed the shards). These tests build a tiny gpt-oss
folder in three shards with an index, and check the four cases the editor must handle, plus resume.
"""
import hashlib
import json

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file
from test_smoke_architectures import _gpt_oss

from senbonzakura import streambake, streaming, writers

HIDDEN = 32
LAYERS = 2
SHARD_NAMES = ["model-00001-of-00003.safetensors", "model-00002-of-00003.safetensors",
               "model-00003-of-00003.safetensors"]


def _state(seed=7):
    """A gpt-oss state dict with trained-looking biases, which transformers would otherwise leave at zero."""
    torch.manual_seed(seed)
    model = _gpt_oss(hidden=HIDDEN, layers=LAYERS)
    gen = torch.Generator().manual_seed(seed + 1)
    state = {}
    for k, v in model.state_dict().items():
        value = torch.randn(v.shape, generator=gen) * 0.1 if "bias" in k or "sinks" in k else v
        state[k] = value.contiguous().to(torch.bfloat16)
    return state


def _config(folder):
    cfg = _gpt_oss(hidden=HIDDEN, layers=LAYERS).config.to_dict()
    cfg["torch_dtype"] = "bfloat16"
    (folder / "config.json").write_text(json.dumps(cfg), encoding="utf-8")


def _split(state):
    """Three shards. Layer 0's down_proj is in shard 1 and its bias in shard 2; shard 3 holds no writer."""
    family = writers.family_for_model_type("gpt_oss")
    assign = {
        "model.layers.0.mlp.experts.down_proj": SHARD_NAMES[0],
        "model.layers.0.mlp.experts.down_proj_bias": SHARD_NAMES[1],
        "model.layers.0.self_attn.o_proj.weight": SHARD_NAMES[0],
        "model.layers.0.self_attn.o_proj.bias": SHARD_NAMES[1],
        "model.layers.1.mlp.experts.down_proj": SHARD_NAMES[1],
        "model.layers.1.mlp.experts.down_proj_bias": SHARD_NAMES[0],
        "model.layers.1.self_attn.o_proj.weight": SHARD_NAMES[0],
        "model.layers.1.self_attn.o_proj.bias": SHARD_NAMES[1],
    }
    shards = {name: {} for name in SHARD_NAMES}
    for name, tensor in state.items():
        if name in assign:
            shards[assign[name]][name] = tensor
        elif name.startswith(("model.layers.0.", "model.layers.1.")) and writers.is_writer_tensor(
                name, family=family):
            raise AssertionError(f"the fixture would leave writer {name} unassigned")
        else:
            shards[SHARD_NAMES[2]][name] = tensor
    for name in SHARD_NAMES[2:]:
        assert not any(writers.is_writer_tensor(n, family=family) for n in shards[name]), name
    return shards


def _write_split(folder, shards):
    folder.mkdir(parents=True, exist_ok=True)
    _config(folder)
    weight_map = {}
    for shard, tensors in shards.items():
        save_file(tensors, str(folder / shard), metadata={"format": "pt"})
        for name in tensors:
            weight_map[name] = shard
    (folder / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}, indent=2), encoding="utf-8")
    return folder


def _write_single(folder, state):
    folder.mkdir(parents=True, exist_ok=True)
    _config(folder)
    save_file(state, str(folder / "model.safetensors"), metadata={"format": "pt"})
    return folder


def _directions(seed=23):
    arr = np.zeros((LAYERS + 1, 1, HIDDEN), dtype=np.float32)
    rng = np.random.default_rng(seed)
    for position in range(LAYERS + 1):
        v = rng.standard_normal(HIDDEN).astype(np.float32)
        arr[position, 0] = v / np.linalg.norm(v)
    return arr


def _snapshot(folder):
    """The bytes of every file in the folder, keyed by name. A refusal must leave this unchanged."""
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir()) if p.is_file()}


def _tensors(folder):
    out = {}
    for shard in sorted(folder.glob("*.safetensors")):
        out.update(load_file(str(shard)))
    return out


@pytest.fixture
def split_state():
    return _state()


def test_the_split_bake_edits_the_right_tensors_and_matches_the_single_file_bake(tmp_path, split_state):
    """(a): a layer's down_proj and its bias in different shards, both edited, and the same bytes as one file."""
    split = _write_split(tmp_path / "split", _split(split_state))
    single = _write_single(tmp_path / "single", split_state)
    directions = _directions()
    report = streambake.bake(str(split), directions, log=lambda _m: None)
    streambake.bake(str(single), directions, log=lambda _m: None)
    assert report["to_edit"] == 2 * 4 and report["tensors"] == 8

    after = _tensors(split)
    reference = _tensors(single)
    assert after.keys() == reference.keys() == split_state.keys()
    for name in split_state:
        assert torch.equal(after[name], reference[name]), f"multi-shard result differs from one-file bake at {name}"

    planned = [n for n in split_state if writers.is_writer_tensor(n, family=writers.family_for_model_type("gpt_oss"))]
    for name in planned:
        assert not torch.equal(after[name], split_state[name]), f"{name} should have been edited"
    untouched = [n for n in split_state if n not in planned]
    assert all(torch.equal(after[n], split_state[n]) for n in untouched)


def test_a_shard_with_only_readers_is_byte_identical_after_the_bake(tmp_path, split_state):
    """(b): shard 3 holds no writer, so its bytes must come back exactly as they went in."""
    split = _write_split(tmp_path / "split", _split(split_state))
    reader_shard = split / SHARD_NAMES[2]
    before = hashlib.sha256(reader_shard.read_bytes()).hexdigest()
    streambake.bake(str(split), _directions(), log=lambda _m: None)
    assert hashlib.sha256(reader_shard.read_bytes()).hexdigest() == before


def test_a_writer_the_index_does_not_name_refuses_and_writes_nothing(tmp_path, split_state):
    """(c): an index that lost the entry for a writer. A loader would never read it, so the bake must not edit it."""
    split = _write_split(tmp_path / "split", _split(split_state))
    index_path = split / "model.safetensors.index.json"
    doc = json.loads(index_path.read_text(encoding="utf-8"))
    del doc["weight_map"]["model.layers.1.mlp.experts.down_proj"]
    index_path.write_text(json.dumps(doc), encoding="utf-8")
    before = _snapshot(split)
    with pytest.raises(streaming.ShardError, match="not in the index"):
        streambake.bake(str(split), _directions(), log=lambda _m: None)
    assert _snapshot(split) == before


def test_an_index_that_names_the_wrong_shard_refuses_and_writes_nothing(tmp_path, split_state):
    split = _write_split(tmp_path / "split", _split(split_state))
    index_path = split / "model.safetensors.index.json"
    doc = json.loads(index_path.read_text(encoding="utf-8"))
    doc["weight_map"]["model.layers.0.mlp.experts.down_proj"] = SHARD_NAMES[2]
    index_path.write_text(json.dumps(doc), encoding="utf-8")
    before = _snapshot(split)
    with pytest.raises(streaming.ShardError, match="wrong shard"):
        streambake.bake(str(split), _directions(), log=lambda _m: None)
    assert _snapshot(split) == before


def test_a_tensor_name_in_two_shards_is_refused_and_writes_nothing(tmp_path, split_state):
    """(d): the same name in two files. Editing one copy would leave the other, and a loader may read either."""
    shards = _split(split_state)
    shards[SHARD_NAMES[2]]["model.layers.0.mlp.experts.down_proj"] = split_state["model.layers.0.mlp.experts.down_proj"]
    split = _write_split(tmp_path / "split", shards)
    before = _snapshot(split)
    with pytest.raises(streaming.ShardError, match="more than one shard"):
        streambake.bake(str(split), _directions(), log=lambda _m: None)
    assert _snapshot(split) == before


def test_an_interrupted_bake_resumes_to_the_same_bytes_as_an_uninterrupted_one(tmp_path, split_state, monkeypatch):
    """Kill between shards: the first shard is done, the second is not. Resume must finish to the same bytes."""
    directions = _directions()
    uninterrupted = _write_split(tmp_path / "whole", _split(split_state))
    streambake.bake(str(uninterrupted), directions, log=lambda _m: None)

    interrupted = _write_split(tmp_path / "killed", _split(split_state))
    real_rewrite = streaming.rewrite_shard
    calls = {"n": 0}

    class Killed(BaseException):
        """Stands in for SIGKILL between two shards: nothing after it runs, and nothing catches it."""

    def kill_before_the_second_shard(path, edit, **kw):
        calls["n"] += 1
        if calls["n"] == 2:
            raise Killed
        return real_rewrite(path, edit, **kw)

    monkeypatch.setattr(streaming, "rewrite_shard", kill_before_the_second_shard)
    with pytest.raises(Killed):
        streambake.bake(str(interrupted), directions, log=lambda _m: None)
    assert (interrupted / streambake.PROGRESS_NAME).exists()
    monkeypatch.setattr(streaming, "rewrite_shard", real_rewrite)

    resumed = streambake.bake(str(interrupted), directions, log=lambda _m: None)
    assert resumed["resumed"] is True
    for shard in SHARD_NAMES:
        assert (interrupted / shard).read_bytes() == (uninterrupted / shard).read_bytes(), shard


DROPPED_WRITER = "model.layers.1.mlp.experts.down_proj"


def _dropping_one_writer(real_rewrite):
    """A rewrite whose edit skips one planned writer, the fault the bake's accounting exists to catch."""
    def rewrite(path, edit, **kw):
        def skipping(tensor, raw):
            if tensor.name == DROPPED_WRITER:
                return None
            return edit(tensor, raw)
        return real_rewrite(path, skipping, **kw)
    return rewrite


def test_a_skipped_planned_writer_is_refused_before_its_shard_is_committed_or_recorded(
        tmp_path, split_state, monkeypatch):
    """Found 2026-11-04: the shard was recorded done before the check that a planned writer was edited.

    The first run refused, and the second run then found the shard recorded and returned an empty
    success. The check now runs inside the rewrite, before the rename, so a refused shard is still the
    original file and is not recorded as done.
    """
    directions = _directions()
    split = _write_split(tmp_path / "split", _split(split_state))
    holder = next(s for s in SHARD_NAMES if DROPPED_WRITER in _shard_contents(split, s))
    before = hashlib.sha256((split / holder).read_bytes()).hexdigest()
    monkeypatch.setattr(streaming, "rewrite_shard", _dropping_one_writer(streaming.rewrite_shard))
    with pytest.raises(streaming.ShardError, match="planned but not replaced"):
        streambake.bake(str(split), directions, log=lambda _m: None)
    progress = json.loads((split / streambake.PROGRESS_NAME).read_text(encoding="utf-8"))
    assert holder not in progress["done"]
    assert hashlib.sha256((split / holder).read_bytes()).hexdigest() == before


def test_the_run_after_a_refused_shard_edits_it_and_reports_every_tensor(tmp_path, split_state, monkeypatch):
    directions = _directions()
    whole = _write_split(tmp_path / "whole", _split(split_state))
    streambake.bake(str(whole), directions, log=lambda _m: None)

    split = _write_split(tmp_path / "split", _split(split_state))
    real_rewrite = streaming.rewrite_shard
    monkeypatch.setattr(streaming, "rewrite_shard", _dropping_one_writer(real_rewrite))
    with pytest.raises(streaming.ShardError):
        streambake.bake(str(split), directions, log=lambda _m: None)
    monkeypatch.setattr(streaming, "rewrite_shard", real_rewrite)

    family = writers.family_for_model_type("gpt_oss")
    first_shard = SHARD_NAMES[0]
    done_by_the_refused_run = sum(
        writers.is_writer_tensor(n, family=family) for n in _shard_contents(split, first_shard))
    resumed = streambake.bake(str(split), directions, log=lambda _m: None)
    assert resumed["resumed"] is True
    assert resumed["shards"] == len(SHARD_NAMES) - 1
    assert resumed["tensors"] == 8 - done_by_the_refused_run
    for shard in SHARD_NAMES:
        assert (split / shard).read_bytes() == (whole / shard).read_bytes(), shard


def test_a_second_run_with_nothing_to_do_reports_the_real_tensor_count(tmp_path, split_state):
    directions = _directions()
    split = _write_split(tmp_path / "split", _split(split_state))
    first = streambake.bake(str(split), directions, log=lambda _m: None)
    again = streambake.bake(str(split), directions, log=lambda _m: None)
    assert first["tensors"] == 8
    assert again == {**again, "shards": 0, "tensors": 8, "resumed": True}


def test_a_no_work_resume_refuses_a_record_that_names_a_shard_not_in_the_checkpoint(tmp_path, split_state):
    directions = _directions()
    split = _write_split(tmp_path / "split", _split(split_state))
    streambake.bake(str(split), directions, log=lambda _m: None)
    path = split / streambake.PROGRESS_NAME
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["done"].append("model-99999-of-00003.safetensors")
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(streaming.ShardError, match="not in this checkpoint"):
        streambake.bake(str(split), directions, log=lambda _m: None)


def _shard_contents(folder, shard):
    return set(load_file(str(folder / shard)))


def test_a_refusal_from_the_shared_projection_reaches_the_streamed_bake_as_its_own_error(
    tmp_path, split_state, monkeypatch
):
    """The resident projection refuses by exiting. Through the streamed bake that must come out as StreamBakeError."""
    from senbonzakura import cli
    split = _write_split(tmp_path / "split", _split(split_state))

    def refuse(*_a, **_k):
        raise SystemExit("refusing to edit a fused expert stack: a stand-in refusal from the resident editor")

    monkeypatch.setattr(cli, "orthogonalize_np_", refuse)
    with pytest.raises(streambake.StreamBakeError, match="stand-in refusal") as info:
        streambake.bake(str(split), _directions(), log=lambda _m: None)
    assert isinstance(info.value.__cause__, SystemExit)


def test_a_kill_between_the_rename_and_the_record_resumes_to_the_same_bytes(tmp_path, split_state, monkeypatch):
    """A kill after a shard is renamed into place and before the bake records it done.

    The edited shard is on disk and the record does not say so. Resume must recognise the committed shard and
    not project it a second time, and the finished folder must match an uninterrupted bake byte for byte.
    """
    directions = _directions()
    whole = _write_split(tmp_path / "whole", _split(split_state))
    streambake.bake(str(whole), directions, log=lambda _m: None)

    split = _write_split(tmp_path / "split", _split(split_state))
    real_write = streambake.write_progress
    killed = {"done": False}

    class Killed(BaseException):
        """Stands in for SIGKILL in the window after the first rename and before its record is written."""

    def kill_before_the_first_record(out, doc):
        if "pending" not in doc and doc["done"] and not killed["done"]:
            killed["done"] = True
            raise Killed
        return real_write(out, doc)

    monkeypatch.setattr(streambake, "write_progress", kill_before_the_first_record)
    with pytest.raises(Killed):
        streambake.bake(str(split), directions, log=lambda _m: None)
    assert killed["done"]
    monkeypatch.setattr(streambake, "write_progress", real_write)

    streambake.bake(str(split), directions, log=lambda _m: None)
    for shard in SHARD_NAMES:
        assert (split / shard).read_bytes() == (whole / shard).read_bytes(), shard


def test_a_failed_temp_removal_is_reported_and_the_original_error_is_kept(tmp_path, monkeypatch):
    """A failed removal of the temp file used to be swallowed, so nothing said a temp file had been left behind."""
    import os
    shard = tmp_path / "s.safetensors"
    save_file({"a": torch.zeros(4)}, str(shard), metadata={"format": "pt"})
    real_unlink = os.unlink

    def refuse_the_temp_file(path, *args, **kwargs):
        if str(path).endswith(".rewriting"):
            raise PermissionError("device busy")
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(streaming.os, "unlink", refuse_the_temp_file)
    with pytest.warns(RuntimeWarning, match=r"\.rewriting"), \
            pytest.raises(streaming.ShardError, match="planned but not replaced") as info:
        streaming.rewrite_shard(str(shard), lambda _t, _raw: None, expect=frozenset({"not_in_this_shard"}))
    assert any("could not remove the temporary file" in note and ".rewriting" in note for note in info.value.__notes__)


def test_a_kill_after_the_intent_and_before_the_rename_resumes_to_the_same_bytes(tmp_path, split_state, monkeypatch):
    """The other side of the window: the intent is on record, the rename never happened, the shard is the original."""
    import os
    directions = _directions()
    whole = _write_split(tmp_path / "whole", _split(split_state))
    streambake.bake(str(whole), directions, log=lambda _m: None)

    split = _write_split(tmp_path / "split", _split(split_state))
    real_replace = os.replace
    killed = {"done": False}

    class Killed(BaseException):
        """Stands in for SIGKILL after the intent is recorded and before the rename."""

    def kill_before_the_first_rename(src, dst):
        if str(src).endswith(".rewriting") and not killed["done"]:
            killed["done"] = True
            raise Killed
        return real_replace(src, dst)

    monkeypatch.setattr(streaming.os, "replace", kill_before_the_first_rename)
    with pytest.raises(Killed):
        streambake.bake(str(split), directions, log=lambda _m: None)
    assert killed["done"]
    record = json.loads((split / streambake.PROGRESS_NAME).read_text(encoding="utf-8"))
    assert "pending" in record and record["done"] == []
    monkeypatch.setattr(streaming.os, "replace", real_replace)

    streambake.bake(str(split), directions, log=lambda _m: None)
    for shard in SHARD_NAMES:
        assert (split / shard).read_bytes() == (whole / shard).read_bytes(), shard
