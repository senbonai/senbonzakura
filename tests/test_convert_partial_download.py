# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
"""A partial download is named by its missing shard before any tensor check runs.

Found 2026-12-25: convert on a partial download reported a tied embedding error and did not name the shard
that was missing.
"""

import json

import pytest

from senbonzakura import convert


def _checkpoint(folder, names, present):
    folder.mkdir(parents=True, exist_ok=True)
    weight_map = {f"layer.{i}.weight": n for i, n in enumerate(names)}
    (folder / convert.INDEX_NAME).write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")
    for n in present:
        (folder / n).write_bytes(b"x")
    (folder / "config.json").write_text(json.dumps({"tie_word_embeddings": True}), encoding="utf-8")
    return folder


def test_missing_shards_are_listed_by_name(tmp_path):
    d = _checkpoint(tmp_path / "m", ["model-00001.safetensors", "model-00002.safetensors"], ["model-00001.safetensors"])
    assert convert.missing_shards(d) == ["model-00002.safetensors"]


def test_a_complete_or_unindexed_checkpoint_has_no_missing_shards(tmp_path):
    full = _checkpoint(tmp_path / "full", ["a.safetensors"], ["a.safetensors"])
    assert convert.missing_shards(full) == []
    bare = tmp_path / "bare"
    bare.mkdir()
    assert convert.missing_shards(bare) == []


def test_an_unreadable_index_is_refused_not_treated_as_empty(tmp_path):
    d = tmp_path / "broken"
    d.mkdir()
    (d / convert.INDEX_NAME).write_text("{not json", encoding="utf-8")
    with pytest.raises(convert.ConvertError, match="cannot be read as JSON"):
        convert.missing_shards(d)


def test_preflight_names_the_missing_shard_before_anything_else(tmp_path):
    d = _checkpoint(tmp_path / "partial", ["model-00001.safetensors", "model-00002.safetensors"],
                    ["model-00001.safetensors"])
    with pytest.raises(convert.ConvertError, match=r"model-00002.safetensors") as stop:
        convert.preflight(d, tmp_path / "out.gguf", force=False, skip_arch_check=True)
    assert "tied" not in str(stop.value) and "incomplete" in str(stop.value)
