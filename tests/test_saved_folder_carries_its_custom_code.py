# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
"""A saved folder whose config names custom code carries that code, or refuses loudly.

Found 2026-12-25: a saved LFM3 folder kept `auto_map` pointing at `configuration_lfm3.py` and
`modeling_lfm3.py` and did not carry the files, so anyone loading it with `trust_remote_code` hit
missing modules.
"""

import json

import pytest
from huggingface_hub import constants as hf_constants

from senbonzakura import unpackers

AUTO_MAP = {"AutoConfig": "configuration_lfm.Lfm3Config", "AutoModelForCausalLM": "modeling_lfm.Lfm3ForCausalLM"}


@pytest.fixture
def out(tmp_path):
    folder = tmp_path / "out"
    folder.mkdir()
    return folder


def _config(out, auto_map):
    (out / "config.json").write_text(json.dumps({"model_type": "lfm", "auto_map": auto_map}), encoding="utf-8")


def _source(tmp_path, files):
    folder = tmp_path / "source"
    folder.mkdir()
    for name in files:
        (folder / name).write_text(f"# {name}\n", encoding="utf-8")
    return folder


def test_the_code_files_the_config_names_are_copied_from_a_local_source(tmp_path, out):
    _config(out, AUTO_MAP)
    source = _source(tmp_path, ["configuration_lfm.py", "modeling_lfm.py", "unrelated.py"])
    unpackers.carry_sidecar(str(source), str(out))
    assert (out / "configuration_lfm.py").is_file() and (out / "modeling_lfm.py").is_file()
    assert not (out / "unrelated.py").exists()


def test_a_config_with_no_auto_map_carries_nothing(tmp_path, out):
    _config(out, None)
    unpackers.carry_sidecar(str(_source(tmp_path, [])), str(out))
    assert sorted(p.name for p in out.iterdir()) == ["config.json"]


def test_a_named_file_the_source_lacks_is_refused_by_name(tmp_path, out):
    _config(out, AUTO_MAP)
    source = _source(tmp_path, ["configuration_lfm.py"])
    with pytest.raises(unpackers.UnpackError, match=r"modeling_lfm.py"):
        unpackers.carry_sidecar(str(source), str(out))


def test_a_source_that_is_nowhere_to_be_found_is_refused_by_name(tmp_path, out):
    _config(out, AUTO_MAP)
    with pytest.raises(unpackers.UnpackError, match=r"configuration_lfm.py"):
        unpackers.carry_sidecar(str(tmp_path / "gone"), str(out))


def test_a_hub_id_is_read_from_its_cached_snapshot(tmp_path, out, monkeypatch):
    root = tmp_path / "hub"
    commit = "f72dfe953f534820b0cbbbff63b003fd2d43ced5"
    snap = root / "models--org--lfm" / "snapshots" / commit
    snap.mkdir(parents=True)
    (root / "models--org--lfm" / "refs").mkdir()
    (root / "models--org--lfm" / "refs" / "main").write_text(commit)
    (snap / "config.json").write_text("{}")
    (snap / "modeling_lfm.py").write_text("# code\n")
    (snap / "configuration_lfm.py").write_text("# code\n")
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(root))
    _config(out, AUTO_MAP)
    unpackers.carry_sidecar("org/lfm", str(out))
    assert (out / "modeling_lfm.py").read_text() == "# code\n"


def test_a_remote_repository_reference_is_refused_because_its_code_is_not_in_the_source(tmp_path, out):
    _config(out, {"AutoModelForCausalLM": "org/other--modeling_lfm.Lfm3ForCausalLM"})
    with pytest.raises(unpackers.UnpackError, match=r"modeling_lfm.py"):
        unpackers.carry_sidecar(str(_source(tmp_path, [])), str(out))
