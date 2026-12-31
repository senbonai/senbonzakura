# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Expanding a packed model when it is loaded, from a folder or a Hub name.

The checkpoints and the Hub cache are real files. Only the two calls that need the network (the
repository listing and the header read) and the download itself are stood in for.
"""
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_expand import affine_module, mlx_checkpoint, tiny_qwen3, words_of, write

from senbonzakura import autoexpand, cli, expand, modelload, streambake
from senbonzakura.autoexpand import ExpandRefusedError
from senbonzakura.quantcommon import QuantFormatError

transformers = pytest.importorskip("transformers")
hub = pytest.importorskip("huggingface_hub")

REPO = "someone/tiny-mlx"
SHA = "a" * 40


@pytest.fixture(autouse=True)
def unpacked(tmp_path, monkeypatch):
    folder = tmp_path / "unpacked"
    monkeypatch.setenv(modelload.UNPACK_DIR_ENV, str(folder))
    monkeypatch.setattr(hub.constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    return folder


def add_tokenizer(folder):
    tokenizers = pytest.importorskip("tokenizers")
    words = {"<pad>": 0, "<eos>": 1, "<unk>": 2, "hello": 3}
    raw = tokenizers.Tokenizer(tokenizers.models.WordLevel(words, unk_token="<unk>"))  # noqa: S106  (a vocabulary entry)
    raw.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    transformers.PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="<pad>", eos_token="<eos>",  # noqa: S106  (vocabulary entries)
                                         unk_token="<unk>").save_pretrained(folder)  # noqa: S106  (a vocabulary entry)


def broken(folder):
    tensors, _ = affine_module("m", 2, 64, 4, 64)
    return write(folder, tensors, {"model_type": "nope", "quantization": {"bits": 4, "group_size": 64}},
                 uint32=words_of(tensors))


@pytest.mark.parametrize(("config", "name"), [
    ({"quantization": {"bits": 4, "group_size": 64}}, "MLX 4 bit"),
    ({"model_type": "lfm2-vl"}, "MLX unquantised"),
    ({"quantization": {"bits": 4, "group_size": 16, "mode": "nvfp4"}}, "MLX nvfp4"),
    ({"quantization_config": {"quant_method": "modelopt", "quant_algo": "FP8"}}, "NVIDIA FP8"),
    ({"quantization_config": {"quant_method": "modelopt"}}, "NVIDIA ModelOpt"),
])
def test_the_format_is_named_in_words(config, name):
    assert autoexpand.format_name(config) == name


def test_a_folder_reports_its_need_and_is_expanded_once(tmp_path, unpacked):
    src, _ = mlx_checkpoint(tmp_path / "src")
    need = autoexpand.disk_need(str(src))
    assert need["size_bytes"] > 0
    assert need["free_bytes"] > 0
    assert not need["reused"]
    assert not unpacked.exists()

    lines = []
    made = autoexpand.expand_on_load(str(src), log=lines.append)
    assert f"{need['size_bytes'] / 1e9:.2f} GB on disk" in lines[0]
    assert made["folder"] == need["folder"]
    assert not made["reused"]
    assert os.path.isfile(os.path.join(made["folder"], expand.MARKER_NAME))

    lines = []
    again = autoexpand.expand_on_load(str(src), log=lines.append)
    assert again["reused"]
    assert "expanded earlier" in lines[0]


def test_touched_files_are_hashed_and_changed_ones_are_expanded_again(tmp_path):
    src, _ = mlx_checkpoint(tmp_path / "src")
    out = autoexpand.expand_on_load(str(src), log=lambda m: None)["folder"]
    os.utime(src / "model.safetensors", ns=(10**9, 10**9))
    assert autoexpand.disk_need(str(src))["reused"]
    marker = expand.read_marker(out)
    assert ["model.safetensors", (src / "model.safetensors").stat().st_size, 10**9] in marker["source_stat"]

    (src / "tokenizer_config.json").write_text('{"changed": true}')
    assert not autoexpand.disk_need(str(src))["reused"]
    made = autoexpand.expand_on_load(str(src), log=lambda m: None)
    assert made["folder"] == out
    assert not made["reused"]
    assert json.loads((Path(out) / "tokenizer_config.json").read_text()) == {"changed": True}


def test_a_folder_that_is_not_ours_is_never_replaced(tmp_path):
    src, _ = mlx_checkpoint(tmp_path / "src")
    out = autoexpand.unpack_folder(src)
    out.mkdir(parents=True)
    (out / "keep.txt").write_text("mine")
    with pytest.raises(ExpandRefusedError, match="already exists"):
        autoexpand.expand_on_load(str(src), log=lambda m: None)
    assert (out / "keep.txt").read_text() == "mine"


def test_too_little_room_refuses_before_writing(tmp_path, unpacked, monkeypatch):
    src, _ = mlx_checkpoint(tmp_path / "src")
    monkeypatch.setattr(autoexpand, "DISK_FLOOR_BYTES", 1 << 62)
    with pytest.raises(ExpandRefusedError, match=r"GB free at .*SENBONZAKURA_UNPACK_DIR"):
        autoexpand.expand_on_load(str(src), log=lambda m: None)
    assert not unpacked.exists()


def test_unreadable_free_space_is_said_and_not_refused(tmp_path, monkeypatch):
    src, _ = mlx_checkpoint(tmp_path / "src")
    monkeypatch.setattr(autoexpand, "free_bytes_for", lambda p: None)
    lines = []
    assert autoexpand.expand_on_load(str(src), log=lines.append)["free_bytes"] is None
    assert "free space could not be read" in lines[0]


def test_what_cannot_be_expanded_says_why(tmp_path):
    with pytest.raises(ExpandRefusedError, match="can't build"):
        autoexpand.disk_need(str(broken(tmp_path / "m")))
    w = torch.zeros(1, 16, dtype=torch.uint8)
    bad = write(tmp_path / "n", {"m.weight": w, "m.weight_scale": torch.tensor([[255]], dtype=torch.uint8)},
                {"quantization_config": {"quant_method": "modelopt"}})
    with pytest.raises(ExpandRefusedError, match=r"couldn't be expanded.*reserves as NaN"):
        autoexpand.expand_on_load(str(bad), log=lambda m: None)


def test_abandoned_partial_copies_are_swept_and_live_ones_kept(tmp_path, unpacked):
    src, _ = mlx_checkpoint(tmp_path / "src")
    out = autoexpand.unpack_folder(src)
    old, live = (out.parent / f"{out.name}.partial-{n}" for n in ("old", "live"))
    for folder in (old, live):
        folder.mkdir(parents=True)
        (folder / "x").write_text("x")
    os.utime(old / "x", (0, 0))
    os.utime(old, (0, 0))
    autoexpand.expand_on_load(str(src), log=lambda m: None)
    assert not old.exists()
    assert live.exists()


@pytest.mark.parametrize("finished", [True, False])
def test_losing_the_race_for_the_final_name(tmp_path, monkeypatch, finished):
    src, _ = mlx_checkpoint(tmp_path / "src")
    out = tmp_path / "out"

    def beaten(partial, target):
        if finished:
            shutil.copytree(partial, target)
        raise OSError("target is not empty")

    monkeypatch.setattr(expand.os, "replace", beaten)
    lines = []
    if finished:
        expand.convert(src, out, log=lines.append)
        assert any("another run finished" in line for line in lines)
    else:
        with pytest.raises(OSError, match="not empty"):
            expand.convert(src, out, log=lines.append)
    assert not list(tmp_path.glob("out.partial*"))


def test_a_copy_from_another_source_is_not_taken_for_this_one(tmp_path):
    src, _ = mlx_checkpoint(tmp_path / "src")
    assert expand.matching_copy(src, tmp_path / "nothing") is None
    other, _ = mlx_checkpoint(tmp_path / "other", bits=8)
    expand.convert(other, tmp_path / "out", log=lambda m: None)
    assert expand.matching_copy(src, tmp_path / "out") is None
    with pytest.raises(QuantFormatError, match="already exists"):
        expand.convert(src, tmp_path / "out", log=lambda m: None)


# ----------------------------------------------------------------------------- the loader

def test_the_loader_expands_a_packed_model_and_records_it(tmp_path, capsys):
    src, want = mlx_checkpoint(tmp_path / "src")
    add_tokenizer(src)
    model, tok = modelload.load_model_and_tokenizer(str(src), device="cpu", needs_chat_template=False)
    assert "expanded to bfloat16" in capsys.readouterr().err
    for name, value in want.items():
        assert torch.equal(model.state_dict()[name], value), name
    assert model.senbon_load["dequantised_from"] == "MLX 4 bit"
    assert model.senbon_load["precision"] == "bfloat16 dequantised from MLX 4 bit"
    assert model.senbon_load["format"] == "safetensors"
    assert model.senbon_expansion["size_bytes"] > 0
    assert model.config._name_or_path == model.senbon_expansion["folder"]
    assert tok.pad_token

    lines = []
    modelload.load_model_and_tokenizer(str(src), device="cpu", needs_chat_template=False, log=lines.append,
                                       forward_only=False)
    assert any("expanded earlier" in line for line in lines)


def test_the_loader_turns_a_refusal_into_one_sentence(tmp_path):
    with pytest.raises(SystemExit, match="can't build"):
        modelload.load_model_and_tokenizer(str(broken(tmp_path / "m")), device="cpu", log=lambda m: None)


# ----------------------------------------------------------------------------- a Hub name

class FakeHub:
    """A repository held in a folder, served into a real Hub cache layout."""

    def __init__(self, repo, monkeypatch):
        self.repo, self.asked = repo, []
        self.cache = hub.constants.HF_HUB_CACHE
        self.real = hub.snapshot_download
        monkeypatch.setattr(hub.HfApi, "model_info", self.model_info)
        monkeypatch.setattr(hub.HfApi, "get_safetensors_metadata", self.metadata)
        monkeypatch.setattr(hub, "snapshot_download", self.snapshot_download)
        monkeypatch.setattr(hub, "hf_hub_download", self.hf_hub_download)

    def files(self):
        return [p for p in sorted(self.repo.iterdir()) if p.is_file()]

    def model_info(self, model_id, **kwargs):
        siblings = [SimpleNamespace(rfilename=p.name, size=p.stat().st_size) for p in self.files()]
        siblings.append(SimpleNamespace(rfilename="onnx/model.onnx", size=10**12))
        return SimpleNamespace(sha=SHA, siblings=siblings)

    def metadata(self, model_id, **kwargs):
        raw = (self.repo / "model.safetensors").read_bytes()
        entries = json.loads(raw[8:8 + int.from_bytes(raw[:8], "little")])
        tensors = {name: SimpleNamespace(dtype=e["dtype"], shape=e["shape"])
                   for name, e in entries.items() if name != "__metadata__"}
        return SimpleNamespace(files_metadata={"model.safetensors": SimpleNamespace(tensors=tensors)})

    def snapshot(self, names):
        base = os.path.join(self.cache, "models--" + REPO.replace("/", "--"))
        folder = os.path.join(base, "snapshots", SHA)
        os.makedirs(folder, exist_ok=True)
        os.makedirs(os.path.join(base, "refs"), exist_ok=True)
        with open(os.path.join(base, "refs", "main"), "w") as fh:
            fh.write(SHA)
        for name in names:
            shutil.copyfile(self.repo / name, os.path.join(folder, name))
        return folder

    def snapshot_download(self, model_id, **kwargs):
        if kwargs.get("local_files_only"):
            return self.real(model_id, **kwargs)
        self.asked.append(kwargs["allow_patterns"])
        return self.snapshot([p.name for p in self.files()])

    def hf_hub_download(self, model_id, name, **kwargs):
        return os.path.join(self.snapshot([name]), name)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    src, _ = mlx_checkpoint(tmp_path / "repo")
    shutil.rmtree(src / ".cache")
    return FakeHub(src, monkeypatch)


def test_a_hub_name_is_sized_from_headers_then_downloaded_and_expanded(repo, unpacked):
    need = autoexpand.disk_need(REPO)
    assert "download_bytes" not in need
    assert need["size_bytes"] == expand.plan_conversion(repo.repo)["bytes"]
    assert not os.path.exists(repo.cache) or not list(Path(repo.cache).rglob("*.safetensors"))
    assert need["folder"] == str(unpacked)
    assert not repo.asked

    lines = []
    made = autoexpand.expand_on_load(REPO, log=lines.append)
    assert f"{need['size_bytes'] / 1e9:.2f} GB on disk" in lines[0]
    assert "download" not in lines[0]
    assert repo.asked == [list(autoexpand.HUB_FILES)]
    assert made["folder"].startswith(str(unpacked))
    assert os.path.isfile(os.path.join(made["folder"], "model.safetensors"))

    cached = autoexpand.disk_need(REPO, revision="main")
    assert cached["size_bytes"] == need["size_bytes"]
    assert cached["reused"]
    assert autoexpand.expand_on_load(REPO, log=lines.append)["reused"]
    assert len(repo.asked) == 1


def test_python_files_are_fetched_only_with_trust(repo):
    autoexpand.expand_on_load(REPO, trust_remote_code=True, log=lambda m: None)
    autoexpand.expand_on_load(REPO, trust_remote_code=True, log=lambda m: None)
    assert [patterns[-1] for patterns in repo.asked] == ["*.py", "*.py"]


def test_an_unreachable_hub_uses_the_cache_or_says_so(repo, monkeypatch):
    def offline(*args, **kwargs):
        raise ConnectionError("no network")

    monkeypatch.setattr(hub.HfApi, "model_info", offline)
    with pytest.raises(ExpandRefusedError, match=r"couldn't be reached.*no network"):
        autoexpand.disk_need(REPO)
    repo.snapshot([p.name for p in repo.files()])
    need = autoexpand.disk_need(REPO)
    assert need["size_bytes"] > 0


def test_a_repository_whose_headers_cannot_be_read_says_so(repo, monkeypatch):
    def unreadable(*args, **kwargs):
        raise hub.errors.NotASafetensorsRepoError("no safetensors here")

    monkeypatch.setattr(hub.HfApi, "get_safetensors_metadata", unreadable)
    with pytest.raises(ExpandRefusedError, match=r"couldn't be worked out.*no safetensors"):
        autoexpand.disk_need(REPO)


def test_a_config_that_names_nothing_transformers_knows_keeps_the_reason(repo, tmp_path):
    config = tiny_qwen3().to_dict()
    config.update(model_type="nope", quantization={"bits": 4, "group_size": 32}, architectures=[])
    (repo.repo / "config.json").write_text(json.dumps(config))
    with pytest.raises(ExpandRefusedError, match="can't build"):
        autoexpand.disk_need(REPO)


def test_the_room_check_counts_the_files_still_to_be_fetched(repo, monkeypatch):
    need = autoexpand.disk_need(REPO)
    packed = sum(p.stat().st_size for p in repo.files())
    floor = autoexpand.DISK_FLOOR_BYTES
    only_the_copy = int(need["size_bytes"] * autoexpand.DISK_MARGIN) + floor
    monkeypatch.setattr(autoexpand, "free_bytes_for", lambda p: only_the_copy + packed // 2)
    autoexpand.check_room(need)
    with pytest.raises(ExpandRefusedError, match="GB free at"):
        autoexpand.expand_on_load(REPO, log=lambda m: None)
    assert not repo.asked


# ----------------------------------------------------------------------------- what saves an edit

def test_a_save_copies_from_the_expanded_folder_not_the_packed_one(tmp_path):
    src, _ = mlx_checkpoint(tmp_path / "src")
    folder = autoexpand.expand_on_load(str(src), log=lambda m: None)["folder"]
    model = SimpleNamespace(config=SimpleNamespace(_name_or_path=folder))
    holder = SimpleNamespace(model=model, args=SimpleNamespace(model=str(src)))
    assert cli.Abliterator._local_source_dir(holder) == folder
    model.config._name_or_path = str(src)
    assert cli.Abliterator._local_source_dir(holder) == str(src)


def test_stream_bake_expands_a_packed_model_first(tmp_path):
    src, _ = mlx_checkpoint(tmp_path / "src")
    folder = streambake._expanded_if_packed(str(src))
    assert folder != str(src)
    assert streambake.EXPAND_MARKER == expand.MARKER_NAME
    out = streambake.prepare_output(folder, str(tmp_path / "out"), log=lambda m: None)
    assert not (out / expand.MARKER_NAME).exists()
    assert (out / "model.safetensors").exists()
    assert streambake._expanded_if_packed(folder) == folder
    assert streambake._expanded_if_packed(str(tmp_path / "nothing")) == str(tmp_path / "nothing")
    with pytest.raises(streambake.StreamBakeError, match="can't build"):
        streambake._expanded_if_packed(str(broken(tmp_path / "bad")))


def test_the_stream_bake_command_names_why_a_packed_model_is_refused(tmp_path):
    np = pytest.importorskip("numpy")
    stored = {streambake.DIRECTIONS_KEY: np.zeros((2, 1, 32), dtype="float32")}
    pytest.importorskip("safetensors.numpy").save_file(stored, str(tmp_path / "d.safetensors"))
    with pytest.raises(SystemExit, match="stream-bake:"):
        streambake.main(["--model", str(broken(tmp_path / "bad")), "--directions", str(tmp_path / "d.safetensors"),
                         "--out", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()
