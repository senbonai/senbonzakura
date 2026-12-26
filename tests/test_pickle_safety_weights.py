# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Every weights load asks for safetensors, and a folder without them is refused.

A `.bin` file is a pickle, and a pickle's `__reduce__` runs when it is opened. The booby-trapped
fixtures below write a marker file from their `__reduce__`, so a test can prove the pickle was
never opened by checking that the marker does not exist.
"""

import os
import pathlib
import re
import types

import pytest
import torch
import transformers

from senbonzakura import modelload, safeweights

REFUSED = "are only in the pickle (.bin) format, which can run code when it is opened"


def _write_marker(path):
    pathlib.Path(path).write_text("the pickle ran", encoding="utf-8")


class _Trap:
    """A pickle that writes `marker` when it is unpickled."""

    def __init__(self, marker):
        self.marker = str(marker)

    def __reduce__(self):
        return (_write_marker, (self.marker,))


class _Recorder:
    """Stands in for an Auto class and records the keyword arguments of `from_pretrained`."""

    def __init__(self, result="model"):
        self.calls = []
        self.result = result

    def from_pretrained(self, path, use_kernels=None, **kwargs):
        self.calls.append((path, kwargs))
        return self.result


def _tiny_config():
    return transformers.LlamaConfig(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    )


@pytest.fixture
def plain_stubs(monkeypatch, tiny_model, tiny_tok):
    """The shared loader with transformers swapped for recorders, as the modelload tests do."""
    monkeypatch.setattr(modelload, "_refuse_without_the_checker", lambda: None)
    monkeypatch.setattr(modelload, "_config_quantisation", lambda *a, **k: None)
    tok = _Recorder(tiny_tok)
    mod = _Recorder((tiny_model, {"missing_keys": []}))
    monkeypatch.setattr(modelload, "AutoTokenizer", tok)
    monkeypatch.setattr(modelload, "AutoModelForCausalLM", mod)
    monkeypatch.setattr(modelload, "AutoConfig", _Recorder(types.SimpleNamespace()))
    return mod


# ── the shared loader's call site ───────────────────────────────────────────────────────


def test_weight_loads_force_use_safetensors(plain_stubs):
    """The modelload site: the recording fake must see `use_safetensors=True`, from a plain id."""
    modelload.load_model_and_tokenizer("org/some-model", device="cpu")
    assert plain_stubs.calls, "the loader never asked for weights"
    for _path, kwargs in plain_stubs.calls:
        assert kwargs.get("use_safetensors") is True


# ── the helper ──────────────────────────────────────────────────────────────────────────


def test_caller_cannot_switch_safetensors_off():
    recorder = _Recorder()
    for value in (False, None, 0, "no"):
        with pytest.raises(ValueError, match="cannot be switched off"):
            safeweights.load_pretrained_model(recorder, "org/m", use_safetensors=value)
    assert recorder.calls == [], "a refused call must not reach from_pretrained"


def test_an_explicit_true_is_accepted_and_passed_once():
    recorder = _Recorder()
    assert safeweights.load_pretrained_model(recorder, "org/m", use_safetensors=True) == "model"
    assert recorder.calls == [("org/m", {"use_safetensors": True, "trust_remote_code": False})]


def test_a_folder_with_a_single_safetensors_file_is_not_refused(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"")
    recorder = _Recorder()
    safeweights.load_pretrained_model(recorder, str(tmp_path))
    assert recorder.calls == [(str(tmp_path), {"use_safetensors": True, "trust_remote_code": False})]


def test_a_sharded_safetensors_folder_is_not_refused(tmp_path):
    (tmp_path / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
    recorder = _Recorder()
    safeweights.load_pretrained_model(recorder, str(tmp_path))
    assert len(recorder.calls) == 1


def test_a_gguf_load_names_its_own_file_and_skips_the_folder_check(tmp_path):
    """A GGUF folder has no safetensors by design, and the GGUF path never reads them."""
    recorder = _Recorder()
    safeweights.load_pretrained_model(recorder, str(tmp_path), gguf_file="model.gguf")
    assert recorder.calls == [
        (str(tmp_path), {"gguf_file": "model.gguf", "use_safetensors": True, "trust_remote_code": False})]


def test_a_hub_id_is_left_to_transformers(tmp_path):
    """Not a folder on disk, so there is nothing to check here; transformers decides."""
    recorder = _Recorder()
    safeweights.load_pretrained_model(recorder, "org/some-model")
    assert recorder.calls == [("org/some-model", {"use_safetensors": True, "trust_remote_code": False})]


def test_bin_only_folder_refused_before_the_pickle_is_opened(tmp_path):
    """Booby-trapped `.bin`: its `__reduce__` would write the marker if it were unpickled."""
    _tiny_config().save_pretrained(tmp_path)
    marker = tmp_path / "marker.txt"
    torch.save(_Trap(marker), tmp_path / "pytorch_model.bin")

    with pytest.raises(safeweights.WeightsFormatError, match=re.escape(REFUSED)) as info:
        safeweights.load_pretrained_model(transformers.AutoModelForCausalLM, str(tmp_path))

    assert str(tmp_path) in str(info.value)
    assert not marker.exists(), "the .bin pickle was opened"


def test_bin_only_folder_never_reaches_torch_load(tmp_path, monkeypatch):
    torch.save({}, tmp_path / "pytorch_model.bin")
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("torch.load was called"))
    with pytest.raises(safeweights.WeightsFormatError, match=re.escape(REFUSED)):
        safeweights.load_pretrained_model(_Recorder(), str(tmp_path))


def test_safetensors_folder_loads_a_tiny_model(tmp_path):
    """The positive case, through real transformers: a tiny safetensors folder loads."""
    _tiny_config().save_pretrained(tmp_path)
    transformers.LlamaForCausalLM(_tiny_config()).save_pretrained(tmp_path)
    assert (tmp_path / "model.safetensors").is_file()

    model = safeweights.load_pretrained_model(transformers.AutoModelForCausalLM, str(tmp_path))

    assert isinstance(model, transformers.LlamaForCausalLM)


def test_refusal_sentence_names_the_folder_and_the_fix():
    sentence = safeweights.REFUSAL.format(path="/models/x")
    assert sentence.startswith("The weights in /models/x are only in the pickle (.bin) format")
    assert "safetensors" in sentence and "\n" not in sentence
    assert sentence.endswith("or save it again with save_pretrained(..., safe_serialization=True).")


def test_a_folder_with_no_weights_is_left_to_transformers_not_called_a_pickle(tmp_path):
    """No weights at all is not a pickle refusal; transformers reports the missing weights itself."""
    _tiny_config().save_pretrained(tmp_path)
    recorder = _Recorder()
    safeweights.load_pretrained_model(recorder, str(tmp_path))
    assert recorder.calls == [(str(tmp_path), {"use_safetensors": True, "trust_remote_code": False})]


def test_a_folder_with_a_pickle_and_a_safetensors_file_is_not_refused(tmp_path):
    (tmp_path / "pytorch_model.bin").write_bytes(b"")
    (tmp_path / "adapter.safetensors").write_bytes(b"")
    recorder = _Recorder()
    safeweights.load_pretrained_model(recorder, str(tmp_path))
    assert len(recorder.calls) == 1


def test_pickle_refusal_is_logged_with_the_file_name(tmp_path, caplog):
    (tmp_path / "pytorch_model.bin").write_bytes(b"")
    with caplog.at_level("WARNING", logger="senbonzakura.safeweights"), pytest.raises(safeweights.WeightsFormatError):
        safeweights.load_pretrained_model(_Recorder(), str(tmp_path))
    assert "pytorch_model.bin" in caplog.text



_OPEN_RESEARCH_SITES = {
    "audit_token_positions": "research/audit_token_positions.py",
    "measure_separation": "research/measure_separation.py",
    "inspect_model": "dev/inspect_model.py",
}


@pytest.mark.parametrize("site", sorted(_OPEN_RESEARCH_SITES))
def test_open_research_model_load_goes_through_the_safe_helper(site):
    """A research tool's model load is the shared helper, never a raw `from_pretrained`."""
    import ast

    path = pathlib.Path(__file__).resolve().parents[1] / "tools" / _OPEN_RESEARCH_SITES[site]
    tree = ast.parse(path.read_text(encoding="utf-8"))
    raw = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and node.func.attr == "from_pretrained" and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "AutoModelForCausalLM"
    ]
    helper = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        and node.func.id == "load_pretrained_model"
    ]
    assert raw == [], f"{site} still calls from_pretrained directly"
    assert len(helper) == 1, f"{site} should load its model once, through the helper"


class _Probe:
    """Records what the switch was while the load ran."""

    def __init__(self):
        self.seen = None

    def from_pretrained(self, path, use_kernels=None, **kwargs):
        self.seen = os.environ.get("DISABLE_SAFETENSORS_CONVERSION")
        return "model"


def test_hub_conversion_is_off_during_a_load_and_put_back_after(monkeypatch):
    monkeypatch.delenv("DISABLE_SAFETENSORS_CONVERSION", raising=False)
    probe = _Probe()
    assert safeweights.load_pretrained_model(probe, "org/m") == "model"
    assert probe.seen == "1"
    assert "DISABLE_SAFETENSORS_CONVERSION" not in os.environ


def test_a_previous_setting_is_restored_after_a_failed_load(monkeypatch):
    monkeypatch.setenv("DISABLE_SAFETENSORS_CONVERSION", "0")

    class Failing:
        @staticmethod
        def from_pretrained(_path, **_kwargs):
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        safeweights.load_pretrained_model(Failing, "org/m")
    assert os.environ["DISABLE_SAFETENSORS_CONVERSION"] == "0"


class _SwitchReader:
    """Asks transformers' own parser what it reads the Hub conversion switch as, during the load."""

    def __init__(self):
        self.reads = None

    def from_pretrained(self, path, use_kernels=None, **kwargs):
        self.reads = transformers.utils.is_env_variable_true("DISABLE_SAFETENSORS_CONVERSION")
        return "model"


def test_transformers_reads_the_hub_conversion_switch_as_on_during_a_load(monkeypatch):
    """Transformers skips its Hub conversion request when this parser says true (modeling_utils, the
    `can_auto_convert` test). The helper must make that parser say true while the load runs.
    """
    monkeypatch.delenv("DISABLE_SAFETENSORS_CONVERSION", raising=False)
    reader = _SwitchReader()
    safeweights.load_pretrained_model(reader, "org/m")
    assert reader.reads is True


def test_without_the_helper_transformers_reads_the_switch_as_off(monkeypatch):
    """The control: the same parser, outside the helper, says false, so the conversion request is possible."""
    monkeypatch.delenv("DISABLE_SAFETENSORS_CONVERSION", raising=False)
    reader = _SwitchReader()
    reader.from_pretrained("org/m")
    assert reader.reads is False
