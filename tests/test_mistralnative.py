# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""A Mistral native folder becomes a transformers folder that computes the same thing.

Each model is built tiny from its own transformers config, written out under Mistral's names with
the query and key rows interleaved, converted back, and compared by its outputs.
"""
import json

import pytest
import torch
import transformers
from safetensors.torch import load_file, save_file

from senbonzakura import mistralnative as mn

PARAMS = {"dim": 32, "n_layers": 2, "head_dim": 8, "hidden_dim": 48, "n_heads": 4, "n_kv_heads": 2,
          "rope_theta": 10000.0, "norm_eps": 1e-5, "vocab_size": 64, "max_position_embeddings": 128}
YARN = {"llama_4_scaling": {"original_max_position_embeddings": 64, "beta": 0.1},
        "yarn": {"original_max_position_embeddings": 64, "factor": 2, "apply_scale": False, "beta": 32, "alpha": 1}}
VISION = {"image_token_id": 10, "intermediate_size": 24, "num_hidden_layers": 1, "num_attention_heads": 2,
          "mm_projector_id": "patch_merge", "spatial_merge_size": 2, "hidden_size": 16, "num_channels": 3,
          "image_size": 28, "patch_size": 14, "rope_theta": 10000.0, "add_pre_mm_projector_layer_norm": True,
          "adapter_bias": False}


def _model(config):
    torch.manual_seed(0)
    conf = transformers.AutoConfig.for_model(**{k: v for k, v in config.items() if k != "architectures"})
    model = getattr(transformers, config["architectures"][0])(conf)
    return model.to(torch.bfloat16).eval()


def _interleave(weight, heads):
    rows, columns = weight.shape
    return weight.reshape(heads, 2, rows // heads // 2, columns).transpose(1, 2).reshape(rows, columns).contiguous()


def _key_on_disk(name, multimodal):
    return (name.replace("model.language_model.", "language_model.model.")
                .replace("model.vision_tower.", "vision_tower.")
                .replace("lm_head.", "language_model.lm_head." if multimodal else "lm_head.")
                .replace("model.multi_modal_projector.", "multi_modal_projector."))


def _native(folder, params, *, fp8=False, shards=1, tokenizer="tokenizer.json"):
    """Write `folder` as the native form of a tiny random model, and return that model's state."""
    config = mn.build_config(params)
    multimodal = config["model_type"] == "mistral3"
    state = {_key_on_disk(k, multimodal): v.detach().clone() for k, v in _model(config).state_dict().items()}
    native = {}
    for theirs, (ours, heads) in mn.expected_tensors(config).items():
        weight = state[ours]
        if heads:
            weight = _interleave(weight, heads)
        if fp8 and theirs.startswith("layers.") and theirs.split(".")[2] in ("attention", "feed_forward"):
            scale = (weight.float().abs().max() / 400).to(torch.bfloat16).float()
            packed = (weight.float() / scale).to(torch.float8_e4m3fn)
            state[ours] = (packed.float() * scale).to(torch.bfloat16)
            if heads:
                state[ours] = mn.reorder_rows(state[ours], heads)
            weight = packed
            base = theirs.rpartition(".")[0]
            native[f"{base}.qscale_weight"] = scale.to(torch.bfloat16)
            native[f"{base}.qscale_act"] = torch.tensor(1.0, dtype=torch.bfloat16)
            native[f"{base}_fake_quantizer.qscale_act"] = torch.tensor(1.0, dtype=torch.bfloat16)
        native[theirs] = weight.contiguous()
    folder.mkdir()
    (folder / "params.json").write_text(json.dumps(params), encoding="utf-8")
    names = sorted(native)
    for i in range(shards):
        file = "consolidated.safetensors" if shards == 1 else f"consolidated-{i + 1:05d}-of-{shards:05d}.safetensors"
        save_file({n: native[n] for n in names[i::shards]}, str(folder / file))
    if tokenizer:
        (folder / tokenizer).write_text("{}", encoding="utf-8")
    return state


def _written(out):
    state = {}
    for path in sorted(out.glob("*.safetensors")):
        state.update(load_file(str(path)))
    return state


@pytest.mark.parametrize(("extra", "architecture"), [
    ({}, "MistralForCausalLM"),
    (YARN, "Ministral3ForCausalLM"),
    ({**YARN, "tied_embeddings": True, "vision_encoder": VISION}, "Mistral3ForConditionalGeneration"),
    ({"vision_encoder": {**VISION, "adapter_bias": True}}, "Mistral3ForConditionalGeneration"),
])
def test_the_copy_loads_whole_and_computes_what_the_original_did(tmp_path, extra, architecture):
    params = {**PARAMS, **extra}
    state = _native(tmp_path / "native", params)
    assert mn.is_native(tmp_path / "native")
    report = mn.convert(tmp_path / "native", tmp_path / "out", log=lambda _m: None)
    assert report["reused"] is False
    assert not mn.is_native(tmp_path / "out")
    model, info = getattr(transformers, architecture).from_pretrained(tmp_path / "out", output_loading_info=True)
    assert not info["missing_keys"]
    assert not info["unexpected_keys"]
    config = mn.build_config(params)
    reference = _model(config)
    multimodal = config["model_type"] == "mistral3"
    reference.load_state_dict({k: state[_key_on_disk(k, multimodal)] for k in reference.state_dict()})
    reference.save_pretrained(tmp_path / "reference")
    original = getattr(transformers, architecture).from_pretrained(tmp_path / "reference")
    ids = torch.tensor([[1, 5, 9, 7, 3]])
    with torch.no_grad():
        assert torch.equal(model(input_ids=ids).logits, original(input_ids=ids).logits)


def test_every_tensor_comes_back_bit_for_bit_across_shards(tmp_path, monkeypatch):
    state = _native(tmp_path / "native", PARAMS, shards=2)
    monkeypatch.setattr(mn, "SHARD_BYTES", 4000)
    mn.convert(tmp_path / "native", tmp_path / "out", log=lambda _m: None)
    written = _written(tmp_path / "out")
    index = json.loads((tmp_path / "out" / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert set(written) == set(index["weight_map"])
    assert len(set(index["weight_map"].values())) > 1
    for name, value in written.items():
        assert torch.equal(value, state[name]), name


def test_fp8_weights_are_scaled_back_to_bfloat16(tmp_path):
    state = _native(tmp_path / "native", PARAMS, fp8=True)
    mn.convert(tmp_path / "native", tmp_path / "out", log=lambda _m: None)
    for name, value in _written(tmp_path / "out").items():
        assert value.dtype == torch.bfloat16
        assert torch.equal(value, state[name]), name


def test_fp8_without_its_scale_is_refused_and_leaves_nothing_behind(tmp_path):
    _native(tmp_path / "native", PARAMS, fp8=True)
    path = tmp_path / "native" / "consolidated.safetensors"
    tensors = {k: v for k, v in load_file(str(path)).items() if "qscale" not in k}
    save_file(tensors, str(path))
    with pytest.raises(mn.NativeFormatError, match="no scale"):
        mn.convert(tmp_path / "native", tmp_path / "out", log=lambda _m: None)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["native"]


def test_a_rerun_reuses_a_finished_copy_and_refuses_another(tmp_path):
    _native(tmp_path / "native", PARAMS)
    out = tmp_path / "out"
    mn.convert(tmp_path / "native", out, log=lambda _m: None)
    assert mn.convert(tmp_path / "native", out, log=lambda _m: None)["reused"] is True
    (out / mn.MARKER_NAME).write_text("not json", encoding="utf-8")
    with pytest.raises(mn.NativeFormatError, match="already exists"):
        mn.convert(tmp_path / "native", out, log=lambda _m: None)


def test_a_partial_folder_from_an_interrupted_run_is_replaced(tmp_path):
    _native(tmp_path / "native", PARAMS)
    partial = tmp_path / ("out" + mn.mxfp4.PARTIAL_SUFFIX)
    partial.mkdir()
    (partial / "stale").write_text("x", encoding="utf-8")
    mn.convert(tmp_path / "native", tmp_path / "out", log=lambda _m: None)
    assert not partial.exists()
    assert not (tmp_path / "out" / "stale").exists()


def test_the_command_converts_and_reports_a_refusal_plainly(tmp_path, capsys):
    _native(tmp_path / "native", PARAMS)
    assert mn.main([str(tmp_path / "native"), str(tmp_path / "out")]) == 0
    assert "wrote" in capsys.readouterr().out
    (tmp_path / "bare").mkdir()
    (tmp_path / "bare" / "tokenizer.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match=r"params\.json"):
        mn.main([str(tmp_path / "bare"), str(tmp_path / "other")])


def test_a_folder_with_only_the_tekken_tokenizer_says_what_to_add(tmp_path):
    _native(tmp_path / "native", PARAMS, tokenizer="tekken.json")
    with pytest.raises(mn.NativeFormatError, match=r"tokenizer\.json"):
        mn.convert(tmp_path / "native", tmp_path / "out")


@pytest.mark.parametrize(("change", "words"), [
    ({"moe": {"num_experts": 8}}, "moe"),
    ({"dim": "32"}, "'dim'"),
    ({"n_layers": 0}, "'n_layers'"),
    ({"norm_eps": None}, "'norm_eps'"),
    ({"llama_4_scaling": {"beta": 0.1}}, "without yarn"),
    ({"vision_encoder": {**VISION, "mm_projector_id": "other"}}, "vision tower"),
])
def test_parameters_it_cannot_honour_are_refused(change, words):
    with pytest.raises(mn.NativeFormatError, match=words):
        mn.build_config({**PARAMS, **change})


def test_an_unknown_key_that_is_null_changes_nothing():
    assert mn.build_config({**PARAMS, "q_lora_rank": None}) == mn.build_config(PARAMS)


def test_weights_that_do_not_match_the_parameters_are_refused(tmp_path):
    _native(tmp_path / "native", PARAMS)
    (tmp_path / "native" / "params.json").write_text(json.dumps({**PARAMS, "n_layers": 3}), encoding="utf-8")
    with pytest.raises(mn.NativeFormatError, match="missing"):
        mn.plan(tmp_path / "native")


@pytest.mark.parametrize(("body", "words"), [
    ("[]", "not a JSON object"), ("{", "no readable"), (" " * (mn.MAX_PARAMS_BYTES + 1), "over")])
def test_a_bad_params_file_is_refused(tmp_path, body, words):
    (tmp_path / "params.json").write_text(body, encoding="utf-8")
    with pytest.raises(mn.NativeFormatError, match=words):
        mn.read_params(tmp_path)


def test_a_broken_or_absent_weight_file_is_refused(tmp_path):
    (tmp_path / "params.json").write_text(json.dumps(PARAMS), encoding="utf-8")
    with pytest.raises(mn.NativeFormatError, match="no consolidated"):
        mn.plan(tmp_path)
    (tmp_path / "consolidated.safetensors").write_bytes(b"junk")
    with pytest.raises(mn.NativeFormatError, match="not a readable"):
        mn.plan(tmp_path)


def test_rows_that_cannot_be_split_between_the_heads_are_refused():
    with pytest.raises(mn.NativeFormatError, match="can't be split"):
        mn.reorder_rows(torch.zeros(6, 2), 2)
