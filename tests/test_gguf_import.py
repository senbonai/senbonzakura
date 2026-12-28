# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""GGUF unpacking, checked on tiny GGUF files written with llama.cpp's own `gguf` package.

Each model here is a few kilobytes, built from a seeded Hugging Face model whose weights are rounded to
bf16 first. Rounding first means a bf16 unpack returns exactly the numbers the model started with, so
the logits can be compared to within float32 noise. The GGUF is written the way llama.cpp's converter
writes it (names from `gguf`'s own table, and the rotary reorder for llama), so reading it back tests the
same inversion a real file needs. The real converter, on a real model, is in `test_gguf_import_roundtrip.py`.

No network: the base config is either beside the file or a stub fetch that returns a dict.
"""

import dataclasses
import gc
import json
import os
import re
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import transformers
from safetensors.torch import load_file

from senbonzakura import gguf_import as G
from senbonzakura import llamagguf
from senbonzakura import unpackers as U
from senbonzakura.gguf_import import DESIGNS, Design, GGUFImportError

# The tests patch the `gguf` module the unpack reads, so they import the one it will read: llama.cpp's vendored
# gguf-py when this checkout carries it, the PyPI package when it doesn't.
llamagguf.activate()
import gguf  # noqa: E402
from gguf import GGMLQuantizationType, LlamaFileType, quants  # noqa: E402

# --------------------------------------------------------------------------- building tiny files

_TOP = {
    "model.embed_tokens.weight": "token_embd.weight",
    "model.norm.weight": "output_norm.weight",
    "lm_head.weight": "output.weight",
}
_BLOCK = {
    "input_layernorm.weight": "attn_norm.weight",
    "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.q_proj.bias": "attn_q.bias",
    "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.k_proj.bias": "attn_k.bias",
    "self_attn.v_proj.weight": "attn_v.weight",
    "self_attn.v_proj.bias": "attn_v.bias",
    "self_attn.o_proj.weight": "attn_output.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "mlp.gate_proj.weight": "ffn_gate.weight",
    "mlp.up_proj.weight": "ffn_up.weight",
    "mlp.down_proj.weight": "ffn_down.weight",
}


def _qwen_config():
    return transformers.Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=True,
    )


def _llama_config():
    return transformers.LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )


def _tiny(kind="qwen2", seed=0):
    """A seeded tiny model with every weight already at bf16, so the bf16 unpack loses nothing."""
    torch.manual_seed(seed)
    model = (
        transformers.Qwen2ForCausalLM(_qwen_config())
        if kind == "qwen2"
        else transformers.LlamaForCausalLM(_llama_config())
    )
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(p.to(torch.bfloat16).float())
    return model.eval()


def _gguf_name(hf):
    if hf in _TOP:
        return _TOP[hf]
    match = re.fullmatch(r"model\.layers\.(\d+)\.(.+)", hf)
    return f"blk.{match.group(1)}.{_BLOCK[match.group(2)]}"


def _llama_permute(w, heads):
    """llama.cpp's rotary reorder of a query or key weight (its `LlamaModel.permute`)."""
    return w.reshape(heads, 2, w.shape[0] // heads // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def write_gguf(
    path,
    model,
    *,
    quant=None,
    drop=(),
    extra=(),
    arch="qwen2",
    norm_shift=0.0,
    base_repo=None,
    chat_template=None,
    file_type=None,
    split=0,
):
    """`model`'s weights as a GGUF in llama.cpp's names, the way its converter writes them.

    split N writes the tensors N to a file, as `gguf-split` does: `name-00001-of-0000M.gguf` and so on,
    and no `name.gguf`.

    quant "Q8_0" quantises every tensor whose last axis is a multiple of 32 and keeps the rest at 32 bit,
    which is what llama.cpp does. norm_shift adds a constant to every norm, as a converter that adds one
    does. drop omits Hugging Face names, to make a file that is short of a tensor.
    """
    cfg = model.config
    writer = gguf.GGUFWriter(str(path), arch, split_max_tensors=split)
    writer.add_block_count(cfg.num_hidden_layers)
    writer.add_context_length(cfg.max_position_embeddings)
    writer.add_embedding_length(cfg.hidden_size)
    writer.add_feed_forward_length(cfg.intermediate_size)
    writer.add_head_count(cfg.num_attention_heads)
    writer.add_head_count_kv(cfg.num_key_value_heads)
    writer.add_layer_norm_rms_eps(cfg.rms_norm_eps)
    writer.add_rope_freq_base(10000.0)
    writer.add_file_type(
        file_type if file_type is not None else (LlamaFileType.MOSTLY_Q8_0 if quant else LlamaFileType.ALL_F32)
    )
    if base_repo:
        writer.add_string("general.base_model.0.repo_url", f"https://huggingface.co/{base_repo}")
    if chat_template:
        writer.add_chat_template(chat_template)
    state = model.state_dict()
    for hf, value in state.items():
        if hf in drop or (hf == "lm_head.weight" and cfg.tie_word_embeddings):
            continue
        name = _gguf_name(hf)
        arr = value.float().numpy().copy()
        if name.endswith("norm.weight"):
            arr = arr + norm_shift
        if arch == "llama" and name.endswith(("attn_q.weight", "attn_k.weight")):
            heads = cfg.num_attention_heads if name.endswith("attn_q.weight") else cfg.num_key_value_heads
            arr = _llama_permute(arr, heads)
        if quant == "Q8_0" and arr.shape[-1] % 32 == 0:
            writer.add_tensor(
                name, quants.quantize(arr, GGMLQuantizationType.Q8_0), raw_dtype=GGMLQuantizationType.Q8_0
            )
        else:
            writer.add_tensor(name, arr)
    for name, arr in extra:
        writer.add_tensor(name, arr)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def _model_dir(tmp_path):
    folder = tmp_path / "src"
    folder.mkdir(exist_ok=True)
    return folder


def _unpack(path, tmp_path, **options):
    out = tmp_path / "unpacked"
    record = G.convert(str(path), str(out), fetch=None, **options)
    return out, record


def _logits(model, ids):
    with torch.no_grad():
        return model(input_ids=ids).logits.float()


IDS = torch.tensor([[1, 5, 9, 13, 2, 40]])


def _fake_reader(fields=None, tensors=()):
    """A reader stand-in carrying only what the small helpers read: metadata fields and tensor names."""
    return SimpleNamespace(
        fields={k: SimpleNamespace(contents=lambda v=v: v) for k, v in (fields or {}).items()}, tensors=list(tensors)
    )


# --------------------------------------------------------------------------- round trips, fast


def test_an_f32_qwen_gguf_unpacks_to_a_model_that_gives_the_same_logits(tmp_path):
    """The whole path on a file with no quantisation: names, shapes, tying and the config all have to be right
    for the logits to agree, so this one test covers most of the reader at once.
    """
    model = _tiny("qwen2")
    gguf_path = write_gguf(_model_dir(tmp_path) / "tiny-F32.gguf", model)
    out, record = _unpack(gguf_path, tmp_path)
    loaded, info = transformers.AutoModelForCausalLM.from_pretrained(
        str(out), dtype=torch.float32, output_loading_info=True
    )
    assert not info["missing_keys"] and not info["unexpected_keys"]
    assert (record["format"], record["quant"], record["squeezed"]) == ("gguf", "F32", [])
    assert record["tensors"] == len(model.state_dict()) - 1  # the tied output head is stored once
    assert torch.allclose(_logits(loaded, IDS), _logits(model, IDS), atol=1e-5)


def test_a_llama_gguf_with_its_rotary_reorder_undone_gives_the_same_logits(tmp_path):
    """llama.cpp reorders the query and key rows for its own rotary layout. Undoing that reorder is the only
    thing that makes a llama file's attention come out right, so the logits are the proof.
    """
    model = _tiny("llama")
    gguf_path = write_gguf(_model_dir(tmp_path) / "tiny-llama-F32.gguf", model, arch="llama")
    out, record = _unpack(gguf_path, tmp_path)
    loaded = transformers.AutoModelForCausalLM.from_pretrained(str(out), dtype=torch.float32)
    assert record["format"] == "gguf"
    assert torch.allclose(_logits(loaded, IDS), _logits(model, IDS), atol=1e-5)


def test_a_q8_0_gguf_unpacks_to_exactly_the_numbers_it_stores(tmp_path):
    """A quantised file can't be undone to the original, but it must come out as exactly what the file holds.
    The reference is the quantise then dequantise round trip, cast to bf16, for every quantised tensor.
    """
    model = _tiny("qwen2")
    gguf_path = write_gguf(_model_dir(tmp_path) / "tiny-Q8_0.gguf", model, quant="Q8_0")
    out, record = _unpack(gguf_path, tmp_path)
    assert (record["quant"], record["squeezed"]) == ("Q8_0", ["Q8_0"])
    weights = load_file(str(out / "model-00001-of-00001.safetensors"))
    state = model.state_dict()
    for hf in ("model.embed_tokens.weight", "model.layers.0.mlp.up_proj.weight", "model.norm.weight"):
        arr = state[hf].float().numpy()
        stored = quants.dequantize(quants.quantize(arr, GGMLQuantizationType.Q8_0), GGMLQuantizationType.Q8_0)
        assert weights[hf].dtype == torch.bfloat16
        assert torch.equal(weights[hf].float(), torch.from_numpy(stored).to(torch.bfloat16).float()), hf


def test_the_unpacked_folder_is_marked_and_its_sidecar_matches_the_record(tmp_path):
    gguf_path = write_gguf(_model_dir(tmp_path) / "m.gguf", _tiny("qwen2"))
    out, record = _unpack(gguf_path, tmp_path)
    assert U.read_sidecar(out) == record
    assert record["source"] == "m.gguf" and record["dtype"] == "bfloat16" and record["notes"] == []


def test_the_unpacked_shard_names_are_listed_in_the_index(tmp_path):
    gguf_path = write_gguf(_model_dir(tmp_path) / "m.gguf", _tiny("qwen2"))
    out, _record = _unpack(gguf_path, tmp_path)
    index = json.loads((out / "model.safetensors.index.json").read_text())
    assert set(index["weight_map"].values()) == {"model-00001-of-00001.safetensors"}
    assert "lm_head.weight" not in index["weight_map"]


def test_a_tokeniser_that_cannot_be_rebuilt_or_copied_is_said_in_the_record(tmp_path):
    """With no tokeniser metadata in the file and none beside it, the model still unpacks, and the record says
    why it has no tokeniser. Silence here would look like a finished folder that can't be used.
    """
    gguf_path = write_gguf(_model_dir(tmp_path) / "m.gguf", _tiny("qwen2"))
    _out, record = _unpack(gguf_path, tmp_path)
    assert record["tokeniser"].startswith("its tokeniser couldn't be rebuilt from the GGUF (")
    assert record["tokeniser"].endswith("and none sits beside it")


def test_the_tokeniser_files_beside_the_gguf_are_copied_when_the_file_cannot_rebuild_one(tmp_path):
    src = _model_dir(tmp_path)
    gguf_path = write_gguf(src / "m.gguf", _tiny("qwen2"), chat_template="{{ messages }}")
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja"):
        (src / name).write_text("{}", encoding="utf-8")
    G.convert(str(gguf_path), str(tmp_path / "unpacked"), fetch=None, beside=str(src))
    record = U.read_sidecar(tmp_path / "unpacked")
    assert record["tokeniser"] is None
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        assert (tmp_path / "unpacked" / name).exists()
    # the template in the GGUF is written only when the copy hasn't already supplied one
    assert (tmp_path / "unpacked" / "chat_template.jinja").read_text(encoding="utf-8") == "{}"


def test_only_the_tokeniser_json_beside_the_gguf_is_copied_when_it_is_the_only_file(tmp_path):
    """A folder with a tokeniser.json and none of the other tokeniser files copies just that one."""
    src = _model_dir(tmp_path)
    gguf_path = write_gguf(src / "m.gguf", _tiny("qwen2"))
    (src / "tokenizer.json").write_text("{}", encoding="utf-8")
    G.convert(str(gguf_path), str(tmp_path / "unpacked"), fetch=None, beside=str(src))
    assert sorted(p.name for p in (tmp_path / "unpacked").iterdir() if p.name.startswith("tokenizer")) == [
        "tokenizer.json"
    ]


def test_a_chat_template_in_the_gguf_is_written_beside_the_weights(tmp_path):
    gguf_path = write_gguf(_model_dir(tmp_path) / "m.gguf", _tiny("qwen2"), chat_template="{{ messages }}")
    out, _record = _unpack(gguf_path, tmp_path)
    assert (out / "chat_template.jinja").read_text(encoding="utf-8") == "{{ messages }}"


def test_a_tokeniser_that_cannot_be_rebuilt_and_nothing_beside_it_is_said_so(tmp_path):
    src = _model_dir(tmp_path)
    gguf_path = write_gguf(src / "m.gguf", _tiny("qwen2"))
    found = G.plan(str(gguf_path), fetch=None)
    folder = tmp_path / "x"
    folder.mkdir()
    why = G.extras(found, str(folder), beside=str(tmp_path / "nowhere"))
    assert "none sits beside it" in why


# --------------------------------------------------------------------------- refusals on the file itself


def test_a_file_that_is_not_a_gguf_is_refused_with_its_name(tmp_path):
    bad = _model_dir(tmp_path) / "junk.gguf"
    bad.write_bytes(b"not a model at all, just text" * 4)
    with pytest.raises(GGUFImportError, match=r"junk.gguf isn't a GGUF file this can read"):
        G.plan(str(bad), fetch=None)


def test_a_lora_adapter_is_refused_because_it_is_an_edit_not_a_model(tmp_path):
    path = _model_dir(tmp_path) / "lora.gguf"
    write_gguf(path, _tiny("qwen2"), extra=())
    _rewrite_type(path, "general.type", "adapter")
    with pytest.raises(GGUFImportError, match="is a LoRA adapter"):
        G.plan(str(path), fetch=None)


def test_a_vision_tower_file_is_refused_because_text_measuring_does_not_read_it(tmp_path):
    path = _model_dir(tmp_path) / "mmproj.gguf"
    write_gguf(path, _tiny("qwen2"))
    _rewrite_type(path, "general.type", "mmproj")
    with pytest.raises(GGUFImportError, match="holds only the vision add on"):
        G.plan(str(path), fetch=None)


def _rewrite_type(path, key, value):
    """Change one string metadata value in place, by rebuilding the file's header with the new value.

    The writer has no way to declare a file an adapter or a vision tower, so this reads the file back with
    the reader, and writes it again with that one field replaced.
    """
    arch, fields, tensors = _read_back(path)
    writer = gguf.GGUFWriter(str(path) + ".tmp", arch)
    for name, kind, kept in fields:
        if name == key:
            writer.add_string(key, value)
        elif kind == gguf.GGUFValueType.STRING:
            writer.add_string(name, kept)
        elif kind == gguf.GGUFValueType.UINT32:
            writer.add_uint32(name, kept)
        elif kind == gguf.GGUFValueType.FLOAT32:
            writer.add_float32(name, kept)
    if key not in {name for name, _kind, _kept in fields}:
        writer.add_string(key, value)
    for name, data in tensors:
        writer.add_tensor(name, data)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    # The reader maps the old file, and Windows refuses to replace a file that is still mapped, so everything it held
    # was copied out above and the reader went out of scope with the helper that made it.
    os.replace(str(path) + ".tmp", str(path))


def _read_back(path):
    """The architecture, the metadata worth keeping and the tensors of a GGUF, all copied out of its mapping."""
    reader = gguf.GGUFReader(str(path))
    arch = str(reader.fields["general.architecture"].contents())
    fields = []
    for name, item in reader.fields.items():
        if name in ("general.architecture", "GGUF.version", "GGUF.tensor_count", "GGUF.kv_count"):
            continue
        kind = item.types[0]
        if name.startswith(("general.", "qwen2.", "tokenizer.")) and kind in (
                gguf.GGUFValueType.STRING, gguf.GGUFValueType.UINT32, gguf.GGUFValueType.FLOAT32):
            fields.append((name, kind, item.contents()))
    tensors = [(tensor.name, np.array(tensor.data)) for tensor in reader.tensors]
    del reader
    gc.collect()
    return arch, fields, tensors


def test_a_gguf_of_an_unknown_design_is_refused_naming_the_design(tmp_path):
    path = _model_dir(tmp_path) / "unknown.gguf"
    writer = gguf.GGUFWriter(str(path), "not-a-design")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    with pytest.raises(GGUFImportError, match="holds a model of the not-a-design design"):
        G.plan(str(path), fetch=None)


def _gemma4_header(path, shared_layers=None):
    writer = gguf.GGUFWriter(str(path), "gemma4")
    if shared_layers is not None:
        writer.add_uint32("gemma4.attention.shared_kv_layers", shared_layers)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def test_a_gemma4_gguf_whose_layers_share_keys_and_values_is_refused_before_any_weight(tmp_path):
    path = _gemma4_header(_model_dir(tmp_path) / "shared.gguf", shared_layers=18)
    with pytest.raises(GGUFImportError, match="18 of its layers reuse another layer's keys and values") as refusal:
        G.plan(str(path), fetch=None)
    assert "random numbers" in str(refusal.value) and "llama.cpp route" in str(refusal.value)


def test_a_gemma4_gguf_with_no_shared_layers_is_not_refused_as_sharing(tmp_path):
    path = _gemma4_header(_model_dir(tmp_path) / "plain.gguf", shared_layers=0)
    with pytest.raises(GGUFImportError) as refusal:
        G.plan(str(path), fetch=None)
    assert "reuse another layer" not in str(refusal.value)


@pytest.mark.parametrize(("architecture", "shared", "sharing"), [
    ("gemma4", 18, True),
    ("gemma4", 1, True),
    ("gemma4", 0, False),
    ("gemma4", None, False),
    ("gemma4", "18", True),
    ("gemma4", 1.5, True),
    ("gemma4", True, True),
    ("gemma3n", 18, False),
    ("llama", 18, False),
])
def test_only_the_listed_designs_share_keys_and_a_value_that_is_not_a_whole_number_counts_as_sharing(
        architecture, shared, sharing):
    assert G.shares_kv(architecture, shared) is sharing


def test_a_gemma4_header_that_shares_layers_is_not_supported_and_one_that_does_not_is_still_native():
    assert G.supported("gemma4", {"gemma4.attention.shared_kv_layers": 18}) is False
    assert G.supported("gemma4", {"gemma4.attention.shared_kv_layers": 0}) is True
    assert G.supported("gemma4", None) is True and G.supported("gemma4") is True


def test_a_quant_type_the_installed_gguf_cannot_unpack_is_refused_before_any_weight(tmp_path, monkeypatch):
    gguf_path = write_gguf(_model_dir(tmp_path) / "q.gguf", _tiny("qwen2"), quant="Q8_0")
    monkeypatch.setattr(quants, "_type_traits", [])
    with pytest.raises(GGUFImportError, match="can't unpack the Q8_0 quant type"):
        G.plan(str(gguf_path), fetch=None)


def test_a_gguf_package_that_does_not_say_what_it_can_unpack_is_not_refused_for_that(tmp_path, monkeypatch):
    """Older packages have no quant table at all; the check must then pass the file on rather than refuse."""
    gguf_path = write_gguf(_model_dir(tmp_path) / "q.gguf", _tiny("qwen2"), quant="Q8_0")
    monkeypatch.delattr(quants, "_type_traits")
    assert G.plan(str(gguf_path), fetch=None).squeezed == ["Q8_0"]


def test_a_gguf_short_of_one_tensor_names_that_tensor(tmp_path):
    src = _model_dir(tmp_path)
    path = write_gguf(src / "short.gguf", _tiny("qwen2"), drop=("model.layers.1.mlp.down_proj.weight",))
    with pytest.raises(
        GGUFImportError,
        match=r"doesn't hold every tensor the model needs: "
        r"model.layers.1.mlp.down_proj.weight$",
    ):
        G.plan(str(path), fetch=None)


def test_a_gguf_short_of_many_tensors_names_five_and_counts_the_rest(tmp_path):
    src = _model_dir(tmp_path)
    drop = tuple(f"model.layers.{i}.mlp.{p}_proj.weight" for i in (0, 1) for p in ("gate", "up", "down"))
    path = write_gguf(src / "short.gguf", _tiny("qwen2"), drop=drop)
    with pytest.raises(GGUFImportError, match=r"and 1 more$"):
        G.plan(str(path), fetch=None)


def test_a_tensor_held_twice_in_the_gguf_means_the_file_is_not_one_model(tmp_path, monkeypatch):
    path = write_gguf(_model_dir(tmp_path) / "twice.gguf", _tiny("qwen2"))
    monkeypatch.setattr(G, "hf_name", lambda gguf_name, inverse, design, expected: "model.norm.weight")
    with pytest.raises(GGUFImportError, match="is held twice in the GGUF"):
        G.plan(str(path), fetch=None)


def test_a_file_that_is_not_readable_as_a_gguf_at_plan_time_is_refused(tmp_path, monkeypatch):
    """`_reader` converts the reader's own exceptions into a refusal naming the file."""
    path = _model_dir(tmp_path) / "broken.gguf"
    path.write_bytes(b"GGUF" + b"\x00" * 8)

    def boom(_path):
        raise ValueError("bad magic")

    monkeypatch.setattr(gguf, "GGUFReader", boom)
    with pytest.raises(GGUFImportError, match=r"broken\.gguf isn't a GGUF file this can read \(bad magic\)"):
        G._reader(str(path))


# --------------------------------------------------------------------------- the design table


def test_a_design_transformers_reads_itself_is_left_to_transformers():
    assert G.native("qwen2") is True
    assert G.native("muse-glimmer") is False


def test_the_native_check_spells_the_moe_designs_the_way_transformers_does():
    from transformers.integrations.ggml import GGUF_CONFIG_MAPPING

    assert G.native("qwen2moe") == ("qwen2_moe" in GGUF_CONFIG_MAPPING)
    assert G.native("gpt-oss") == ("gpt_oss" in GGUF_CONFIG_MAPPING)


def test_a_design_this_tool_rebuilds_is_supported_and_an_unknown_one_is_not():
    assert G.supported("muse-glimmer") and G.supported("llama")
    assert not G.supported("no-such-design")
    assert "no-such-design" in G.unsupported_reason("no-such-design")
    assert "unnamed" in G.unsupported_reason("")


def test_an_unknown_architecture_is_refused_by_the_gguf_package_with_a_way_out():
    with pytest.raises(GGUFImportError, match=r"doesn't know the no-such-design design"):
        G._arch_enum("no-such-design")


def test_an_unknown_design_says_whether_the_pinned_gguf_py_or_a_plain_install_was_asked(monkeypatch):
    from senbonzakura import llamagguf

    monkeypatch.setattr(llamagguf, "source", lambda: "vendored")
    with pytest.raises(GGUFImportError, match=r"llama.cpp, at the version this tool carries, doesn't know"):
        G._arch_enum("no-such-design")
    monkeypatch.setattr(llamagguf, "source", lambda: "installed")
    with pytest.raises(GGUFImportError, match=r"doesn't carry llama.cpp's gguf-py.*Reinstall"):
        G._arch_enum("no-such-design")


def test_the_gguf_tensor_names_for_a_design_are_inverted_to_hugging_face_names():
    inverse = G.inverse_names("qwen2", 2)
    assert "model.layers.0.self_attn.q_proj" in inverse["blk.0.attn_q"]
    assert "model.embed_tokens" in inverse["token_embd"]


def test_a_gguf_name_with_one_place_in_the_model_is_placed_there():
    inverse = {"blk.0.attn_q": ["model.layers.0.self_attn.q_proj"]}
    expected = {"model.layers.0.self_attn.q_proj.weight": (32, 32)}
    assert (
        G.hf_name("blk.0.attn_q.weight", inverse, Design("qwen2"), expected) == "model.layers.0.self_attn.q_proj.weight"
    )


def test_a_gguf_name_with_no_place_in_the_model_is_refused_not_guessed():
    with pytest.raises(GGUFImportError, match="has no place in the Hugging Face model"):
        G.hf_name("blk.0.attn_q.weight", {}, Design("qwen2"), {})


def test_a_gguf_name_that_could_be_two_places_is_refused_not_guessed():
    inverse = {"x": ["model.a", "model.b"]}
    expected = {"model.a.weight": (1,), "model.b.weight": (1,)}
    with pytest.raises(GGUFImportError, match="could be any of"):
        G.hf_name("x.weight", inverse, Design("qwen2"), expected)


def test_a_multimodal_design_places_its_text_model_one_level_down():
    """muse-glimmer's text model sits under `model.language_model.`; the placement must find it there."""
    inverse = {"blk.0.attn_q": ["model.layers.0.self_attn.q_proj"]}
    expected = {"model.language_model.layers.0.self_attn.q_proj.weight": (1,)}
    design = DESIGNS["muse-glimmer"]
    assert (
        G.hf_name("blk.0.attn_q.weight", inverse, design, expected)
        == "model.language_model.layers.0.self_attn.q_proj.weight"
    )


def test_the_name_helpers_split_a_suffix_and_find_the_kind_of_a_block_tensor():
    assert G._split("blk.0.attn_q.weight") == ("blk.0.attn_q", ".weight")
    assert G._split("blk.0.attn_q.bias") == ("blk.0.attn_q", ".bias")
    assert G._split("rope_freqs") == ("rope_freqs", "")
    assert G._kind("blk.3.attn_q") == "attn_q"
    assert G._kind("token_embd") == "token_embd"
    assert G._kind("blk") == "blk"


def test_a_muse_glimmer_design_keeps_its_shift_and_its_absent_vision_modules():
    design = DESIGNS["muse-glimmer"]
    assert design.shift == (("layernorm.weight", 1.0),)
    assert design.absent and all("vision" in p or "projection" in p or "adapter" in p for p in design.absent)


def test_a_design_whose_absent_modules_are_not_vision_or_audio_is_refused(tmp_path, monkeypatch):
    path = write_gguf(_model_dir(tmp_path) / "m.gguf", _tiny("qwen2"))
    monkeypatch.setitem(DESIGNS, "qwen2", Design("qwen2", absent=("model.layers.0.",)))
    with pytest.raises(U.UnpackError, match="can't be declared absent"):
        G.plan(str(path), fetch=None)


# --------------------------------------------------------------------------- metadata and settings


def test_the_quant_label_is_read_from_the_file_type_and_none_when_absent_or_not_a_number():
    assert G.quant_type(_fake_reader({"general.file_type": 7})) == "Q8_0"
    assert G.quant_type(_fake_reader({"general.file_type": "x"})) is None
    assert G.quant_type(_fake_reader({})) is None


def test_a_field_is_its_value_or_the_default_when_the_file_does_not_record_it():
    reader = _fake_reader({"a.b": 3})
    assert G.field(reader, "a.b") == 3
    assert G.field(reader, "missing", "fallback") == "fallback"


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({"general.type": "adapter"}, "adapter"),
        ({"adapter.type": "lora"}, "adapter"),
        ({"general.type": "mmproj"}, "mmproj"),
        ({"general.type": "clip-vision"}, "mmproj"),
        ({"general.architecture": "clip"}, "mmproj"),
        ({"general.architecture": "qwen2"}, "model"),
        ({}, "model"),
    ],
)
def test_a_file_is_a_model_an_adapter_or_a_vision_tower_from_its_metadata(fields, expected):
    assert G.kind_of(_fake_reader(fields)) == expected


def test_the_refusal_sentence_is_only_for_a_file_that_is_not_a_whole_model():
    assert G.refusal_for_kind("m.gguf", "model") is None
    assert "LoRA adapter" in G.refusal_for_kind("m.gguf", "adapter")
    assert "vision add on" in G.refusal_for_kind("m.gguf", "mmproj")


def test_the_base_model_is_read_from_its_url_or_from_its_organisation_and_name():
    url = _fake_reader({"general.base_model.0.repo_url": "https://huggingface.co/Org/Name/"})
    assert G.base_repo(url) == "Org/Name"
    named = _fake_reader({"general.base_model.0.organization": "Org", "general.base_model.0.name": "Name"})
    assert G.base_repo(named) == "Org/Name"


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"general.base_model.0.repo_url": "https://example.com/a/b"},
        {"general.base_model.0.repo_url": "https://huggingface.co/a/b/c"},
        {"general.base_model.0.organization": "Org Co", "general.base_model.0.name": "Name"},
    ],
)
def test_a_base_model_that_is_not_a_clear_hub_id_is_not_guessed(fields):
    assert G.base_repo(_fake_reader(fields)) is None


def test_a_chat_template_is_read_only_when_it_has_text():
    assert G._chat_template(_fake_reader({"tokenizer.chat_template": "{{ x }}"})) == "{{ x }}"
    assert G._chat_template(_fake_reader({"tokenizer.chat_template": "   "})) is None
    assert G._chat_template(_fake_reader({})) is None


def test_the_settings_read_from_the_gguf_include_rope_windows_and_tying():
    tensors = [SimpleNamespace(name="token_embd.weight", shape=[64, 32])]
    reader = _fake_reader(
        {
            "qwen2.rope.freq_base": 500000,
            "qwen2.attention.sliding_window_pattern": [True, False],
            "tokenizer.ggml.bos_token_id": 1,
            "tokenizer.ggml.eos_token_id": 2,
            "tokenizer.ggml.padding_token_id": 3,
        },
        tensors,
    )
    out = G._settings(reader, "qwen2")
    assert out["rope_parameters"] == {"rope_theta": 500000.0, "rope_type": "default"}
    assert out["layer_types"] == ["sliding_attention", "full_attention"]
    assert out["vocab_size"] == 64 and out["tie_word_embeddings"] is True
    assert (out["bos_token_id"], out["eos_token_id"], out["pad_token_id"]) == (1, 2, 3)
    assert "attention_bias" not in out


def test_a_tied_head_is_recorded_as_untied_when_the_gguf_stores_an_output_tensor_of_its_own():
    tensors = [
        SimpleNamespace(name="token_embd.weight", shape=[64, 32]),
        SimpleNamespace(name="output.weight", shape=[64, 32]),
    ]
    assert G._settings(_fake_reader({}, tensors), "qwen2")["tie_word_embeddings"] is False


def test_a_llama_gguf_with_query_bias_says_it_has_attention_bias():
    tensors = [SimpleNamespace(name="blk.0.attn_q.bias", shape=[32])]
    assert G._settings(_fake_reader({}, tensors), "llama")["attention_bias"] is True


def test_the_muse_glimmer_scale_is_read_back_from_its_made_up_tensor(tmp_path):
    """llama.cpp stores the query-norm scale as a constant tensor; the rebuild reads the number back from it."""
    path = _model_dir(tmp_path) / "muse.gguf"
    w = gguf.GGUFWriter(str(path), "muse-glimmer")
    w.add_tensor("blk.0.attn_q_norm.weight", np.full((16,), 3.5, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    reader = gguf.GGUFReader(str(path))
    assert G._synthesised_settings(reader, DESIGNS["muse-glimmer"], "muse-glimmer") == {"qk_scale_factor": 3.5}


def test_a_muse_glimmer_gguf_without_its_query_norm_is_refused_as_not_one(tmp_path):
    path = _model_dir(tmp_path) / "muse.gguf"
    w = gguf.GGUFWriter(str(path), "muse-glimmer")
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    with pytest.raises(GGUFImportError, match=r"has no blk.0.attn_q_norm.weight"):
        G._synthesised_settings(gguf.GGUFReader(str(path)), DESIGNS["muse-glimmer"], "muse-glimmer")


def test_only_muse_glimmer_has_made_up_settings_to_read(tmp_path):
    assert G._synthesised_settings(_fake_reader(), Design("qwen2"), "qwen2") == {}


def test_the_gguf_settings_win_over_a_base_config_and_each_difference_is_noted(tmp_path):
    src = _model_dir(tmp_path)
    path = write_gguf(src / "m.gguf", _tiny("qwen2"))
    (src / "config.json").write_text(json.dumps({"model_type": "qwen2", "hidden_size": 999}), encoding="utf-8")
    found = G.plan(str(path), fetch=None, local_config=str(src / "config.json"))
    assert found.config.hidden_size == 32
    assert any("hidden_size is 32 in the GGUF and 999 in the base config" in n for n in found.notes)


def test_a_base_config_for_another_design_is_not_used_and_the_note_says_so(tmp_path):
    path = write_gguf(_model_dir(tmp_path) / "m.gguf", _tiny("qwen2"))
    found = G.plan(str(path), fetch=None, base_config={"model_type": "llama"})
    assert any("is for 'llama', not 'qwen2', so it wasn't used" in n for n in found.notes)
    assert found.config.hidden_size == 32


def test_a_base_config_beside_the_file_is_used_when_it_is_readable_json(tmp_path):
    src = _model_dir(tmp_path)
    path = write_gguf(src / "m.gguf", _tiny("qwen2"))
    (src / "config.json").write_text(json.dumps({"model_type": "qwen2"}), encoding="utf-8")
    assert G.plan(str(path), fetch=None, local_config=str(src / "config.json")).notes == []


def test_a_base_config_beside_the_file_that_is_not_json_is_noted_not_fatal(tmp_path):
    src = _model_dir(tmp_path)
    path = write_gguf(src / "m.gguf", _tiny("qwen2"))
    (src / "config.json").write_text("{not json", encoding="utf-8")
    found = G.plan(str(path), fetch=None, local_config=str(src / "config.json"))
    assert any("the config.json beside the GGUF couldn't be read" in n for n in found.notes)
    assert found.config.hidden_size == 32


def test_a_base_config_fetched_from_the_named_base_model_is_used(tmp_path):
    path = write_gguf(_model_dir(tmp_path) / "m.gguf", _tiny("qwen2"), base_repo="Org/Base")
    seen = []

    def fetch(repo):
        seen.append(repo)
        return {"model_type": "qwen2", "vocab_size": 64, "hidden_size": 999}

    found = G.plan(str(path), fetch=fetch)
    assert seen == ["Org/Base"] and found.base_model == "Org/Base"
    assert found.config.hidden_size == 32


def test_a_base_config_that_cannot_be_fetched_is_noted_and_the_file_is_still_unpacked(tmp_path):
    """The GGUF's own settings make a whole config, so a failed fetch costs a note, never the unpack."""
    path = write_gguf(_model_dir(tmp_path) / "m.gguf", _tiny("qwen2"), base_repo="Org/Base")

    def fetch(repo):
        raise OSError("hub unreachable")

    found = G.plan(str(path), fetch=fetch)
    assert any("couldn't be read (OSError: hub unreachable)" in n for n in found.notes)
    assert found.config.hidden_size == 32


def test_no_fetch_is_attempted_when_the_caller_passes_none(tmp_path):
    path = write_gguf(_model_dir(tmp_path) / "m.gguf", _tiny("qwen2"), base_repo="Org/Base")
    assert G.plan(str(path), fetch=None).notes == []


def test_fetching_a_base_config_reads_json_only(tmp_path, monkeypatch):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"model_type": "qwen2"}), encoding="utf-8")
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda repo, name: str(cfg))
    assert G.fetch_base_config("Org/Base") == {"model_type": "qwen2"}


def test_a_config_for_a_design_transformers_does_not_know_is_refused(tmp_path):
    with pytest.raises(GGUFImportError, match="this transformers has no not_a_model model"):
        G.build_config(_fake_reader(), "qwen2", Design("not_a_model"))


def test_settings_that_do_not_make_a_valid_config_are_refused_with_the_reason(tmp_path, monkeypatch):
    def boom(_settings):
        raise ValueError("head count and hidden size disagree")

    monkeypatch.setattr(transformers.Qwen2Config, "from_dict", boom)
    with pytest.raises(GGUFImportError, match="the settings in the GGUF don't make a valid qwen2 config"):
        G.build_config(_fake_reader(), "qwen2", Design("qwen2"))


def test_a_text_model_nested_under_a_text_config_key_is_built_under_that_key():
    config, notes = G.build_config(
        _fake_reader({"qwen2.embedding_length": 32}),
        "qwen2",
        Design("qwen2", text_config="text_config"),
        base={"model_type": "qwen2"},
    )
    assert config.model_type == "qwen2" and notes == []


def test_the_meta_model_is_built_without_memory_and_without_the_numbers():
    model = G.meta_model(_qwen_config())
    assert next(model.parameters()).device.type == "meta"


def test_a_config_no_auto_class_can_build_is_refused_with_the_last_reason(monkeypatch):
    def boom(cls, config):
        raise ValueError("no such design")

    for auto in (transformers.AutoModelForCausalLM, transformers.AutoModelForImageTextToText):
        monkeypatch.setattr(auto, "from_config", classmethod(boom))
    with pytest.raises(GGUFImportError, match="isn't a text model this can rebuild \\(no such design\\)"):
        G.meta_model(_qwen_config())


def test_a_config_only_the_image_text_class_can_build_is_still_built(monkeypatch):
    """A design that is a multimodal class in transformers is found by its second auto class."""

    def causal_refuses(cls, config):
        raise KeyError("not a causal model")

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_config", classmethod(causal_refuses))
    monkeypatch.setattr(
        transformers.AutoModelForImageTextToText, "from_config", classmethod(lambda cls, config: "image-text model")
    )
    assert G.meta_model(_qwen_config()) == "image-text model"


def test_a_tied_weight_is_stored_once_under_its_first_name():
    expected = G._expected(G.meta_model(_qwen_config()))
    assert "lm_head.weight" not in expected and "model.embed_tokens.weight" in expected


def test_the_query_and_key_reorder_is_undone_exactly():
    """Build a weight in llama.cpp's layout, then check the reorder gives back the original row order."""
    original = torch.arange(8 * 3, dtype=torch.float32).reshape(8, 3)
    stored = torch.from_numpy(_llama_permute(original.numpy(), 2).copy())
    assert torch.equal(G.unpermute(stored, 2), original)


def test_a_reorder_for_a_head_count_that_does_not_split_the_rows_is_refused():
    with pytest.raises(GGUFImportError, match="can't be split into 0 heads"):
        G.unpermute(torch.zeros(8, 3), 0)
    with pytest.raises(GGUFImportError, match="can't be split into 3 heads"):
        G.unpermute(torch.zeros(8, 3), 3)


def test_a_made_up_norm_must_hold_the_constant_its_setting_says_or_the_file_is_refused():
    config = _qwen_config()
    G._check_synthesised("attn_q_norm", torch.ones(8), config)
    G._check_synthesised("attn_k_norm", torch.ones(8), config)
    with pytest.raises(GGUFImportError, match=r"isn't the constant 1.0 llama.cpp writes"):
        G._check_synthesised("attn_q_norm", torch.full((8,), 2.0), config)


def test_a_file_with_its_query_norm_held_at_a_constant_unpacks_without_that_tensor(tmp_path, monkeypatch):
    """A synthesised tensor is checked and dropped, so it never reaches the model's own weights."""
    model = _tiny("qwen2")
    path = write_gguf(
        _model_dir(tmp_path) / "syn.gguf", model, extra=[("blk.0.attn_q_norm.weight", np.ones((32,), dtype=np.float32))]
    )
    monkeypatch.setitem(DESIGNS, "qwen2", Design("qwen2", synthesised=("attn_q_norm",)))
    found = G.plan(str(path), fetch=None)
    assert "blk.0.attn_q_norm.weight" in found.detail.dropped
    assert "blk.0.attn_q_norm.weight" not in found.detail.mapping
    assert len(list(G.tensors(found))) == len(model.state_dict()) - 1


def test_a_made_up_norm_that_holds_something_else_is_refused_when_its_tensors_are_read(tmp_path, monkeypatch):
    path = write_gguf(
        _model_dir(tmp_path) / "syn.gguf",
        _tiny("qwen2"),
        extra=[("blk.0.attn_q_norm.weight", np.full((32,), 2.0, dtype=np.float32))],
    )
    monkeypatch.setitem(DESIGNS, "qwen2", Design("qwen2", synthesised=("attn_q_norm",)))
    found = G.plan(str(path), fetch=None)
    with pytest.raises(GGUFImportError, match="holds an edit this rebuild would lose"):
        list(G.tensors(found))


def test_a_derived_tensor_is_dropped_and_named_in_the_plan_and_never_written(tmp_path):
    """llama.cpp computes rope_freqs from the settings, so it carries nothing; it is named in the record and skipped."""
    path = write_gguf(
        _model_dir(tmp_path) / "rope.gguf",
        _tiny("qwen2"),
        extra=[("rope_freqs.weight", np.ones((8,), dtype=np.float32))],
    )
    found = G.plan(str(path), fetch=None)
    assert found.detail.dropped == ["rope_freqs.weight"]
    assert not any("rope" in name for name, _tensor in G.tensors(found))


def test_a_norm_shift_is_taken_back_off_before_the_weight_is_written(tmp_path, monkeypatch):
    """A converter that adds 1 to a norm must have it taken off again, or every norm is one too big."""
    model = _tiny("qwen2")
    path = write_gguf(_model_dir(tmp_path) / "shift.gguf", model, norm_shift=1.0)
    monkeypatch.setitem(DESIGNS, "qwen2", Design("qwen2", shift=(("norm.weight", 1.0),)))
    out, _record = _unpack(path, tmp_path)
    loaded = transformers.AutoModelForCausalLM.from_pretrained(str(out), dtype=torch.float32)
    assert torch.allclose(_logits(loaded, IDS), _logits(model, IDS), atol=1e-5)


def test_a_tensor_the_gguf_package_cannot_read_is_refused_naming_it(tmp_path, monkeypatch):
    path = write_gguf(_model_dir(tmp_path) / "m.gguf", _tiny("qwen2"))
    found = G.plan(str(path), fetch=None)

    def boom(data, qtype):
        raise NotImplementedError("no unpacker")

    monkeypatch.setattr(gguf, "dequantize", boom)
    with pytest.raises(GGUFImportError, match="is stored as F32, which the gguf reader this tool carries can't unpack"):
        list(G.tensors(found))


def test_a_tensor_of_the_wrong_shape_is_refused_before_it_is_written(tmp_path):
    path = write_gguf(_model_dir(tmp_path) / "m.gguf", _tiny("qwen2"))
    found = G.plan(str(path), fetch=None)
    expected = dict(found.expected)
    expected["model.norm.weight"] = (5,)
    with pytest.raises(GGUFImportError, match=r"model\.norm\.weight came out as \[32\], and the model needs \[5\]"):
        list(G.tensors(dataclasses.replace(found, expected=expected)))


def test_the_head_counts_of_the_config_drive_the_reorder(tmp_path):
    cfg = _llama_config()
    assert G._heads(transformers.LlamaForCausalLM(cfg).config) == (4, 2)
    assert G._count([2, 3, 4]) == 24


# --------------------------------------------------------------------------- the plan as a whole


def test_a_plan_describes_the_model_and_its_quant_without_reading_a_number(tmp_path):
    path = write_gguf(_model_dir(tmp_path) / "m.gguf", _tiny("qwen2"), quant="Q8_0")
    found = G.plan(str(path), fetch=None)
    assert found.format == "gguf" and found.quant == "Q8_0" and found.squeezed == ["Q8_0"]
    assert found.model_class == "Qwen2ForCausalLM" and found.absent == ()
    counts = [int(np.prod(s)) for s in found.expected.values()]
    assert found.weights == sum(counts) and found.largest == max(counts)


def test_a_plan_for_a_folder_reads_the_config_beside_the_file(tmp_path):
    src = _model_dir(tmp_path)
    path = write_gguf(src / "m.gguf", _tiny("qwen2"))
    (src / "config.json").write_text(json.dumps({"model_type": "qwen2", "hidden_size": 999}), encoding="utf-8")
    found = G.plan_folder(str(path), fetch=None)
    assert any("hidden_size is 32 in the GGUF" in n for n in found.notes)


def test_the_gguf_files_of_a_folder_leave_out_adapters_and_vision_towers_and_missing_folders(tmp_path):
    src = _model_dir(tmp_path)
    write_gguf(src / "b-model.gguf", _tiny("qwen2"))
    write_gguf(src / "a-adapter.gguf", _tiny("qwen2"))
    _rewrite_type(src / "a-adapter.gguf", "general.type", "adapter")
    write_gguf(src / "c-mmproj.gguf", _tiny("qwen2"))
    _rewrite_type(src / "c-mmproj.gguf", "general.type", "mmproj")
    (src / "notes.txt").write_text("not a gguf", encoding="utf-8")
    (src / "dir.gguf").mkdir()
    assert G.gguf_files(str(src)) == ["b-model.gguf"]
    assert G.gguf_files(str(tmp_path / "missing")) == []
    assert G.find(str(src)) == str(src / "b-model.gguf")
    assert G.find(str(tmp_path / "missing")) is None


def test_a_gguf_whose_header_cannot_be_read_is_taken_as_a_model_and_refused_later(tmp_path):
    path = _model_dir(tmp_path) / "junk.gguf"
    path.write_bytes(b"junk" * 8)
    assert G.header_kind(str(path)) == "model"


def test_the_kind_of_a_gguf_is_read_from_its_header(tmp_path):
    path = write_gguf(_model_dir(tmp_path) / "m.gguf", _tiny("qwen2"))
    assert G.header_kind(str(path)) == "model"
    _rewrite_type(path, "general.type", "adapter")
    assert G.header_kind(str(path)) == "adapter"


def test_a_quantised_tensor_type_the_quant_table_lacks_is_listed_for_the_refusal():
    assert G._unpackable(["F32", "F16", "Q8_0"]) == []
    assert G._unpackable(["F32", "NOT_A_TYPE"]) == ["NOT_A_TYPE"]


def test_the_gguf_format_is_registered_under_its_name():
    assert G.UNPACKER.name == "gguf"
    assert U.UNPACKERS["gguf"] is G.UNPACKER


def test_a_gguf_refusal_is_an_unpack_error_so_the_loader_reports_it_the_same_way():
    assert issubclass(GGUFImportError, U.UnpackError)


@pytest.mark.parametrize(("quant", "arch"), [(None, "qwen2"), ("Q8_0", "qwen2"), (None, "llama")])
def test_unpacking_a_slice_of_rows_at_a_time_gives_the_same_numbers_as_all_at_once(tmp_path, monkeypatch, quant, arch):
    """A large tensor is unpacked a slice of rows at a time so its 32 bit form is never held whole (a 30B model's
    embedding is 1.3 billion numbers). Slicing must not change a single number, reorder included, so the same file
    is unpacked with slices of one row and with the whole tensor at once, and every tensor compared.
    """
    model = _tiny(arch)
    path = write_gguf(_model_dir(tmp_path) / "m.gguf", model, quant=quant, arch=arch)
    found = G.plan(str(path), fetch=None)
    whole = dict(G.tensors(found))
    monkeypatch.setattr(G, "CHUNK_NUMBERS", 1)
    sliced = dict(G.tensors(found))
    assert whole.keys() == sliced.keys()
    for name, tensor in whole.items():
        assert torch.equal(tensor, sliced[name]), name


def test_a_norm_shift_is_taken_off_in_32_bit_before_the_cast(tmp_path):
    """The constant llama.cpp added to a norm is removed before the bf16 cast, so the result is the rounded
    original rather than the rounded sum minus the constant.
    """
    values = torch.tensor([[0.1171875, -0.5, 2.0]], dtype=torch.float32)

    class _Item:
        name = "blk.0.attn_norm.weight"
        data = (values + 1.0).numpy()
        tensor_type = GGMLQuantizationType.F32

    out = G._unpack(_Item, torch.bfloat16, shift=1.0)
    assert torch.equal(out, values.to(torch.bfloat16))


def test_a_matrix_padded_with_leading_ones_is_squeezed_to_the_shape_the_model_needs():
    padded = torch.arange(6.0).reshape(1, 1, 2, 3)
    squeezed = G._squeeze_leading(padded, (2, 3))
    assert tuple(squeezed.shape) == (2, 3)
    assert torch.equal(squeezed, padded.reshape(2, 3))


def test_a_shape_that_differs_in_more_than_padding_is_left_for_the_shape_check_to_refuse():
    wrong = torch.zeros(2, 1, 2, 3)
    assert tuple(G._squeeze_leading(wrong, (2, 3)).shape) == (2, 1, 2, 3)
    same = torch.zeros(2, 3)
    assert G._squeeze_leading(same, (2, 3)) is same
