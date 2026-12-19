# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The MXFP4 to bfloat16 conversion, proven on a tiny gpt-oss shaped checkpoint.

WHY THIS FILE EXISTS

gpt-oss-20b is stored as 4-bit experts and the editor could not rewrite that. `mxfp4.py` expands it
to bfloat16. Nothing here downloads the real 20B model: every case is built on the CPU from a
config a few kilobytes big, with blocks and scales produced by a quantiser written in THIS file, so
the arithmetic under test is never checked against itself.

What is proven, and by what:

* the numerics equal transformers' own expansion bit for bit (`convert_moe_packed_tensors`);
* a value that is exactly representable survives a round trip exactly, and any other value lands
  within the error the format allows;
* a malformed block or scale is refused with a reason, never expanded into zeros or infinities;
* the conversion reads one expert tensor at a time, measured by counting bytes handed back from
  the shard reader;
* an interrupted conversion leaves no output, and a finished one is not redone;
* the output is an ordinary bfloat16 checkpoint that the loader plans as plain and that the
  streamed bake edits and transformers reloads.
"""
import json
import shutil

import pytest
import torch

from senbonzakura import mxfp4, streambake, streaming
from senbonzakura.modelload import LoadRefusedError, plan

transformers = pytest.importorskip("transformers")
safetensors_torch = pytest.importorskip("safetensors.torch")

FP4_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _quantise_reference(w):
    """MXFP4 quantisation written from the OCP definition, independent of the module under test.

    `w` is `[..., rows, columns]` float32 with `columns % 32 == 0`. Each run of 32 columns gets the
    power-of-two scale that puts its largest magnitude at the top of the FP4 range, and each value
    rounds to the nearest FP4 magnitude. Returns `(codes, scale_bytes)`, the codes one per value.
    """
    *lead, columns = w.shape
    groups = w.reshape(*lead, columns // 32, 32)
    amax = groups.abs().amax(dim=-1)
    safe = amax.clamp_min(torch.finfo(torch.float32).tiny)
    exponent = torch.floor(torch.log2(safe)) - 2
    exponent = torch.where(amax > 0, exponent, torch.full_like(exponent, -127))
    exponent = exponent.clamp(-127, 127)
    scaled = groups / torch.pow(2.0, exponent).unsqueeze(-1)
    mags = torch.tensor(FP4_MAGNITUDES)
    distance = (scaled.abs().unsqueeze(-1) - mags).abs()
    index = distance.argmin(dim=-1).to(torch.uint8)
    codes = index + (scaled < 0).to(torch.uint8) * 8
    return codes, (exponent + 127).to(torch.uint8)


def _pack(codes):
    """Two codes per byte, the even element in the low nibble, as the format and transformers store it."""
    lo = codes[..., 0::2]
    hi = codes[..., 1::2]
    return (lo | (hi << 4)).contiguous()


def _pack_expert(w_expert_in_out):
    """Quantise a `[experts, in, out]` expert weight into the published `[experts, out, in/32, 16]` form."""
    rows = w_expert_in_out.transpose(-1, -2).contiguous()
    codes, scales = _quantise_reference(rows)
    return _pack(codes.reshape(*rows.shape[:-1], rows.shape[-1] // 32, 32)), scales


def _gpt_oss_config(layers=2, experts=4, hidden=64, inter=64):
    return transformers.GptOssConfig(
        hidden_size=hidden, intermediate_size=inter, num_hidden_layers=layers,
        num_local_experts=experts, num_experts_per_tok=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, vocab_size=64, sliding_window=8,
        max_position_embeddings=128,
        layer_types=["sliding_attention" if i % 2 == 0 else "full_attention" for i in range(layers)],
        pad_token_id=0, eos_token_id=1, bos_token_id=2)


def _published_checkpoint(folder, *, layers=2, experts=4, hidden=64, inter=64, seed=0):
    """Write an MXFP4 gpt-oss checkpoint into `folder`, and return the bf16 weights it encodes.

    The bf16 weights are random, so the expansion is not exact and the bound is what is tested. The
    dictionary returned is what the expansion should be close to, keyed by the expanded name.
    """
    torch.manual_seed(seed)
    cfg = _gpt_oss_config(layers, experts, hidden, inter)
    model = transformers.GptOssForCausalLM(cfg).to(torch.bfloat16)
    tensors, reference = {}, {}
    for name, value in model.state_dict().items():
        if name.endswith(("gate_up_proj", "down_proj")) and ".experts." in name:
            blocks, scales = _pack_expert(value.to(torch.float32))
            tensors[name + "_blocks"] = blocks
            tensors[name + "_scales"] = scales
            reference[name] = value.clone()
        elif "bias" in name:
            # transformers initialises biases to zero, and a zero bias has nothing for the edit to remove.
            tensors[name] = (torch.randn(value.shape, generator=torch.Generator().manual_seed(seed + 1)) * 0.1
                             ).to(torch.bfloat16).contiguous()
        else:
            tensors[name] = value.contiguous()
    folder.mkdir(parents=True, exist_ok=True)
    safetensors_torch.save_file(tensors, str(folder / "model.safetensors"), metadata={"format": "pt"})
    config = cfg.to_dict()
    config["quantization_config"] = {"quant_method": "mxfp4", "modules_to_not_convert": ["lm_head"]}
    config["torch_dtype"] = "bfloat16"
    (folder / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return reference


# ----------------------------------------------------------------------------- the numerics

def test_dequantise_is_bit_identical_to_transformers_own_expansion():
    """The contract: the same bytes in, the same bfloat16 out, as transformers writes it."""
    from transformers.integrations.mxfp4 import convert_moe_packed_tensors
    torch.manual_seed(1)
    blocks = torch.randint(0, 256, (3, 8, 4, 16), dtype=torch.uint8)
    scales = torch.randint(100, 140, (3, 8, 4), dtype=torch.uint8)
    ours = mxfp4.dequantise(blocks, scales)
    theirs = convert_moe_packed_tensors(blocks, scales)
    assert ours.dtype == torch.bfloat16 and ours.shape == theirs.shape == (3, 4 * 32, 8)
    assert torch.equal(ours, theirs)


def test_dequantise_is_invariant_to_how_the_rows_are_chunked():
    torch.manual_seed(2)
    blocks = torch.randint(0, 256, (2, 5, 3, 16), dtype=torch.uint8)
    scales = torch.randint(120, 130, (2, 5, 3), dtype=torch.uint8)
    whole = mxfp4.dequantise(blocks, scales)
    assert torch.equal(mxfp4.dequantise(blocks, scales, rows_per_chunk=1), whole)
    assert torch.equal(mxfp4.dequantise(blocks, scales, rows_per_chunk=7), whole)


def test_every_fp4_code_expands_to_the_table_value_at_the_scale():
    """All sixteen codes, in both nibbles, with the sign bit, at a non-trivial scale, checked by hand."""
    codes = (torch.arange(32) % 16).to(torch.uint8)
    packed = (codes[0::2] | (codes[1::2] << 4)).reshape(1, 1, 1, 16)
    scales = torch.tensor([[[127 + 3]]], dtype=torch.uint8)
    out = mxfp4.dequantise(packed, scales)
    table = torch.tensor(mxfp4.FP4_VALUES, dtype=torch.float32)
    assert out.shape == (1, 32, 1)
    assert torch.equal(out.reshape(-1).float(), table[codes.long()] * 8.0)


def test_a_grid_exact_block_round_trips_exactly():
    """A value on the FP4 grid at a power-of-two scale is recovered to the last bit, not approximately."""
    torch.manual_seed(3)
    exponents = torch.randint(-4, 4, (1, 6, 2)).to(torch.float32)
    mags = torch.tensor(FP4_MAGNITUDES)
    picks = torch.randint(0, 8, (1, 6, 2, 32))
    signs = torch.where(torch.rand(1, 6, 2, 32) < 0.5, -1.0, 1.0)
    values = mags[picks] * signs * torch.pow(2.0, exponents).unsqueeze(-1)
    rows = values.reshape(1, 6, 64)
    codes, scales = _quantise_reference(rows)
    packed = _pack(codes.reshape(1, 6, 2, 32))
    restored = mxfp4.dequantise(packed, scales.reshape(1, 6, 2)).transpose(1, 2)
    assert torch.equal(restored.float(), rows)


def test_a_general_value_stays_within_the_format_bound():
    torch.manual_seed(4)
    rows = torch.randn(1, 16, 64)
    codes, scales = _quantise_reference(rows)
    restored = mxfp4.dequantise(_pack(codes.reshape(1, 16, 2, 32)), scales.reshape(1, 16, 2)).transpose(1, 2)
    per_block_amax = rows.reshape(1, 16, 2, 32).abs().amax(dim=-1, keepdim=True)
    error = (restored.float().reshape(1, 16, 2, 32) - rows.reshape(1, 16, 2, 32)).abs()
    assert bool((error <= per_block_amax / 2 + 1e-6).all())


# ----------------------------------------------------------------------------- refusals

@pytest.mark.parametrize(
    ("blocks", "scales", "reason"),
    [
        (torch.zeros(1, 2, 1, 16, dtype=torch.int8), torch.full((1, 2, 1), 127, dtype=torch.uint8), "uint8"),
        (torch.zeros(1, 2, 1, 16, dtype=torch.uint8), torch.full((1, 2, 1), 127, dtype=torch.int16), "uint8"),
        (torch.zeros(1, 2, 1, 8, dtype=torch.uint8), torch.full((1, 2, 1), 127, dtype=torch.uint8), "per group"),
        (torch.zeros(1, 2, 1, 16, dtype=torch.uint8), torch.full((1, 2), 127, dtype=torch.uint8), "scales have shape"),
        (torch.zeros(1, 2, 1, 16, dtype=torch.uint8), torch.full((1, 2, 1), 255, dtype=torch.uint8), "reserves as NaN"),
        (torch.zeros(1, 2, 0, 16, dtype=torch.uint8), torch.zeros(1, 2, 0, dtype=torch.uint8), "empty"),
        (torch.zeros(2, 16, dtype=torch.uint8), torch.zeros(2, dtype=torch.uint8), "no expert or row axis"),
        (torch.zeros(16, dtype=torch.uint8), torch.zeros((), dtype=torch.uint8), "too few dimensions"),
    ],
)
def test_a_malformed_expert_tensor_is_refused_with_its_reason(blocks, scales, reason):
    with pytest.raises(mxfp4.Mxfp4Error, match=reason):
        mxfp4.dequantise(blocks, scales)


def test_a_source_that_is_not_mxfp4_is_refused(tmp_path):
    folder = tmp_path / "plain"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"model_type": "gpt_oss"}), encoding="utf-8")
    with pytest.raises(mxfp4.Mxfp4Error, match="not an MXFP4 checkpoint"):
        mxfp4.plan_conversion(folder)


def test_orphaned_blocks_and_orphaned_scales_are_both_refused(tmp_path):
    folder = tmp_path / "orphan"
    _published_checkpoint(folder)
    tensors = safetensors_torch.load_file(str(folder / "model.safetensors"))
    tensors.pop("model.layers.0.mlp.experts.gate_up_proj_scales")
    safetensors_torch.save_file(tensors, str(folder / "model.safetensors"), metadata={"format": "pt"})
    with pytest.raises(mxfp4.Mxfp4Error, match="no matching"):
        mxfp4.plan_conversion(folder)


def test_a_subfolder_in_the_source_is_refused_rather_than_silently_dropped(tmp_path):
    folder = tmp_path / "nested"
    _published_checkpoint(folder)
    (folder / "extra").mkdir()
    with pytest.raises(mxfp4.Mxfp4Error, match="subfolder"):
        mxfp4.convert(folder, tmp_path / "out")
    assert not (tmp_path / "out").exists() and not (tmp_path / "out.partial").exists()


def test_an_output_that_is_not_our_conversion_is_never_overwritten(tmp_path):
    folder = tmp_path / "src"
    _published_checkpoint(folder)
    occupied = tmp_path / "occupied"
    occupied.mkdir()
    (occupied / "precious.txt").write_text("keep me", encoding="utf-8")
    with pytest.raises(mxfp4.Mxfp4Error, match="not a conversion"):
        mxfp4.convert(folder, occupied, log=lambda _m: None)
    assert (occupied / "precious.txt").read_text(encoding="utf-8") == "keep me"


def test_an_interrupted_conversion_leaves_no_output(tmp_path, monkeypatch):
    folder = tmp_path / "src"
    _published_checkpoint(folder)
    real = mxfp4.dequantise
    calls = {"n": 0}

    def fail_second(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("disk went away")
        return real(*args, **kwargs)

    monkeypatch.setattr(mxfp4, "dequantise", fail_second)
    with pytest.raises(RuntimeError, match="disk went away"):
        mxfp4.convert(folder, tmp_path / "out", log=lambda _m: None)
    assert not (tmp_path / "out").exists()
    assert not (tmp_path / "out.partial").exists()


def test_a_finished_conversion_is_reported_and_not_redone(tmp_path):
    folder = tmp_path / "src"
    _published_checkpoint(folder)
    first = mxfp4.convert(folder, tmp_path / "out", log=lambda _m: None)
    marker = (tmp_path / "out" / mxfp4.MARKER_NAME).stat().st_mtime_ns
    second = mxfp4.convert(folder, tmp_path / "out", log=lambda _m: None)
    assert first["reused"] is False and second["reused"] is True
    assert (tmp_path / "out" / mxfp4.MARKER_NAME).stat().st_mtime_ns == marker


def test_insufficient_disk_is_refused_before_any_output(tmp_path, monkeypatch):
    folder = tmp_path / "src"
    _published_checkpoint(folder)
    monkeypatch.setattr(mxfp4, "free_bytes_for", lambda _p: 1024)
    with pytest.raises(mxfp4.Mxfp4Error, match="free"):
        mxfp4.convert(folder, tmp_path / "out", log=lambda _m: None)
    assert not (tmp_path / "out.partial").exists()


# ----------------------------------------------------------------------------- the conversion

def test_the_output_has_the_expected_names_shapes_dtypes_and_no_packed_tensors(tmp_path):
    folder = tmp_path / "src"
    reference = _published_checkpoint(folder, layers=2, experts=4, hidden=64, inter=64)
    mxfp4.convert(folder, tmp_path / "out", log=lambda _m: None)
    out = tmp_path / "out"
    back = {t.name: t for shard in sorted(out.glob("*.safetensors")) for t in streaming.tensors(str(shard))}
    assert not any(n.endswith(("_blocks", "_scales")) for n in back)
    for name, value in reference.items():
        assert name in back
        assert back[name].dtype == "BF16"
        assert list(back[name].shape) == list(value.shape)
    assert back["model.layers.0.mlp.experts.gate_up_proj_bias"].dtype == "BF16"
    assert back["model.layers.0.self_attn.q_proj.weight"].dtype == "BF16"
    index = json.loads((out / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert set(index["weight_map"]) == set(back)
    assert json.loads((out / "config.json").read_text(encoding="utf-8")).get("quantization_config") is None


def test_the_expanded_weights_are_within_the_format_bound_of_the_originals(tmp_path):
    folder = tmp_path / "src"
    reference = _published_checkpoint(folder)
    mxfp4.convert(folder, tmp_path / "out", log=lambda _m: None)
    loaded = {}
    for shard in sorted((tmp_path / "out").glob("*.safetensors")):
        loaded.update(safetensors_torch.load_file(str(shard)))
    for name, original in reference.items():
        got = loaded[name]
        assert got.dtype == torch.bfloat16 and got.shape == original.shape
        cols = original.shape[-1]
        blocks = original.to(torch.float32).reshape(*original.shape[:-1], cols // 32, 32)
        error = (got.to(torch.float32) - original.to(torch.float32)).reshape(blocks.shape).abs()
        assert bool((error <= blocks.abs().amax(dim=-1, keepdim=True) / 2 + 1e-6).all()), name


def test_non_expert_tensors_are_copied_byte_for_byte(tmp_path):
    folder = tmp_path / "src"
    _published_checkpoint(folder)
    mxfp4.convert(folder, tmp_path / "out", log=lambda _m: None)
    source = safetensors_torch.load_file(str(folder / "model.safetensors"))
    loaded = {}
    for shard in sorted((tmp_path / "out").glob("*.safetensors")):
        loaded.update(safetensors_torch.load_file(str(shard)))
    for name in ("model.embed_tokens.weight", "model.layers.1.self_attn.sinks", "lm_head.weight"):
        assert torch.equal(loaded[name], source[name]), name


def test_reading_is_one_expert_tensor_at_a_time(tmp_path, monkeypatch):
    """The memory bound, measured as the largest single read the conversion ever asks for.

    If the conversion read a whole shard, or two experts at once, the largest read would be bigger
    than the largest expert tensor. It is held to exactly that, so the peak is one layer's worth.
    """
    folder = tmp_path / "src"
    _published_checkpoint(folder, layers=3, experts=4, hidden=64, inter=64)
    sizes = []
    real_read = streaming.read_tensor

    def counting_read(path, tensor):
        raw = real_read(path, tensor)
        sizes.append(len(raw))
        return raw

    monkeypatch.setattr(streaming, "read_tensor", counting_read)
    mxfp4.convert(folder, tmp_path / "out", log=lambda _m: None)
    largest = max(t.nbytes for shard in folder.glob("*.safetensors") for t in streaming.tensors(str(shard)))
    assert max(sizes) == largest
    # Every tensor is read once to write it, and every expert scale tensor is read once more by the plan,
    # which refuses a reserved scale before the first byte is written. Those scale reads are small (one byte
    # per 32 values) and are the price of that refusal.
    tensors = [t for s in folder.glob("*.safetensors") for t in streaming.tensors(str(s))]
    expert_scales = sum(1 for t in tensors if t.name.endswith("_scales"))
    assert len(sizes) == len(tensors) + expert_scales


def test_chunked_expansion_matches_the_unchunked_conversion(tmp_path, monkeypatch):
    folder = tmp_path / "src"
    _published_checkpoint(folder)
    mxfp4.convert(folder, tmp_path / "whole", log=lambda _m: None)
    monkeypatch.setattr(mxfp4, "ROWS_PER_CHUNK", 3)
    mxfp4.convert(folder, tmp_path / "chunked", log=lambda _m: None)
    whole = safetensors_torch.load_file(str(next((tmp_path / "whole").glob("*.safetensors"))))
    chunked = safetensors_torch.load_file(str(next((tmp_path / "chunked").glob("*.safetensors"))))
    assert whole.keys() == chunked.keys()
    assert all(torch.equal(whole[k], chunked[k]) for k in whole)


# ----------------------------------------------------------------------------- the whole path

def test_the_loader_refuses_the_packed_source_and_names_the_conversion(tmp_path):
    folder = tmp_path / "src"
    _published_checkpoint(folder)
    with pytest.raises(LoadRefusedError, match=r"python -m senbonzakura.mxfp4"):
        plan(str(folder), forward_only=False)


def test_the_converted_checkpoint_is_plain_to_the_loader_and_reloads_in_transformers(tmp_path):
    folder = tmp_path / "src"
    _published_checkpoint(folder)
    mxfp4.convert(folder, tmp_path / "out", log=lambda _m: None)
    assert plan(str(tmp_path / "out"), forward_only=False).kind == "plain"
    model = transformers.AutoModelForCausalLM.from_pretrained(str(tmp_path / "out"), dtype=torch.bfloat16)
    assert all(p.dtype == torch.bfloat16 for p in model.parameters())
    assert getattr(model.config, "quantization_config", None) is None


def _bake_fixture(tmp_path):
    """Convert the fixture, bake a random orthonormal direction set into it, and return before and after."""
    import numpy as np
    folder = tmp_path / "src"
    _published_checkpoint(folder)
    mxfp4.convert(folder, tmp_path / "out", log=lambda _m: None)
    before = {}
    for shard in sorted((tmp_path / "out").glob("*.safetensors")):
        before.update(safetensors_torch.load_file(str(shard)))
    directions = np.zeros((3, 1, 64), dtype=np.float32)
    rng = np.random.default_rng(0)
    for position in range(3):
        vector = rng.standard_normal(64).astype(np.float32)
        directions[position, 0] = vector / np.linalg.norm(vector)
    streambake.bake(str(tmp_path / "out"), directions, log=lambda _m: None)
    after = {}
    for shard in sorted((tmp_path / "out").glob("*.safetensors")):
        after.update(safetensors_torch.load_file(str(shard)))
    return before, after, directions


def test_the_streamed_bake_runs_on_the_converted_folder_and_keeps_every_other_tensor(tmp_path):
    before, after, _directions = _bake_fixture(tmp_path)
    assert before.keys() == after.keys()
    assert all(after[k].dtype == torch.bfloat16 for k in after)
    assert torch.equal(after["model.embed_tokens.weight"], before["model.embed_tokens.weight"])
    key = "model.layers.0.mlp.experts.gate_up_proj"
    assert torch.equal(after[key], before[key])


def test_the_streamed_bake_edits_the_expert_down_projections_on_their_output_axis(tmp_path):
    """Formerly a strict xfail: the planner skipped the bare expert parameter without a report.

    The edit now lands, on the output axis, which for gpt-oss's [experts, intermediate, hidden] stack is
    the LAST one (modeling_gpt_oss.py line 109). Evidence: the layer-0 direction is read off the edited
    stack as ||W r|| before and after, per expert. With row norms restored a fraction survives, which the
    same bound as test_gemma4_residual_reach uses; an edit on the wrong axis would leave it near 1.
    """
    before, after, directions = _bake_fixture(tmp_path)
    name = "model.layers.0.mlp.experts.down_proj"
    assert not torch.equal(before[name], after[name])
    r = torch.from_numpy(directions[1, 0])
    survive = (after[name].float() @ r).norm(dim=-1) / (before[name].float() @ r).norm(dim=-1)
    assert float(survive.max()) < 0.5, f"surviving fraction per expert {survive.tolist()}"


def _rewrite_shard(folder, mutate):
    tensors = safetensors_torch.load_file(str(folder / "model.safetensors"))
    mutate(tensors)
    safetensors_torch.save_file(tensors, str(folder / "model.safetensors"), metadata={"format": "pt"})


def test_a_folder_without_shards_or_a_config_is_refused(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "config.json").write_text(json.dumps({"quantization_config": {"quant_method": "mxfp4"}}), encoding="utf-8")
    with pytest.raises(mxfp4.Mxfp4Error, match=r"holds no .safetensors"):
        mxfp4.plan_conversion(empty)
    bare = tmp_path / "bare"
    bare.mkdir()
    (bare / "model.safetensors").write_bytes(b"")
    with pytest.raises(mxfp4.Mxfp4Error, match=r"no readable config.json"):
        mxfp4.plan_conversion(bare)
    with pytest.raises(mxfp4.Mxfp4Error, match="is not a folder"):
        mxfp4.plan_conversion(tmp_path / "missing")


def test_a_shard_index_that_disagrees_with_the_folder_is_refused(tmp_path):
    folder = tmp_path / "src"
    _published_checkpoint(folder)
    (folder / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"x": "other.safetensors"}}), encoding="utf-8")
    with pytest.raises(mxfp4.Mxfp4Error, match="names shards"):
        mxfp4.plan_conversion(folder)
    (folder / "model.safetensors.index.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(mxfp4.Mxfp4Error, match="not a readable shard index"):
        mxfp4.plan_conversion(folder)


def test_a_tensor_present_in_two_shards_is_refused(tmp_path):
    folder = tmp_path / "src"
    _published_checkpoint(folder)
    dup = {"model.embed_tokens.weight": torch.zeros(2, 2, dtype=torch.bfloat16)}
    safetensors_torch.save_file(dup, str(folder / "model.extra.safetensors"), metadata={"format": "pt"})
    with pytest.raises(mxfp4.Mxfp4Error, match="in two shards"):
        mxfp4.plan_conversion(folder)


def test_orphaned_scales_and_a_name_clash_are_refused(tmp_path):
    folder = tmp_path / "orphan"
    _published_checkpoint(folder)
    _rewrite_shard(folder, lambda t: t.pop("model.layers.0.mlp.experts.gate_up_proj_blocks"))
    with pytest.raises(mxfp4.Mxfp4Error, match="gate_up_proj_scales"):
        mxfp4.plan_conversion(folder)

    clash = tmp_path / "clash"
    _published_checkpoint(clash)
    _rewrite_shard(clash, lambda t: t.update({"model.layers.0.mlp.experts.gate_up_proj": torch.zeros(1)}))
    with pytest.raises(mxfp4.Mxfp4Error, match="already exists beside"):
        mxfp4.plan_conversion(clash)


@pytest.mark.parametrize(
    ("mutation", "reason"),
    [
        (lambda t: t.update({"model.layers.0.mlp.experts.gate_up_proj_blocks":
                             t["model.layers.0.mlp.experts.gate_up_proj_blocks"].reshape(4, 128, 2, 8, 2)}),
         "which is not"),
        (lambda t: t.update({"model.layers.0.mlp.experts.gate_up_proj_scales":
                             t["model.layers.0.mlp.experts.gate_up_proj_scales"][:, :, :1].contiguous()}),
         "scales have shape"),
        (lambda t: t.update({"model.layers.0.mlp.experts.gate_up_proj_scales":
                             t["model.layers.0.mlp.experts.gate_up_proj_scales"].to(torch.bfloat16)}),
         "both must be U8"),
    ],
)
def test_expert_shapes_and_dtypes_are_checked_before_any_output(tmp_path, mutation, reason):
    folder = tmp_path / "src"
    _published_checkpoint(folder)
    _rewrite_shard(folder, mutation)
    with pytest.raises(mxfp4.Mxfp4Error, match=reason):
        mxfp4.convert(folder, tmp_path / "out", log=lambda _m: None)
    assert not (tmp_path / "out.partial").exists()


def test_a_stale_partial_from_an_earlier_run_is_cleared_and_replaced(tmp_path):
    folder = tmp_path / "src"
    _published_checkpoint(folder)
    stale = tmp_path / "out.partial"
    stale.mkdir()
    (stale / "junk.bin").write_bytes(b"left by a killed run")
    mxfp4.convert(folder, tmp_path / "out", log=lambda _m: None)
    assert not stale.exists() and (tmp_path / "out" / mxfp4.MARKER_NAME).exists()


def test_companion_files_are_copied_and_the_config_loses_only_its_quantisation(tmp_path):
    folder = tmp_path / "src"
    _published_checkpoint(folder)
    (folder / "tokenizer_config.json").write_text('{"model_max_length": 128}', encoding="utf-8")
    mxfp4.convert(folder, tmp_path / "out", log=lambda _m: None)
    assert (tmp_path / "out" / "tokenizer_config.json").read_text(encoding="utf-8") == '{"model_max_length": 128}'
    cfg = json.loads((tmp_path / "out" / "config.json").read_text(encoding="utf-8"))
    assert "quantization_config" not in cfg and cfg["hidden_size"] == 64


def test_a_free_space_figure_that_cannot_be_read_is_said_not_assumed(tmp_path, monkeypatch):
    folder = tmp_path / "src"
    _published_checkpoint(folder)
    monkeypatch.setattr(mxfp4, "free_bytes_for", lambda _p: None)
    lines = []
    mxfp4.convert(folder, tmp_path / "out", log=lines.append)
    assert any("could not be read" in line for line in lines)


def test_a_short_read_or_a_wrong_expansion_shape_is_refused_mid_write(tmp_path, monkeypatch):
    folder = tmp_path / "src"
    _published_checkpoint(folder)
    real_read = streaming.read_tensor
    monkeypatch.setattr(
        streaming,
        "read_tensor",
        lambda p, t: real_read(p, t)[:-1] if t.name.endswith("q_proj.weight") else real_read(p, t),
    )
    with pytest.raises(mxfp4.Mxfp4Error, match="produced"):
        mxfp4.convert(folder, tmp_path / "short", log=lambda _m: None)
    assert not (tmp_path / "short.partial").exists()

    monkeypatch.setattr(streaming, "read_tensor", real_read)
    monkeypatch.setattr(mxfp4, "dequantise", lambda b, s, **k: torch.zeros(1, dtype=torch.bfloat16))
    with pytest.raises(mxfp4.Mxfp4Error, match="expanded to"):
        mxfp4.convert(folder, tmp_path / "wrong", log=lambda _m: None)


def test_the_command_line_writes_a_conversion_and_reports_a_refusal(tmp_path, capsys):
    folder = tmp_path / "src"
    _published_checkpoint(folder)
    assert mxfp4.main([str(folder), str(tmp_path / "out")]) == 0
    assert "wrote" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="senbonzakura: "):
        mxfp4.main([str(tmp_path), str(tmp_path / "again")])


def test_a_valid_shard_index_is_accepted_and_rewritten(tmp_path):
    folder = tmp_path / "src"
    _published_checkpoint(folder)
    listed = sorted(streaming.tensors(str(folder / "model.safetensors")), key=lambda t: t.start)
    weight_map = {t.name: "model.safetensors" for t in listed}
    (folder / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8")
    mxfp4.convert(folder, tmp_path / "out", log=lambda _m: None)
    index = json.loads((tmp_path / "out" / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert "model.layers.0.mlp.experts.gate_up_proj" in index["weight_map"]
    assert not any(k.endswith(("_blocks", "_scales")) for k in index["weight_map"])


def test_a_broken_link_in_the_source_is_refused_rather_than_skipped(tmp_path):
    folder = tmp_path / "src"
    _published_checkpoint(folder)
    (folder / "generation_config.json").symlink_to(folder / "does-not-exist.json")
    with pytest.raises(mxfp4.Mxfp4Error, match="neither a file nor a folder"):
        mxfp4.convert(folder, tmp_path / "out", log=lambda _m: None)
    assert not (tmp_path / "out.partial").exists()


def test_a_retrained_source_with_the_same_shapes_is_not_reused(tmp_path):
    """The fingerprint covers the bytes, so a checkpoint whose weights changed but whose shapes did not is refused."""
    folder = tmp_path / "src"
    _published_checkpoint(folder)
    mxfp4.convert(folder, tmp_path / "out", log=lambda _m: None)
    _rewrite_shard(folder, lambda t: t.update({"model.embed_tokens.weight": t["model.embed_tokens.weight"] + 1}))
    with pytest.raises(mxfp4.Mxfp4Error, match="not a conversion of this exact"):
        mxfp4.convert(folder, tmp_path / "out", log=lambda _m: None)


def test_under_wsl_the_disk_note_says_what_the_figure_cannot_see(tmp_path, monkeypatch):
    folder = tmp_path / "src"
    _published_checkpoint(folder)
    monkeypatch.setattr(mxfp4, "under_wsl", lambda: True)
    lines = []
    mxfp4.convert(folder, tmp_path / "out", log=lines.append)
    assert any("Windows volume" in line for line in lines)
    monkeypatch.setattr(mxfp4, "free_bytes_for", lambda _p: 1024)
    with pytest.raises(mxfp4.Mxfp4Error, match="Windows volume"):
        mxfp4.convert(folder, tmp_path / "small", log=lambda _m: None)


def test_under_wsl_reads_the_kernel_string(monkeypatch, tmp_path):
    fake = tmp_path / "version"
    fake.write_text("Linux version 6.6.87.2-microsoft-standard-WSL2", encoding="utf-8")
    real = mxfp4.Path
    monkeypatch.setattr(mxfp4, "Path", lambda p: fake if p == "/proc/version" else real(p))
    monkeypatch.delenv("WSL_DISTRO_NAME", raising=False)
    assert mxfp4.under_wsl() is True
    fake.write_text("Linux version 6.8.0-generic", encoding="utf-8")
    assert mxfp4.under_wsl() is False


def test_an_expansion_past_the_bfloat16_range_is_refused_and_one_inside_it_is_not():
    """A scale byte of 254 pushes 2.0 to 2^128, which bfloat16 cannot hold. 252 keeps 6.0 finite."""
    blocks = torch.zeros(1, 1, 1, 16, dtype=torch.uint8)
    blocks[0, 0, 0, 0] = 0x04                          # low nibble 4 is FP4 2.0
    with pytest.raises(mxfp4.Mxfp4Error, match="infinity"):
        mxfp4.dequantise(blocks, torch.full((1, 1, 1), 254, dtype=torch.uint8))
    blocks[0, 0, 0, 0] = 0x07                          # low nibble 7 is FP4 6.0
    finite = mxfp4.dequantise(blocks, torch.full((1, 1, 1), 252, dtype=torch.uint8))
    assert torch.isfinite(finite.float()).all()


def test_a_scale_of_255_is_refused_before_any_shard_is_written(tmp_path, monkeypatch):
    """Found on the second layer, so the earlier expert tensors would otherwise be on disk before the refusal."""
    folder = tmp_path / "src"
    _published_checkpoint(folder)

    def poison(t):
        scales = t["model.layers.1.mlp.experts.down_proj_scales"].clone()
        scales[0, 0, 0] = 255
        t["model.layers.1.mlp.experts.down_proj_scales"] = scales

    _rewrite_shard(folder, poison)
    writes = []
    real_write = mxfp4._write_expanded_shard

    def counting_write(*args, **kwargs):
        writes.append(1)
        return real_write(*args, **kwargs)

    monkeypatch.setattr(mxfp4, "_write_expanded_shard", counting_write)
    with pytest.raises(mxfp4.Mxfp4Error, match="reserves as NaN"):
        mxfp4.convert(folder, tmp_path / "out", log=lambda _m: None)
    assert writes == []
    assert not (tmp_path / "out").exists()
    assert not (tmp_path / "out.partial").exists()


def test_an_empty_expert_tensor_is_refused_by_the_plan_with_its_reason(tmp_path):
    folder = tmp_path / "src"
    _published_checkpoint(folder)

    def empty(t):
        t["model.layers.0.mlp.experts.gate_up_proj_blocks"] = torch.zeros(4, 128, 0, 16, dtype=torch.uint8)
        t["model.layers.0.mlp.experts.gate_up_proj_scales"] = torch.zeros(4, 128, 0, dtype=torch.uint8)

    _rewrite_shard(folder, empty)
    with pytest.raises(mxfp4.Mxfp4Error, match="is empty"):
        mxfp4.plan_conversion(folder)


def test_a_changed_companion_file_is_not_reused_as_stale(tmp_path):
    """Found 2026-11-04: tokenizer_config.json was copied but not hashed, so an edited one reused the old copy."""
    folder = tmp_path / "src"
    _published_checkpoint(folder)
    (folder / "tokenizer_config.json").write_text('{"model_max_length": 1}', encoding="utf-8")
    out = tmp_path / "out"
    first = mxfp4.convert(folder, out, log=lambda _m: None)
    assert first["reused"] is False
    (folder / "tokenizer_config.json").write_text('{"model_max_length": 2}', encoding="utf-8")
    with pytest.raises(mxfp4.Mxfp4Error, match="not a conversion of this exact"):
        mxfp4.convert(folder, out, log=lambda _m: None)
    assert (out / "tokenizer_config.json").read_text(encoding="utf-8") == '{"model_max_length": 1}'


def test_a_failed_cleanup_is_reported_with_its_path_and_the_original_error_is_kept(tmp_path, monkeypatch):
    folder = tmp_path / "src"
    _published_checkpoint(folder)
    real = mxfp4.dequantise
    calls = {"n": 0}

    def fail_second(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("disk went away")
        return real(*args, **kwargs)

    real_rmtree = shutil.rmtree

    def cleanup_refuses(path, ignore_errors=False, **kwargs):
        if str(path).endswith(".partial"):
            if ignore_errors:
                return None
            raise OSError("device busy")
        return real_rmtree(path, ignore_errors=ignore_errors, **kwargs)

    monkeypatch.setattr(mxfp4, "dequantise", fail_second)
    monkeypatch.setattr(mxfp4.shutil, "rmtree", cleanup_refuses)
    logs = []
    with pytest.raises(RuntimeError, match="disk went away") as info:
        mxfp4.convert(folder, tmp_path / "out", log=logs.append)
    partial = str(tmp_path / "out.partial")
    assert any("WARNING" in m and partial in m for m in logs), logs
    assert any("could not remove the partial conversion" in n and partial in n for n in info.value.__notes__)


def test_the_mxfp4_test_docstrings_carry_no_known_typo():
    """Found 2026-11-04: a misspelt article in the docstring of the expert-layout test."""
    import pathlib
    typo = "an " + "strict"
    assert typo not in pathlib.Path(__file__).read_text(encoding="utf-8")
