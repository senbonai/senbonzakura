# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""MLX and NVIDIA ModelOpt packed checkpoints expanded to bfloat16.

Every packed file here is written by an encoder in this file, from the published layouts, so the
decoders are never checked against themselves. Real tiny safetensors files, no mocks.
"""
import json
import os

import pytest
import torch

from senbonzakura import expand, fp4quant, mlxquant, modelload, quantcommon
from senbonzakura.modelload import LoadRefusedError, plan
from senbonzakura.quantcommon import Item, QuantFormatError

transformers = pytest.importorskip("transformers")
safetensors_torch = pytest.importorskip("safetensors.torch")

FP4 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
E4M3 = torch.float8_e4m3fn


# ----------------------------------------------------------------------------- encoders

def pack_bits(rows, bits):
    """`rows` of unsigned ints as uint32 words, value i at bit i*bits of the row's byte stream."""
    out = []
    for row in rows.tolist():
        stream = 0
        for i, v in enumerate(row):
            stream |= v << (i * bits)
        nbytes = len(row) * bits // 8
        assert nbytes % 4 == 0
        out.append(list(stream.to_bytes(nbytes, "little")))
    return torch.tensor(out, dtype=torch.uint8).view(torch.int32)


def nibbles(codes):
    return (codes[..., 0::2] | (codes[..., 1::2] << 4)).to(torch.uint8)


def lut(codes):
    return torch.tensor(FP4)[codes.long()]


def affine_module(name, rows, cols, bits, group, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randint(0, 1 << bits, (rows, cols), generator=g)
    scales = torch.rand(rows, cols // group, generator=g).float() * 0.1
    biases = -torch.rand(rows, cols // group, generator=g).float()
    words = pack_bits(q, bits)
    value = q * scales.repeat_interleave(group, 1) + biases.repeat_interleave(group, 1)
    return ({f"{name}.weight": words, f"{name}.scales": scales, f"{name}.biases": biases},
            value.to(torch.bfloat16))


def write(folder, tensors, config, *, uint32=()):
    folder.mkdir(parents=True, exist_ok=True)
    safetensors_torch.save_file({k: v.contiguous() for k, v in tensors.items()},
                                str(folder / "model.safetensors"))
    if uint32:
        _retype(folder / "model.safetensors", uint32)
    (folder / "config.json").write_text(json.dumps(config))
    return folder


def _retype(path, names):
    raw = path.read_bytes()
    n = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8:8 + n])
    for name in names:
        assert header[name]["dtype"] == "I32"
        header[name]["dtype"] = "U32"
    blob = json.dumps(header).encode()
    blob += b" " * (-len(blob) % 8)
    path.write_bytes(len(blob).to_bytes(8, "little") + blob + raw[8 + n:])


def words_of(tensors):
    return [k for k, v in tensors.items() if v.dtype == torch.int32]


def run(items, tensors):
    return {i.name: i.decode(*[tensors[n] for n in i.inputs]) if i.decode else tensors[i.inputs[0]]
            for i in items}


def catalogue(tensors):
    names = {torch.uint8: "U8", torch.int32: "U32", torch.float32: "F32", torch.bfloat16: "BF16",
             E4M3: "F8_E4M3", torch.float16: "F16", torch.int8: "I8", torch.int16: "U16"}
    return {k: (names[v.dtype], list(v.shape)) for k, v in tensors.items()}


# ----------------------------------------------------------------------------- MLX

@pytest.mark.parametrize("bits", [1, 2, 3, 4, 5, 6, 8])
def test_affine_values_at_every_width(bits):
    tensors, value = affine_module("m", 3, 128, bits, 64, seed=bits)
    block = {"bits": bits, "group_size": 64}
    out = run(mlxquant.read(catalogue(tensors), block), tensors)
    assert torch.equal(out["m.weight"], value)


def test_unpack_bits_reads_across_byte_boundaries():
    values = torch.tensor([[31, 0, 17, 5, 30, 2, 9, 1]])
    packed = torch.tensor([list((sum(v << (5 * i) for i, v in enumerate(values[0].tolist()))).to_bytes(5, "little"))],
                          dtype=torch.uint8)
    assert torch.equal(mlxquant.unpack_bits(packed, 5), values.to(torch.int32))


def float_module(mode, rows=2, cols=64, seed=1):
    g = torch.Generator().manual_seed(seed)
    bits, group = mlxquant.FLOAT_MODES[mode]
    groups = cols // group
    if mode == "mxfp8":
        w = (torch.randn(rows, cols, generator=g) * 3).to(E4M3)
        packed = w.view(torch.uint8).view(torch.int32)
        values = w.float()
    else:
        codes = torch.randint(0, 16, (rows, cols), generator=g)
        packed = nibbles(codes).view(torch.int32)
        values = lut(codes)
    if mode == "nvfp4":
        scales = (torch.rand(rows, groups, generator=g) * 0.5 + 0.01).to(E4M3)
        stored, factor = scales.view(torch.uint8), scales.float()
    else:
        stored = torch.randint(115, 132, (rows, groups), generator=g, dtype=torch.uint8)
        factor = 2.0 ** (stored.float() - 127)
    expected = values * factor.repeat_interleave(group, 1)
    return {"m.weight": packed, "m.scales": stored}, expected


@pytest.mark.parametrize("mode", ["mxfp4", "mxfp8", "nvfp4"])
def test_float_modes(mode):
    tensors, expected = float_module(mode)
    bits, group = mlxquant.FLOAT_MODES[mode]
    block = {"bits": bits, "group_size": group, "mode": mode}
    cat = catalogue(tensors)
    out = run(mlxquant.read(cat, block), tensors)
    assert torch.equal(out["m.weight"], expected.to(torch.bfloat16))


def test_tensor_scales_multiply_an_nvfp4_layer():
    tensors, expected = float_module("nvfp4")
    block = {"bits": 4, "group_size": 16, "mode": "nvfp4"}
    for suffix, divisor in ((".weight_scale_2", 1.0), (".global_scale", 2688.0)):
        extra = {**tensors, f"m{suffix}": torch.tensor([5376.0, 2688.0])}
        out = run(mlxquant.read(catalogue(extra), block), extra)["m.weight"]
        factor = torch.tensor([[5376.0], [2688.0]]) / divisor
        assert torch.equal(out, (expected * factor).to(torch.bfloat16))
    one = {**tensors, "m.weight_scale_2": torch.tensor([2.0])}
    out = run(mlxquant.read(catalogue(one), block), one)["m.weight"]
    assert torch.equal(out, (expected * 2).to(torch.bfloat16))


def test_float_dtype_modes_are_told_apart_by_shape_and_config():
    assert mlxquant.resolve_settings("a", 8, "U8", 4, {"bits": 4, "group_size": 64}) == ("nvfp4", 4, 16)
    assert mlxquant.resolve_settings("a", 8, "U8", 2, {}) == ("mxfp4", 4, 32)
    assert mlxquant.resolve_settings("a", 16, "U8", 2, {}) == ("mxfp8", 8, 32)
    with pytest.raises(QuantFormatError, match="says mxfp4"):
        mlxquant.resolve_settings("a", 8, "U8", 4, {"mode": "mxfp4"})
    with pytest.raises(QuantFormatError, match="no MLX float mode"):
        mlxquant.resolve_settings("a", 5, "U8", 3, {})


def test_a_per_layer_setting_wins_and_is_found_with_or_without_the_prefix():
    block = {"bits": 4, "group_size": 64, "x.gate": {"bits": 8, "group_size": 64}}
    assert mlxquant.resolve_settings("x.gate", 16, "F32", 1, block) == ("affine", 8, 64)
    assert mlxquant.resolve_settings("language_model.x.gate", 16, "F32", 1, block) == ("affine", 8, 64)
    with pytest.raises(QuantFormatError, match="don't match"):
        mlxquant.resolve_settings("y", 16, "F32", 1, block)
    with pytest.raises(QuantFormatError, match="don't match"):
        mlxquant.resolve_settings("y", 8, "F32", 1, {"bits": 4, "group_size": 64, "mode": "nvfp4"})


@pytest.mark.parametrize(("change", "message"), [
    (lambda t: t.pop("m.weight"), "no m.weight"),
    (lambda t: t.pop("m.biases"), "scales and biases"),
    (lambda t: t.__setitem__("m.weight", t["m.weight"].to(torch.float32)), "packs quantised weights into U32"),
    (lambda t: t.__setitem__("m.scales", torch.zeros(5, 2)), "don't line up"),
    (lambda t: t.__setitem__("m.biases", t["m.biases"].to(torch.uint8)), "not a float"),
    (lambda t: t.__setitem__("o.biases", torch.zeros(2)), "no matching"),
    (lambda t: t.__setitem__("o.weight", torch.zeros(2, 2, dtype=torch.int32)), "no matching"),
    (lambda t: t.__setitem__("m.weight_scale_2", torch.tensor([1.0])), "no matching"),
    (lambda t: t.__setitem__("m.weight", torch.zeros(3, 0, dtype=torch.int32)), "empty axis"),
])
def test_malformed_mlx_tensors_are_refused(change, message):
    tensors, _ = affine_module("m", 3, 128, 4, 64)
    change(tensors)
    with pytest.raises(QuantFormatError, match=message):
        mlxquant.read(catalogue(tensors), {"bits": 4, "group_size": 64})


def test_unknown_mode_and_a_checkpoint_with_no_scales_are_refused():
    with pytest.raises(QuantFormatError, match="isn't one of"):
        mlxquant.read({}, {"mode": "cactus"})
    with pytest.raises(QuantFormatError, match="no tensor has scales"):
        mlxquant.read({"a.weight": ("BF16", [2])}, {})


def test_only_integer_blocks_without_a_method_are_mlx():
    assert mlxquant.is_block({"bits": 4, "group_size": 64})
    assert not mlxquant.is_block({"bits": 4, "group_size": 64, "quant_method": "gptq"})
    assert not mlxquant.is_block({"load_in_4bit": True})
    assert not mlxquant.is_block(None)


# ----------------------------------------------------------------------------- ModelOpt

def nvfp4_module(name, rows, cols, seed=2, scale_2=True):
    g = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, 16, (rows, cols), generator=g)
    scales = (torch.rand(rows, cols // 16, generator=g) + 0.01).to(E4M3)
    tensors = {f"{name}.weight": nibbles(codes), f"{name}.weight_scale": scales,
               f"{name}.input_scale": torch.tensor(1.0)}
    value = lut(codes) * scales.float().repeat_interleave(16, 1)
    if scale_2:
        tensors[f"{name}.weight_scale_2"] = torch.tensor(0.125)
        value = value * 0.125
    return tensors, value.to(torch.bfloat16)


def read_one(tensors, **kwargs):
    return run(fp4quant.read(catalogue(tensors), **kwargs), tensors)


def test_nvfp4_values_and_dropped_calibration():
    tensors, value = nvfp4_module("a.q_proj", 3, 48)
    tensors["a.q_proj.k_scale"] = torch.tensor(1.0)
    tensors["a.norm.weight"] = torch.ones(4, dtype=torch.bfloat16)
    out = read_one(tensors)
    assert sorted(out) == ["a.norm.weight", "a.q_proj.weight"]
    assert torch.equal(out["a.q_proj.weight"], value)


def test_nvfp4_with_no_second_scale_and_a_per_expert_one():
    tensors, value = nvfp4_module("m", 2, 32, scale_2=False)
    assert torch.equal(read_one(tensors)["m.weight"], value)
    tensors["m.weight_scale_2"] = torch.tensor([2.0, 4.0])
    assert torch.equal(read_one(tensors)["m.weight"],
                       (value.float() * torch.tensor([[2.0], [4.0]])).to(torch.bfloat16))


def test_mxfp4_mxfp8_and_fp8():
    g = torch.Generator().manual_seed(3)
    codes = torch.randint(0, 16, (2, 64), generator=g)
    e = torch.tensor([[120, 130], [125, 127]], dtype=torch.uint8)
    out = read_one({"m.weight": nibbles(codes), "m.weight_scale": e})["m.weight"]
    assert torch.equal(out, (lut(codes) * (2.0 ** (e.float() - 127)).repeat_interleave(32, 1)).to(torch.bfloat16))

    w = torch.randn(2, 64, generator=g).to(E4M3)
    out = read_one({"m.weight": w, "m.weight_scale_inv": e})["m.weight"]
    assert torch.equal(out, (w.float() * (2.0 ** (e.float() - 127)).repeat_interleave(32, 1)).to(torch.bfloat16))

    out = read_one({"m.weight": w, "m.weight_scale": torch.tensor(0.5)})["m.weight"]
    assert torch.equal(out, (w.float() * 0.5).to(torch.bfloat16))
    out = read_one({"m.weight": w, "m.weight_scale": torch.tensor([[0.5], [2.0]])})["m.weight"]
    assert torch.equal(out, (w.float() * torch.tensor([[0.5], [2.0]])).to(torch.bfloat16))


@pytest.mark.parametrize(("change", "message"), [
    (lambda t: t.pop("m.weight"), "no m.weight"),
    (lambda t: t.__setitem__("m.weight", torch.zeros(16, dtype=torch.uint8)), "too few dimensions"),
    (lambda t: t.__setitem__("m.weight_scale", torch.zeros(3, 2).to(E4M3)), "no format this reader"),
    (lambda t: t.__setitem__("m.weight_scale", torch.zeros(2, 3).to(E4M3)), "no format this reader"),
    (lambda t: t.__setitem__("m.weight_scale_2", torch.zeros(5)), "a F32 tensor of shape"),
    (lambda t: t.__setitem__("m.weight_scale_inv", torch.zeros(2, 2).to(E4M3)), "more than one"),
    (lambda t: t.__setitem__("x.packed", torch.zeros(2, 8, dtype=torch.uint8)), "no rule for"),
    (lambda t: t.__setitem__("x.weight", torch.zeros(2, 8).to(E4M3)), "no rule for"),
    (lambda t: t.__setitem__("x.weight_scale_2", torch.zeros(1)), "no rule for"),
])
def test_malformed_modelopt_tensors_are_refused(change, message):
    tensors, _ = nvfp4_module("m", 2, 32)
    change(tensors)
    with pytest.raises(QuantFormatError, match=message):
        fp4quant.read(catalogue(tensors))


def test_a_second_scale_only_belongs_to_nvfp4():
    w = torch.zeros(2, 64).to(E4M3)
    tensors = {"m.weight": w, "m.weight_scale": torch.tensor(1.0), "m.weight_scale_2": torch.tensor(1.0)}
    with pytest.raises(QuantFormatError, match="second scale"):
        fp4quant.read(catalogue(tensors))


def test_a_reserved_scale_byte_and_an_overflow_are_refused():
    w = torch.zeros(1, 16, dtype=torch.uint8)
    with pytest.raises(QuantFormatError, match="reserves as NaN"):
        read_one({"m.weight": w, "m.weight_scale": torch.tensor([[255]], dtype=torch.uint8)})
    with pytest.raises(QuantFormatError, match="infinity"):
        read_one({"m.weight": torch.full((1, 16), 0x77, dtype=torch.uint8),
                  "m.weight_scale": torch.tensor([[254]], dtype=torch.uint8)})


def test_huge_and_many_axis_shapes_are_refused():
    with pytest.raises(QuantFormatError, match="dimensions"):
        quantcommon.checked_shape("x", [1] * 9)
    with pytest.raises(QuantFormatError, match="expands past"):
        quantcommon.checked_shape("x", [1 << 20, 1 << 20])


def test_chunked_decoding_matches_whole(monkeypatch):
    tensors, value = nvfp4_module("m", 7, 64)
    monkeypatch.setattr(quantcommon, "CHUNK_VALUES", 100)
    assert torch.equal(read_one(tensors)["m.weight"], value)


# ----------------------------------------------------------------------------- compressed scales

def encode_csf(scales):
    """`csf` written from the description: 16-row slabs of row bases then 4-bit codes."""
    rows, cols = scales.shape
    fixed, exceptions = [], []
    for slab in scales.split(16):
        bases, codes = [], []
        for r, row in enumerate(slab.tolist()):
            base = min(sorted(row)[1], 240)
            bases.append(base)
            packed = []
            for c, v in enumerate(row):
                code = v - base
                if not 0 <= code < 16:
                    exceptions.append((len(fixed) * 16 * cols + r * cols + c) | (v << 24))
                    code = 0
                packed.append(code)
            codes += [packed[i] | (packed[i + 1] << 4) for i in range(0, cols, 2)]
        fixed.append(bases + codes)
    words = torch.tensor(sorted(exceptions, key=lambda w: w & 0xFFFFFF), dtype=torch.int64)
    return torch.tensor(fixed, dtype=torch.uint8), words.to(torch.int32)


def encode_csf32(scales):
    rows, cols = scales.shape
    blocks = [(128 * tr + 32 * b, 4 * tc + 2 * p, tr * -(-cols // 4) + tc)
              for tr in range(-(-rows // 128)) for tc in range(-(-cols // 4))
              for p in range(2) for b in range(4)]
    blocks = [(r, c, t // 32) for r, c, t in blocks if r < rows and c < cols]
    bases = [min(int(v) for v in row) for row in scales]
    bases = [min(b, 240) for b in bases]
    codes, page_bases, offsets, words = [], [], [], []
    page = -1
    for r0, c0, p in blocks:
        if p != page:
            page = p
            page_bases.append(2 * len(words))
            offsets.append(0)
            start = len(words)
        width = min(cols - c0, 2)
        values = []
        for i in range(32):
            for j in range(width):
                v = int(scales[r0 + i, c0 + j])
                code = v - bases[r0 + i]
                if not 0 <= code < 16:
                    words.append((i * 2 + j) | (v << 8))
                    code = 0
                values.append(code)
        codes += [values[k] | (values[k + 1] << 4) for k in range(0, len(values), 2)]
        offsets.append(len(words) - start)
    return (torch.tensor(bases, dtype=torch.uint8), torch.tensor(codes, dtype=torch.uint8),
            torch.tensor(page_bases, dtype=torch.int32), torch.tensor(offsets, dtype=torch.int16),
            torch.tensor(words, dtype=torch.int32).to(torch.int16))


def scale_matrix(rows, cols, seed=5):
    g = torch.Generator().manual_seed(seed)
    out = torch.randint(100, 112, (rows, cols), generator=g, dtype=torch.uint8)
    out[torch.rand(rows, cols, generator=g) < 0.03] = 7
    return out


def test_csf_rebuilds_the_exact_bytes():
    scales = scale_matrix(48, 6)
    assert torch.equal(fp4quant.decode_csf(*encode_csf(scales)), scales)


@pytest.mark.parametrize(("rows", "cols"), [(32, 2), (160, 7 * 2), (4096, 6)])
def test_csf32_rebuilds_the_exact_bytes(rows, cols):
    scales = scale_matrix(rows, cols)
    assert torch.equal(fp4quant.decode_csf32(*encode_csf32(scales)), scales)


def packed_checkpoint(streams_of, names, scales):
    tensors, _ = nvfp4_module("m", scales.shape[0], scales.shape[1] * 16)
    tensors["m.weight_scale"] = scales.view(E4M3)
    plain = read_one(tensors)["m.weight"]
    del tensors["m.weight_scale"]
    dtypes = {"nvfp4_csf_fixed": "U8", "nvfp4_csf_exceptions": "U32", "csf32_bases": "U8",
              "csf32_codes": "U8", "csf32_page_bases": "U32", "csf32_offsets": "U16",
              "csf32_exceptions": "U16"}
    cat = catalogue(tensors)
    for name, stream in zip(names, streams_of(scales), strict=True):
        tensors[f"m.weight_scale.{name}"] = stream
        cat[f"m.weight_scale.{name}"] = (dtypes[name], list(stream.shape))
    return tensors, cat, plain


@pytest.mark.parametrize(("encoder", "names"), [(encode_csf, fp4quant.CSF_STREAMS),
                                                (encode_csf32, fp4quant.CSF32_STREAMS)])
def test_a_compressed_scale_layer_reads_like_the_plain_one(encoder, names):
    tensors, cat, plain = packed_checkpoint(encoder, names, scale_matrix(32, 4))
    out = run(fp4quant.read(cat), tensors)
    assert torch.equal(out["m.weight"], plain)


def test_broken_compressed_scales_are_refused():
    tensors, cat, _ = packed_checkpoint(encode_csf, fp4quant.CSF_STREAMS, scale_matrix(32, 4))
    missing = {k: v for k, v in cat.items() if not k.endswith("exceptions")}
    with pytest.raises(QuantFormatError, match="complete set"):
        fp4quant.read(missing)
    wrong = dict(cat)
    wrong["m.weight_scale.nvfp4_csf_fixed"] = ("U32", cat["m.weight_scale.nvfp4_csf_fixed"][1])
    with pytest.raises(QuantFormatError, match="is U32"):
        fp4quant.read(wrong)
    with pytest.raises(QuantFormatError, match="stream of shape"):
        fp4quant.csf_shape("m", [2, 17])
    with pytest.raises(QuantFormatError, match="24 bit"):
        fp4quant.csf_shape("m", [1 << 16, 16 * 200])
    with pytest.raises(QuantFormatError, match="rows and"):
        fp4quant.csf32_shape("m", [31], [62])
    fixed, words = encode_csf(scale_matrix(32, 4))
    high = fixed.clone()
    high[0, 0] = 255
    with pytest.raises(QuantFormatError, match="row base"):
        fp4quant.decode_csf(high, words)
    with pytest.raises(QuantFormatError, match="increasing and in range"):
        fp4quant.decode_csf(fixed, torch.tensor([5000], dtype=torch.int32))


@pytest.mark.parametrize(("index", "change", "message"), [
    (0, lambda t: torch.full_like(t, 255), "row base"),
    (2, lambda t: t + 2, "exception index is inconsistent"),
    (3, lambda t: t[:-1], "index sizes"),
    (4, lambda t: torch.cat((t, t[:1])), "inconsistent"),
    (4, lambda t: t * 0 + 200, "increasing and in range"),
])
def test_broken_csf32_streams_are_refused(index, change, message):
    scales = scale_matrix(32, 4)
    scales[3, 1] = 7
    scales[5, 0] = 7
    streams = list(encode_csf32(scales))
    streams[index] = change(streams[index])
    with pytest.raises(QuantFormatError, match=message):
        fp4quant.decode_csf32(*streams)


# ----------------------------------------------------------------------------- layout

def item(name, shape):
    return Item(name, tuple(shape), (name,))


def test_layout_renames_transposes_and_splits_experts():
    data = {"language_model.model.a.weight": torch.arange(6.).reshape(2, 3),
            "conv.weight": torch.arange(12.).reshape(2, 3, 2),
            "mlp.switch_mlp.gate_proj.weight": torch.arange(12.).reshape(2, 3, 2),
            "mlp.switch_mlp.down_proj.weight": torch.arange(4.).reshape(2, 2)}
    expected = {"model.language_model.a.weight": (2, 3), "conv.weight": (2, 2, 3),
                "mlp.experts.0.gate_proj.weight": (3, 2), "mlp.experts.1.gate_proj.weight": (3, 2),
                "mlp.experts.down_proj.weight": (2, 2), "lm_head.weight": (2, 2), "x.inv_freq": (4,)}
    out = expand.fit_layout([item(k, v.shape) for k, v in data.items()], expected, tied={"lm_head.weight"})
    values = run(out, data)
    assert torch.equal(values["conv.weight"], data["conv.weight"].permute(0, 2, 1))
    assert torch.equal(values["mlp.experts.1.gate_proj.weight"], data["mlp.switch_mlp.gate_proj.weight"][1])
    assert torch.equal(values["model.language_model.a.weight"], data["language_model.model.a.weight"])
    assert "mlp.experts.down_proj.weight" in values


def test_layout_refuses_unfilled_wrong_and_clashing_weights():
    with pytest.raises(QuantFormatError, match="unfilled"):
        expand.fit_layout([item("a.weight", (2,))], {"a.weight": (2,), "b.weight": (2,)})
    with pytest.raises(QuantFormatError, match="wrong shape"):
        expand.fit_layout([item("a.weight", (2, 2))], {"a.weight": (2, 3)})
    with pytest.raises(QuantFormatError, match="same model weight"):
        expand.fit_layout([item("a.weight", (2,)), item("language_model.a.weight", (2,))], {"a.weight": (2,)})


def test_padding_is_trimmed_only_on_decoded_tensors_within_a_group():
    tensors, value = nvfp4_module("m", 2, 32)
    items = fp4quant.read(catalogue(tensors))
    out = expand.trim_padding(items, {"m.weight": (2, 20)})
    assert torch.equal(run(out, tensors)["m.weight"], value[:, :20])
    assert expand.trim_padding(items, {"m.weight": (2, 200)}) == items
    assert expand.trim_padding(items, {}) == items


# ----------------------------------------------------------------------------- the checkpoint

def tiny_qwen3():
    return transformers.Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                    num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                                    tie_word_embeddings=True)


def mlx_checkpoint(folder, *, bits=4, group=32):
    torch.manual_seed(0)
    model = transformers.AutoModelForCausalLM.from_config(tiny_qwen3())
    state = {k: v.detach().float() for k, v in model.state_dict().items() if k != "lm_head.weight"}
    tensors, want = {}, {}
    for name, value in state.items():
        if value.ndim == 2 and value.shape[1] % group == 0:
            module = name.removesuffix(".weight")
            made, values = affine_module(module, value.shape[0], value.shape[1], bits, group)
            tensors.update(made)
            want[name] = values
        else:
            tensors[name] = value.to(torch.bfloat16)
            want[name] = tensors[name]
    config = tiny_qwen3().to_dict()
    config["quantization"] = {"bits": bits, "group_size": group}
    config["quantization_config"] = dict(config["quantization"])
    write(folder, tensors, config, uint32=words_of(tensors))
    (folder / "tokenizer_config.json").write_text("{}")
    (folder / ".cache").mkdir()
    return folder, want


def test_an_mlx_checkpoint_becomes_a_plain_one_transformers_loads(tmp_path):
    src, want = mlx_checkpoint(tmp_path / "src")
    assert plan(str(src)).kind == "packed"
    lines = []
    out = tmp_path / "out"
    summary = expand.convert(src, out, log=lines.append)
    assert not summary["reused"]
    assert summary["tensors_expanded"] > 0
    assert plan(str(out)).kind == "plain"
    assert (out / "tokenizer_config.json").exists()
    assert not (out / ".cache").exists()
    loaded = transformers.AutoModelForCausalLM.from_pretrained(out, dtype=torch.bfloat16)
    for name, value in want.items():
        assert torch.equal(loaded.state_dict()[name], value), name
    again = expand.convert(src, out, log=lines.append)
    assert again["reused"]
    (src / "tokenizer_config.json").write_text('{"changed": true}')
    with pytest.raises(QuantFormatError, match="already exists"):
        expand.convert(src, out, log=lines.append)
    (out / expand.MARKER_NAME).write_text("[1]")
    with pytest.raises(QuantFormatError, match="already exists"):
        expand.convert(src, out, log=lines.append)


def test_a_modelopt_checkpoint_in_shards_keeps_its_index(tmp_path):
    src = tmp_path / "src"
    tensors, value = nvfp4_module("model.layers.0.mlp.up_proj", 64, 32)
    config = tiny_qwen3().to_dict()
    config["quantization_config"] = {"quant_method": "modelopt", "quant_algo": "NVFP4"}
    write(src, tensors, config)
    (src / "model.safetensors").rename(src / "model-00001-of-00001.safetensors")
    (src / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": dict.fromkeys(tensors, "model-00001-of-00001.safetensors")}))
    (src / "hf_quant_config.json").write_text("{}")
    assert plan(str(src), forward_only=False).kind == "packed"
    out = tmp_path / "out"
    stale = tmp_path / "out.partial"
    stale.mkdir()
    os.utime(stale, (0, 0))
    assert expand.main([str(src), str(out)]) == 0
    assert not stale.exists()
    assert not (out / "hf_quant_config.json").exists()
    index = json.loads((out / "model.safetensors.index.json").read_text())
    assert list(index["weight_map"]) == ["model.layers.0.mlp.up_proj.weight"]
    got = safetensors_torch.load_file(str(out / "model-00001-of-00001.safetensors"))
    assert torch.equal(got["model.layers.0.mlp.up_proj.weight"], value)


def test_a_model_transformers_cannot_build_still_expands_modelopt_and_refuses_mlx(tmp_path):
    tensors, _ = nvfp4_module("a", 2, 32)
    src = write(tmp_path / "n", tensors, {"model_type": "nope",
                                          "quantization_config": {"quant_method": "modelopt"}})
    lines = []
    expand.convert(src, tmp_path / "o", log=lines.append)
    assert any("padding was not checked" in line for line in lines)
    tensors, _ = affine_module("m", 2, 64, 4, 64)
    src = write(tmp_path / "m", tensors, {"model_type": "nope", "quantization": {"bits": 4, "group_size": 64}},
                uint32=words_of(tensors))
    with pytest.raises(QuantFormatError, match="can't build"):
        expand.plan_conversion(src)


def test_a_failed_conversion_leaves_nothing(tmp_path):
    w = torch.zeros(1, 16, dtype=torch.uint8)
    src = write(tmp_path / "s", {"m.weight": w, "m.weight_scale": torch.tensor([[255]], dtype=torch.uint8)},
                {"quantization_config": {"quant_method": "modelopt"}})
    with pytest.raises(SystemExit, match="reserves as NaN"):
        expand.main([str(src), str(tmp_path / "o")])
    assert not (tmp_path / "o").exists()
    assert not (tmp_path / "o.partial").exists()


@pytest.mark.parametrize(("setup", "message"), [
    (lambda d: None, "not a folder"),
    (lambda d: d.mkdir(), "readable config.json"),
    (lambda d: (d.mkdir(), (d / "config.json").write_text("[]")), "not a JSON object"),
    (lambda d: (d.mkdir(), (d / "config.json").write_text("{}")), "not an MLX or NVIDIA"),
])
def test_bad_sources_are_refused(tmp_path, setup, message):
    src = tmp_path / "s"
    setup(src)
    with pytest.raises(QuantFormatError, match=message):
        expand.plan_conversion(src)


def test_oversized_config_tensor_count_and_stray_directory(tmp_path, monkeypatch):
    src, _ = mlx_checkpoint(tmp_path / "s")
    monkeypatch.setattr(expand, "MAX_TENSORS", 1)
    with pytest.raises(QuantFormatError, match="tensors, and at most"):
        expand.plan_conversion(src)
    monkeypatch.undo()
    (src / "sub").symlink_to(tmp_path / "nowhere")
    with pytest.raises(QuantFormatError, match="not a plain file"):
        expand.convert(src, tmp_path / "o")
    (src / "sub").unlink()
    monkeypatch.setattr(expand, "MAX_CONFIG_BYTES", 10)
    with pytest.raises(QuantFormatError, match="over 10 bytes"):
        expand.read_config(src)


def as_mlx_export(folder, model_type):
    config = json.loads((folder / "config.json").read_text())
    (folder / "config.json").write_text(json.dumps({**config, "model_type": model_type}))


@pytest.mark.parametrize("quantised", [True, False])
def test_an_mlx_model_type_spelling_is_read_as_the_transformers_one(tmp_path, monkeypatch, quantised):
    monkeypatch.setitem(expand._MLX_TYPES, "qwen3-mlx", "qwen3")
    if quantised:
        src, want = mlx_checkpoint(tmp_path / "src")
    else:
        model = transformers.AutoModelForCausalLM.from_config(tiny_qwen3())
        want = {k: v.to(torch.bfloat16) for k, v in model.state_dict().items() if k != "lm_head.weight"}
        src = write(tmp_path / "src", want, model.config.to_dict())
    as_mlx_export(src, "qwen3-mlx")

    expand.convert(src, tmp_path / "out", log=lambda _: None)

    config = json.loads((tmp_path / "out" / "config.json").read_text())
    assert config["model_type"] == "qwen3"
    assert expand.quant_block(config) is None
    _, info = transformers.AutoModelForCausalLM.from_pretrained(tmp_path / "out", output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"] and not info["mismatched_keys"]


def test_lfm2_vl_as_mlx_spells_it_is_an_mlx_export_even_unquantised():
    assert expand.quant_block({"model_type": "lfm2-vl"}) == ("mlx", {})
    assert expand.quant_block({"model_type": "lfm2_vl"}) is None
    block = {"bits": 4, "group_size": 64}
    assert expand.quant_block({"model_type": "lfm2-vl", "quantization": block}) == ("mlx", block)
    assert expand.plain_config({"model_type": "lfm2-vl", "quantization": block}) == {"model_type": "lfm2_vl"}


def test_nested_quantisation_blocks_are_found_and_removed():
    nested = {"text_config": {"quantization_config": {"quant_method": "modelopt"}}}
    assert expand.quant_block(nested)[0] == "modelopt"
    assert expand.plain_config(nested) == {"text_config": {}}
    assert expand.quant_block({"quantization_config": {"quant_method": "gptq"}}) is None


def test_multimodal_shapes_and_bad_dtypes(tmp_path):
    config = {"model_type": "qwen2_vl", "text_config": {"vocab_size": 64, "hidden_size": 32,
                                                          "num_hidden_layers": 1, "num_attention_heads": 2,
                                                          "intermediate_size": 64, "num_key_value_heads": 1,
                                                          "rope_scaling": {"type": "mrope",
                                                                           "mrope_section": [2, 3, 3]}},
              "vision_config": {"depth": 1, "embed_dim": 32, "num_heads": 2, "hidden_size": 32}}
    shapes, _ = expand.expected_shapes(config)
    assert any("visual" in n for n in shapes)
    bad = expand._Source(tmp_path, {"x": ("f", type("E", (), {"dtype": "F4", "shape": [1]})())})
    with pytest.raises(QuantFormatError, match="can't be read"):
        bad.load(("x",))


# ----------------------------------------------------------------------------- family layouts

def test_fused_experts_join_gate_first_and_rename_down():
    data = {"model.layers.0.mlp.switch_mlp.gate_proj.weight": torch.arange(12.).reshape(2, 2, 3),
            "model.layers.0.mlp.switch_mlp.up_proj.weight": -torch.arange(12.).reshape(2, 2, 3),
            "model.layers.0.mlp.switch_mlp.down_proj.weight": torch.arange(12.).reshape(2, 3, 2),
            "x.experts.switch_glu.down_proj.weight": torch.ones(2, 2, 2)}
    expected = {"model.layers.0.mlp.experts.gate_up_proj": (2, 4, 3),
                "model.layers.0.mlp.experts.down_proj": (2, 3, 2), "x.experts.down_proj": (2, 2, 2)}
    out = expand.fit_layout([item(k, v.shape) for k, v in data.items()], expected)
    values = run(out, data)
    assert torch.equal(values["model.layers.0.mlp.experts.gate_up_proj"],
                       torch.cat((data["model.layers.0.mlp.switch_mlp.gate_proj.weight"],
                                  data["model.layers.0.mlp.switch_mlp.up_proj.weight"]), 1))
    assert sorted(values) == sorted(expected)
    fused = expand.fuse_experts([item(k, v.shape) for k, v in data.items()], {})
    assert [i.name for i in fused] == list(data)


def test_fusing_decodes_both_halves():
    g, gv = affine_module("a.switch_mlp.gate_proj", 2, 64, 4, 64, seed=1)
    u, uv = affine_module("a.switch_mlp.up_proj", 2, 64, 4, 64, seed=2)
    tensors = {k: v.unsqueeze(0) for k, v in {**g, **u}.items()}
    block = {"bits": 4, "group_size": 64}
    out = expand.fit_layout(mlxquant.read(catalogue(tensors), block),
                            {"a.experts.gate_up_proj": (1, 4, 64)})
    assert torch.equal(run(out, tensors)["a.experts.gate_up_proj"], torch.cat((gv, uv)).unsqueeze(0))


@pytest.mark.parametrize(("stored", "wanted"), [
    ("model.layers.0.self_attn.gate_proj.weight", "model.layers.0.self_attn.g_proj.weight"),
    ("model.layers.0.feed_forward.up_proj.weight", "model.layers.0.feed_forward.w3.weight"),
    ("language_model.model.norm.weight", "model.text_model.norm.weight"),
    ("vision_model.a.weight", "model.vision_model.a.weight"),
    ("language_model.model.embed_norm.weight", "model.language_model.embed_tokens.embed_norm.weight"),
])
def test_family_spellings_are_matched(stored, wanted):
    out = expand.fit_layout([item(stored, (2, 2))], {wanted: (2, 2)})
    assert [i.name for i in out] == [wanted]


def test_a_padded_lm_head_is_cut_to_the_vocabulary():
    data = {"lm_head.weight": torch.arange(10.).reshape(5, 2)}
    out = expand.fit_layout([item("lm_head.weight", (5, 2))], {"lm_head.weight": (3, 2)})
    assert torch.equal(run(out, data)["lm_head.weight"], data["lm_head.weight"][:3])


def test_block_scaled_fp8_and_underscore_names():
    g = torch.Generator().manual_seed(7)
    w = torch.randn(4, 6, generator=g).to(E4M3)
    scale = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    out = read_one({"m.weight": w, "m.weight_scale_inv": scale})["m.weight"]
    want = w.float() * scale.repeat_interleave(2, 0).repeat_interleave(3, 1)
    assert torch.equal(out, want.to(torch.bfloat16))
    e = torch.full((2, 64, 2), 127, dtype=torch.uint8)
    w = torch.randn(2, 64, 64, generator=g).to(E4M3)
    out = read_one({"m.experts.down_proj": w, "m.experts.down_proj_scale": e})["m.experts.down_proj"]
    assert torch.equal(out, w.float().to(torch.bfloat16))


def test_a_per_expert_amax_over_its_denominator_scales_nvfp4():
    tensors, value = nvfp4_module("e.w13", 2, 32, scale_2=False)
    tensors = {k.replace("e.w13.", "e.w13_"): v for k, v in tensors.items()}
    del tensors["e.w13_input_scale"]
    tensors["e.w13_weight_amax"] = torch.tensor([6.0, 12.0])
    tensors["e.w13_weight_outer_scale_denominator"] = torch.tensor([3.0])
    out = read_one(tensors)
    assert list(out) == ["e.w13_weight"]
    assert torch.equal(out["e.w13_weight"], (value.float() * torch.tensor([[2.0], [4.0]])).to(torch.bfloat16))


def test_amax_beside_an_mxfp8_weight_is_only_calibration():
    w = torch.zeros(2, 64).to(E4M3)
    out = read_one({"m.weight": w, "m.weight_scale": torch.full((2, 2), 127, dtype=torch.uint8),
                    "m.weight_amax": torch.tensor([1.0]), "m.weight_outer_scale_denominator": torch.tensor([1.0])})
    assert list(out) == ["m.weight"]
    nv, _ = nvfp4_module("n", 2, 32, scale_2=False)
    nv["n.weight_amax"] = torch.ones(3)
    nv["n.weight_outer_scale_denominator"] = torch.ones(1)
    with pytest.raises(QuantFormatError, match="tensor of shape"):
        read_one(nv)


def test_shards_share_one_scale():
    w = torch.randn(2, 64).to(E4M3)
    out = read_one({"e.shard_0.weight": w, "e.shards.1.weight": w, "e.weight_scale": torch.tensor([0.5])})
    assert sorted(out) == ["e.shard_0.weight", "e.shards.1.weight"]
    assert torch.equal(out["e.shard_0.weight"], (w.float() * 0.5).to(torch.bfloat16))
    with pytest.raises(QuantFormatError, match="one shared scale"):
        read_one({"e.shard_0.weight": w, "e.weight_scale": torch.ones(2)})


def test_non_finite_numbers_written_as_tags_still_build_the_model():
    config = tiny_qwen3().to_dict()
    config["some_limit"] = [0.0, {"__float__": "Infinity"}]
    shapes, _ = expand.expected_shapes(config)
    assert "model.embed_tokens.weight" in shapes


def test_mlx_shards_take_the_names_transformers_joins():
    stored = [item(f"language_model.model.ple.shards.{i}.weight", (2, 3)) for i in range(2)]
    out = expand.fit_layout(stored, {"model.language_model.ple.weight": (4, 3)})
    assert [i.name for i in out] == ["model.language_model.ple.shard_0.weight",
                                     "model.language_model.ple.shard_1.weight"]
    with pytest.raises(QuantFormatError, match="don't make"):
        expand.fit_layout(stored[:1], {"model.language_model.ple.weight": (4, 3)})
    with pytest.raises(QuantFormatError, match="unfilled"):
        expand.fit_layout([item("other.shards.0.weight", (2, 3))], {"a.weight": (2,)})


@pytest.mark.parametrize(("stored", "wanted"), [
    ("language_model.model.layers.0.controllers.attn.gain_weight",
     "model.language_model.layers.0.q_message_gate.message_gate_proj.weight"),
    ("language_model.model.layers.0.controllers.mlp.down_weight",
     "model.language_model.layers.0.mlp_message_gate.down_proj.weight"),
    ("language_model.model.layers.0.mlp.gate_weight", "model.language_model.layers.0.mlp.gate.weight"),
    ("language_model.model.layers.0.self_attn.k_sconv.conv.weight",
     "model.language_model.layers.0.self_attn.k_proj.sconv.conv1d.weight"),
    ("language_model.model.layers.0.self_attn.gate_proj.weight",
     "model.language_model.layers.0.self_attn.o_proj.gate_proj.weight"),
    ("language_model.model.layers.0.self_attn.q_scale",
     "model.language_model.layers.0.self_attn.q_proj.norm.scale"),
    ("language_model.model.message_queries", "model.language_model.message_input.query"),
    ("vision_tower.proj_in.weight", "model.vision_tower.merger.linear_1.weight"),
    ("vision_adapter.fc1.weight", "model.vision_adapter.fc1.weight"),
    ("vision_tower.patchifier.weight", "model.vision_tower.patch_embed.weight"),
])
def test_inkling_and_vision_spellings(stored, wanted):
    out = expand.fit_layout([item(stored, (2, 2))], {wanted: (2, 2)})
    assert [i.name for i in out] == [wanted]


def test_the_architecture_the_config_names_decides_the_model():
    config = tiny_qwen3().to_dict()
    config["architectures"] = ["Qwen3Model"]
    shapes, _ = expand.expected_shapes(config)
    assert "embed_tokens.weight" in shapes
    config["architectures"] = ["NotAClass"]
    assert "model.embed_tokens.weight" in expand.expected_shapes(config)[0]


@pytest.mark.parametrize(("method", "message"), [
    ("unknown", "a checkpoint quantised in a way its config doesn't name"),
    ("aqlm", "a checkpoint quantised with aqlm"),
])
def test_the_editor_refusal_reads_as_a_sentence(monkeypatch, method, message):
    qc = {} if method == "unknown" else {"quant_method": method}
    monkeypatch.setattr(modelload, "_config_quantisation", lambda *a: qc)
    with pytest.raises(LoadRefusedError, match=message):
        plan("someone/model", forward_only=False)


def test_shapes_are_built_without_ever_reaching_repository_code(monkeypatch):
    seen = []
    monkeypatch.setattr("builtins.input", lambda *a: seen.append(a) or "y")
    elsewhere = {"AutoConfig": "someone/repo--configuration_x.XConfig",
                 "AutoModelForCausalLM": "someone/repo--modeling_x.XForCausalLM"}
    known = {**tiny_qwen3().to_dict(), "auto_map": elsewhere}
    assert "model.embed_tokens.weight" in expand.expected_shapes(known)[0]
    with pytest.raises(QuantFormatError, match="can't build"):
        expand.expected_shapes({"model_type": "tinyremote", "auto_map": elsewhere})
    assert not seen
