# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""GGUF, the first format of `unpackers`: a GGUF read back into a bf16 Hugging Face model folder.

WHY THIS EXISTS

Some models are published only as a GGUF. The measuring steps read a model through transformers, and
transformers reads a GGUF only for the designs in its own table (`GGUF_CONFIG_MAPPING`). A design missing
from that table, such as muse-glimmer, couldn't be measured at all, even when transformers runs the same
design from safetensors. This module is the general path: it rebuilds a bf16 safetensors folder from any
GGUF whose design is in `DESIGNS`, and that folder is then read like any other model.

HOW, TENSOR BY TENSOR

1. Names. llama.cpp's own name table (`gguf.get_tensor_name_map`) maps each Hugging Face name to a GGUF
   one. It is inverted for the file's design, and of the candidate Hugging Face names a GGUF name has,
   the one the Hugging Face model actually holds is taken. None, or two, is a refusal, never a guess.
2. Numbers. Every tensor is unpacked with `gguf.dequantize` (K-quants and IQ quants included) and cast
   to bfloat16, one tensor at a time, so a large model fits in ordinary memory.
3. What llama.cpp changed on the way in is undone, per design, as recorded in `DESIGNS`: the query and
   key rows reordered for its rotary layout, a constant added to some norms, and tensors it made up
   (which are checked against the setting they stand for, then dropped).
4. Shapes. Each tensor is checked against the shape the Hugging Face model, built on the `meta` device,
   expects. A missing or surplus tensor is a refusal.

The settings come from the GGUF's own metadata, laid over the base model's config.json when the GGUF
names a base model and that file can be read (it is JSON and carries no code). The GGUF wins on every
setting it records, so the result always matches the weights in the file.

WHAT IS LOST

A quantised GGUF's numbers were rounded when it was quantised, and unpacking can't undo that. The
result is the quantised model at bf16, not the original, and `unpackers.SIDECAR` says which quant type it came
from so every reading can say so.

WHAT IS REFUSED, WITH A REASON

A file that isn't a GGUF; a LoRA adapter (it is an edit, not a model); a vision tower on its own (an
mmproj file: text measuring doesn't read it); a design not in `DESIGNS` and not in transformers' table;
a design the installed `gguf` package doesn't know; a quant type the installed `gguf` package can't
unpack; and too little disk or memory, checked before the first byte is written.
"""

from __future__ import annotations

import dataclasses
import json
import os
import shutil

from . import unpackers
from .modelmap import GGUF_METADATA_SPELLINGS
from .unpackers import Plan, UnpackError

#: The GGUF types copied at full size. Every other type is quantised and is unpacked.
FULL_TYPES = ("F32", "F16", "BF16")

#: Tensors llama.cpp computes from the settings rather than copying from the model. They carry nothing
#: the settings don't, so they are dropped and named in the record.
DERIVED = ("rope_freqs",)


class GGUFImportError(UnpackError):
    """A GGUF this module won't rebuild, with the reason in plain words."""


@dataclasses.dataclass(frozen=True)
class Detail:
    """The GGUF part of a plan: the design, each GGUF tensor's Hugging Face name, and the tensors dropped."""

    architecture: str
    design: object
    mapping: dict
    dropped: list


@dataclasses.dataclass(frozen=True)
class Design:
    """What llama.cpp's converter did to one design on the way into a GGUF, so it can be undone.

    model_type: transformers' config name for the rebuilt model.
    text_prefix: where llama.cpp's `model.` names sit in the Hugging Face class (a multimodal class
      keeps its text model one level down).
    permute_qk: the query and key rows were reordered from the rotate-half layout to the interleaved one.
    shift: (Hugging Face name suffix, amount llama.cpp added) pairs; the amount is taken off again.
    synthesised: GGUF tensor kinds llama.cpp made up from a setting; checked, then dropped.
    absent: Hugging Face module prefixes a text GGUF never holds (a vision tower).
    text_config: the key the text settings sit under in a multimodal config, or None.
    """

    model_type: str
    text_prefix: str = "model."
    permute_qk: bool = False
    shift: tuple = ()
    synthesised: tuple = ()
    absent: tuple = ()
    text_config: str | None = None


#: The designs this module rebuilds, by llama.cpp's architecture name. Each entry is what llama.cpp's
#: converter for that design does, read from its source (`conversion/<design>.py`), not inferred.
DESIGNS = {
    "llama": Design("llama", permute_qk=True),
    "qwen2": Design("qwen2"),
    "qwen3": Design("qwen3"),
    # conversion/muse_glimmer.py: q and k unpermuted for ggml's interleaved rope, 1.0 added to the four
    # centred layer norms, q_norm and k_norm synthesised from qk_scale_factor. The vision tower goes to a
    # separate mmproj file, so a text GGUF never holds it.
    "muse-glimmer": Design(
        "muse_glimmer",
        text_prefix="model.language_model.",
        permute_qk=True,
        shift=(("layernorm.weight", 1.0),),
        synthesised=("attn_q_norm", "attn_k_norm"),
        absent=("model.vision_tower.", "model.vision_adapter.", "model.vision_projection."),
        text_config="text_config",
    ),
}

#: GGUF settings every design shares, and the Hugging Face setting each one is.
#: The shared spellings are the model map's own (`modelmap.GGUF_METADATA_SPELLINGS`, the one resolver), less the
#: expert counts a dense rebuild doesn't set; the two the map has no use for are added here.
_COMMON_SETTINGS = {
    **{k: v for k, v in GGUF_METADATA_SPELLINGS.items() if not k.startswith("expert")},
    "attention.key_length": "head_dim",
    "attention.layer_norm_rms_epsilon": "rms_norm_eps",
}

#: Settings particular to one design, by llama.cpp's architecture name.
_DESIGN_SETTINGS = {
    "muse-glimmer": {
        "final_logit_softcapping": "final_logit_softcapping",
        "logit_scale": "output_multiplier",
        "attention.sliding_window": "sliding_window",
    },
}


# ----------------------------------------------------------------------------- what kind of file


def _gguf():
    """The `gguf` package, llama.cpp's own vendored one when this install carries it (see `llamagguf`)."""
    from . import llamagguf

    llamagguf.activate()
    import gguf

    return gguf


def _reader(path):
    GGUFReader = _gguf().GGUFReader

    try:
        return GGUFReader(path)
    except (ValueError, OSError, IndexError) as exc:
        raise GGUFImportError(f"{os.path.basename(path)} isn't a GGUF file this can read ({exc})") from exc


def field(reader, key, default=None):
    """The value of one metadata field, decoded, or `default` when the file doesn't record it."""
    item = reader.fields.get(key)
    if item is None:
        return default
    return item.contents()


def quant_type(reader):
    """The file's own quant label (`general.file_type`), such as Q3_K_M, or None when it records none."""
    from . import gguf_io

    value = field(reader, "general.file_type")
    return gguf_io.FILE_TYPES.get(value) if isinstance(value, int) else None


def kind_of(reader):
    """`model`, `adapter` (a LoRA) or `mmproj` (a vision tower on its own)."""
    declared = str(field(reader, "general.type", "model") or "model").lower()
    architecture = str(field(reader, "general.architecture", "") or "")
    if declared == "adapter" or field(reader, "adapter.type") is not None:
        return "adapter"
    if declared in ("mmproj", "clip-vision") or architecture == "clip":
        return "mmproj"
    return "model"


def refusal_for_kind(name, kind):
    """The sentence for a GGUF that isn't a whole model, or None when it is one."""
    if kind == "adapter":
        return (
            f"{name} is a LoRA adapter, an edit to another model, not a model itself. Open the model it "
            f"was made for; applying an adapter from a GGUF isn't supported."
        )
    if kind == "mmproj":
        return (
            f"{name} holds only a vision tower (an mmproj file). Measuring reads text, so it's skipped: "
            f"open the model's main GGUF instead."
        )
    return None


def native(architecture):
    """True when transformers reads this design from a GGUF itself, which is preferred."""
    from transformers.integrations.ggml import GGUF_CONFIG_MAPPING

    name = str(architecture).lower()
    spelled = {"qwen2moe": "qwen2_moe", "qwen3moe": "qwen3_moe", "gpt-oss": "gpt_oss", "minimax-m2": "minimax_m2"}.get(
        name, name
    )
    return spelled in GGUF_CONFIG_MAPPING


def supported(architecture):
    """Whether a GGUF of this design can be rebuilt, natively or here."""
    return native(architecture) or str(architecture).lower() in DESIGNS


def unsupported_reason(architecture):
    return (
        f"GGUF models of the {architecture or 'unnamed'} design can't be read yet: neither transformers "
        f"nor this tool knows how llama.cpp stored it. Open the original model instead."
    )


# ----------------------------------------------------------------------------- names


def _arch_enum(architecture):
    gguf = _gguf()
    for enum, name in gguf.MODEL_ARCH_NAMES.items():
        if name == architecture:
            return enum
    from . import llamagguf

    if llamagguf.source() == "vendored":
        raise GGUFImportError(
            f"llama.cpp, at the version this tool carries, doesn't know the {architecture} design, so its tensor "
            f"names can't be read back. A newer release of this tool may, so check for an update."
        )
    raise GGUFImportError(
        f"this install doesn't carry llama.cpp's gguf-py, and the gguf package that came with it doesn't know the "
        f"{architecture} design, so its tensor names can't be read back. Reinstall this tool from a release, which "
        f"carries gguf-py, then try again."
    )


def inverse_names(architecture, blocks):
    """GGUF base name -> the Hugging Face names llama.cpp maps to it, for this design."""
    gguf = _gguf()

    table = gguf.get_tensor_name_map(_arch_enum(architecture), blocks)
    out = {}
    for hf_name, (_kind, gguf_name) in table.mapping.items():
        out.setdefault(gguf_name, []).append(hf_name.removesuffix(".weight").removesuffix(".bias"))
    return out


def _split(name):
    for suffix in (".weight", ".bias"):
        if name.endswith(suffix):
            return name[: -len(suffix)], suffix
    return name, ""


def _kind(gguf_base):
    """`blk.3.attn_q` -> `attn_q`; `token_embd` -> `token_embd`."""
    parts = gguf_base.split(".")
    return ".".join(parts[2:]) if parts[0] == "blk" and len(parts) > 2 else gguf_base


def hf_name(gguf_name, inverse, design, expected):
    """The Hugging Face name for one GGUF tensor, or a `GGUFImportError` when there is none or more than one."""
    base, suffix = _split(gguf_name)
    found = set()
    for candidate in inverse.get(base, ()):
        placed = design.text_prefix + candidate[len("model.") :] if candidate.startswith("model.") else candidate
        for name in (placed + suffix, candidate + suffix):
            if name in expected:
                found.add(name)
                break
    if len(found) == 1:
        return found.pop()
    if not found:
        raise GGUFImportError(
            f"the GGUF tensor {gguf_name} has no place in the Hugging Face model, so the file "
            f"isn't the design it says it is"
        )
    raise GGUFImportError(f"the GGUF tensor {gguf_name} could be any of {sorted(found)}, so it isn't placed")


# ----------------------------------------------------------------------------- settings


def base_repo(reader):
    """The base model's Hub id, when the GGUF names one (`general.base_model.0.repo_url`), else None."""
    url = field(reader, "general.base_model.0.repo_url")
    if isinstance(url, str) and "huggingface.co/" in url:
        repo = url.split("huggingface.co/", 1)[1].strip("/")
        if repo.count("/") == 1:
            return repo
    org = field(reader, "general.base_model.0.organization")
    name = field(reader, "general.base_model.0.name")
    if isinstance(org, str) and isinstance(name, str) and org and name and " " not in org + name:
        return f"{org}/{name}"
    return None


def fetch_base_config(repo):
    """The base model's config.json from the Hub, as a dict. JSON only: no code is fetched or run."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo, "config.json")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _settings(reader, architecture):
    """The Hugging Face settings the GGUF records, for the text model."""
    out = {}
    for key, name in {**_COMMON_SETTINGS, **_DESIGN_SETTINGS.get(architecture, {})}.items():
        value = field(reader, f"{architecture}.{key}")
        if value is not None:
            out[name] = value
    theta = field(reader, f"{architecture}.rope.freq_base")
    if theta is not None:
        out["rope_parameters"] = {"rope_theta": float(theta), "rope_type": "default"}
    pattern = field(reader, f"{architecture}.attention.sliding_window_pattern")
    if isinstance(pattern, list) and pattern:
        out["layer_types"] = ["sliding_attention" if bool(p) else "full_attention" for p in pattern]
    tensors = {t.name: t for t in reader.tensors}
    embed = tensors.get("token_embd.weight")
    if embed is not None:
        out["vocab_size"] = int(max(int(d) for d in embed.shape))
    out["tie_word_embeddings"] = "output.weight" not in tensors
    if "blk.0.attn_q.bias" in tensors and architecture == "llama":
        out["attention_bias"] = True
    for key, name in (
        ("tokenizer.ggml.bos_token_id", "bos_token_id"),
        ("tokenizer.ggml.eos_token_id", "eos_token_id"),
        ("tokenizer.ggml.padding_token_id", "pad_token_id"),
    ):
        value = field(reader, key)
        if value is not None:
            out[name] = int(value)
    return out


def _synthesised_settings(reader, design, architecture):
    """Settings llama.cpp stored as made-up tensors, read back from them (muse-glimmer's qk_scale_factor)."""
    if architecture != "muse-glimmer":
        return {}
    dequantize = _gguf().dequantize

    tensors = {t.name: t for t in reader.tensors}
    q = tensors.get("blk.0.attn_q_norm.weight")
    if q is None:
        raise GGUFImportError(
            "the GGUF has no blk.0.attn_q_norm.weight, which llama.cpp writes for every "
            "muse-glimmer model, so the file isn't one"
        )
    values = dequantize(q.data, q.tensor_type).reshape(-1)
    return {"qk_scale_factor": round(float(values.mean()), 6)}


def build_config(reader, architecture, design, base=None):
    """`(config, notes)`: the transformers config for the rebuilt model.

    The GGUF's own settings win over the base model's config.json wherever both say something, because
    the weights are the GGUF's; each difference is noted.
    """
    import transformers

    notes = []
    text = _settings(reader, architecture)
    text.update(_synthesised_settings(reader, design, architecture))
    if base is not None and base.get("model_type") != design.model_type:
        notes.append(
            f"the base model's config is for {base.get('model_type')!r}, not {design.model_type!r}, so it wasn't used"
        )
        base = None
    whole = json.loads(json.dumps(base)) if base else {"model_type": design.model_type}
    target = whole.setdefault(design.text_config, {}) if design.text_config else whole
    for key, value in text.items():
        if key in target and target[key] != value and key != "layer_types":
            notes.append(f"{key} is {value!r} in the GGUF and {target[key]!r} in the base config; the GGUF's is used")
        target[key] = value
    if design.text_config:
        target.setdefault("model_type", f"{design.model_type}_text")
    whole.pop("architectures", None)
    whole.pop("quantization_config", None)
    try:
        config_class = transformers.CONFIG_MAPPING[design.model_type]
    except KeyError as exc:
        raise GGUFImportError(f"this transformers has no {design.model_type} model; update transformers") from exc
    try:
        config = config_class.from_dict(whole)
    except (TypeError, ValueError) as exc:
        raise GGUFImportError(
            f"the settings in the GGUF don't make a valid {design.model_type} config ({exc})"
        ) from exc
    return config, notes


def meta_model(config):
    """The Hugging Face model for `config`, built on the meta device (no numbers, no memory)."""
    import torch
    import transformers

    errors = []
    for auto in (transformers.AutoModelForCausalLM, transformers.AutoModelForImageTextToText):
        try:
            with torch.device("meta"):
                return auto.from_config(config)
        except (ValueError, KeyError) as exc:
            errors.append(str(exc).splitlines()[0])
    raise GGUFImportError(f"the {config.model_type} design isn't a text model this can rebuild ({errors[-1]})")


def _expected(model):
    expected, seen = {}, set()
    for name, tensor in model.state_dict(keep_vars=True).items():
        # A tied weight is one tensor under two names; it is stored once, under its first.
        if id(tensor) in seen:
            continue
        seen.add(id(tensor))
        expected[name] = tuple(tensor.shape)
    return expected


# ----------------------------------------------------------------------------- the plan


def _unpackable(type_names):
    quants = _gguf().quants

    traits = getattr(quants, "_type_traits", None)
    if traits is None:
        return []
    known = {t.name for t in traits}
    return sorted(n for n in set(type_names) if n not in FULL_TYPES and n not in known)


def plan(path, *, base_config=None, fetch=fetch_base_config, local_config=None):
    """Read the GGUF's header and work out the Hugging Face model it becomes, without reading any numbers.

    `base_config` is a config dict to start from; when None, `local_config` (a config.json beside the
    GGUF) is tried, then the base model the GGUF names, read with `fetch`. A base config that can't be
    read is noted, never fatal: the GGUF's own settings make a whole config.
    """
    path = str(path)
    name = os.path.basename(path)
    reader = _reader(path)
    refusal = refusal_for_kind(name, kind_of(reader))
    if refusal:
        raise GGUFImportError(refusal)
    architecture = str(field(reader, "general.architecture", "") or "")
    design = DESIGNS.get(architecture.lower())
    if design is None:
        raise GGUFImportError(unsupported_reason(architecture))
    types = [t.tensor_type.name for t in reader.tensors]
    missing = _unpackable(types)
    if missing:
        raise GGUFImportError(
            f"the gguf reader this tool carries can't unpack the {', '.join(missing)} quant type, so "
            f"this file can't be read. Use a GGUF of the same model at another quant type, or check for a newer "
            f"release of this tool."
        )
    notes = []
    repo = base_repo(reader)
    if base_config is None and local_config is not None and os.path.isfile(local_config):
        try:
            with open(local_config, encoding="utf-8") as fh:
                base_config = json.load(fh)
        except (OSError, ValueError) as exc:
            notes.append(f"the config.json beside the GGUF couldn't be read ({exc})")
    if base_config is None and repo and fetch is not None:
        try:
            base_config = fetch(repo)
        except Exception as exc:
            notes.append(
                f"the base model's config ({repo}) couldn't be read ({type(exc).__name__}: {exc}); the "
                f"GGUF's own settings were used"
            )
    config, more = build_config(reader, architecture, design, base_config)
    notes += more
    model = meta_model(config)
    expected = _expected(model)
    absent = unpackers.check_absent(design.absent)
    blocks = int(field(reader, f"{architecture}.block_count", 0) or 0)
    inverse = inverse_names(architecture, blocks)
    mapping, dropped = {}, []
    for tensor in reader.tensors:
        base, _suffix = _split(tensor.name)
        kind = _kind(base)
        if kind in design.synthesised or kind in DERIVED:
            dropped.append(tensor.name)
            continue
        mapping[tensor.name] = hf_name(tensor.name, inverse, design, expected)
    targets = list(mapping.values())
    twice = sorted({t for t in targets if targets.count(t) > 1})
    if twice:
        raise GGUFImportError(f"{twice[0]} is held twice in the GGUF, so the file isn't one model")
    needed = {k for k in expected if not k.startswith(absent)}
    left = sorted(needed - set(targets))
    if left:
        more_words = f" and {len(left) - 5} more" if len(left) > 5 else ""
        raise GGUFImportError("the GGUF doesn't hold every tensor the model needs: " + ", ".join(left[:5]) + more_words)
    counts = [_count(tensor.shape) for tensor in reader.tensors]
    squeezed = sorted({t for t in types if t not in FULL_TYPES})
    return Plan(
        path=path,
        format="gguf",
        quant=quant_type(reader),
        squeezed=squeezed,
        config=config,
        model_class=type(model).__name__,
        expected=expected,
        absent=absent,
        weights=sum(counts),
        largest=max(counts or [0]),
        notes=notes,
        base_model=repo,
        detail=Detail(architecture=architecture, design=design, mapping=mapping, dropped=sorted(dropped)),
    )


def _count(shape):
    n = 1
    for d in shape:
        n *= int(d)
    return n


# ----------------------------------------------------------------------------- the numbers


def unpermute(tensor, heads):
    """Undo llama.cpp's rotary reorder of a query or key weight (or bias): interleaved back to rotate-half."""
    rows = tensor.shape[0]
    if heads <= 0 or rows % (heads * 2):
        raise GGUFImportError(f"a query or key tensor of {rows} rows can't be split into {heads} heads")
    rest = tuple(tensor.shape[1:])
    return tensor.reshape(heads, rows // heads // 2, 2, *rest).transpose(1, 2).reshape(rows, *rest)


def _heads(config):
    text = config.get_text_config()
    heads = int(text.num_attention_heads)
    return heads, int(getattr(text, "num_key_value_heads", None) or heads)


def _check_synthesised(kind, values, config):
    """Each made-up tensor must hold what its setting says, or the file isn't what it claims."""
    import torch

    text = config.get_text_config()
    want = float(getattr(text, "qk_scale_factor", 1.0)) if kind == "attn_q_norm" else 1.0
    if not torch.allclose(values.float(), torch.full_like(values.float(), want), rtol=1e-3, atol=1e-3):
        raise GGUFImportError(
            f"the GGUF's {kind} isn't the constant {want} llama.cpp writes, so it holds an edit this rebuild would lose"
        )


#: How many numbers are unpacked at once. A large tensor is unpacked a slice of rows at a time into its bf16 home,
#: so the 32 bit form of a 1.3 billion number embedding is never held whole.
CHUNK_NUMBERS = 32 * 1024 * 1024


def _unpack(item, dtype, shift=0.0):
    """One GGUF tensor as a `dtype` torch tensor, unpacked a slice of rows at a time; `shift` is taken off in 32 bit."""
    import numpy as np
    import torch

    gguf = _gguf()
    dequantize, quant_shape_from_byte_shape = gguf.dequantize, gguf.quants.quant_shape_from_byte_shape

    raw = item.data
    qtype = item.tensor_type
    if qtype.name in FULL_TYPES:
        shape = tuple(int(d) for d in raw.shape)
    else:
        shape = tuple(int(d) for d in quant_shape_from_byte_shape(raw.shape, qtype))
    cols = shape[-1] if shape else 1
    rows = raw.reshape(-1, raw.shape[-1]) if raw.ndim > 1 else raw.reshape(1, -1)
    out = torch.empty(shape, dtype=dtype)
    view = out.view(-1, cols)
    step = max(1, CHUNK_NUMBERS // max(cols, 1))
    for start in range(0, rows.shape[0], step):
        try:
            values = dequantize(rows[start : start + step], qtype)
        except NotImplementedError as exc:
            raise GGUFImportError(
                f"{item.name} is stored as {qtype.name}, which the gguf reader this tool carries can't unpack"
            ) from exc
        chunk = torch.from_numpy(np.array(values, dtype=np.float32, copy=True)).reshape(-1, cols)
        if shift:
            chunk -= shift
        view[start : start + chunk.shape[0]] = chunk.to(dtype)
    return out


def _squeeze_leading(tensor, want):
    """Drop the leading size 1 dimensions some GGUF writers pad a shape with, as in [1, 1, rows, cols]."""
    extra = tensor.dim() - len(want)
    if extra > 0 and all(d == 1 for d in tensor.shape[:extra]):
        return tensor.reshape(tensor.shape[extra:])
    return tensor


def tensors(found, *, dtype=None, reader=None):
    """Yield `(hf_name, tensor)` for every weight, unpacked, undone and cast to `dtype` (bf16), one at a time."""
    import torch

    dtype = dtype or torch.bfloat16
    reader = reader or _reader(found.path)
    detail = found.detail
    heads, kv_heads = _heads(found.config)
    for item in reader.tensors:
        base, _suffix = _split(item.name)
        kind = _kind(base)
        if kind in DERIVED:
            continue
        if kind in detail.design.synthesised:
            _check_synthesised(kind, _unpack(item, torch.float32), found.config)
            continue
        name = detail.mapping[item.name]
        shift = sum(amount for suffix, amount in detail.design.shift if name.endswith(suffix))
        tensor = _squeeze_leading(_unpack(item, dtype, shift), found.expected[name])
        if detail.design.permute_qk and kind in ("attn_q", "attn_k"):
            tensor = unpermute(tensor, heads if kind == "attn_q" else kv_heads)
        want = found.expected[name]
        if tuple(tensor.shape) != want:
            raise GGUFImportError(f"{name} came out as {list(tensor.shape)}, and the model needs {list(want)}")
        yield name, tensor


# ----------------------------------------------------------------------------- the folder


def _write_tokeniser(found, folder, beside):
    """Rebuild the tokeniser from the GGUF, else copy the one beside it. Returns None, or why neither worked."""
    try:
        from transformers import PreTrainedTokenizerFast
        from transformers.integrations.gguf import convert_gguf_tokenizer, get_gguf_tokenizer

        architecture, tokenizer_dict, extra = get_gguf_tokenizer(found.path)
        fast, more = convert_gguf_tokenizer(architecture, tokenizer_dict)
        tokeniser = PreTrainedTokenizerFast(tokenizer_object=fast, **{**extra, **more})
        tokeniser.save_pretrained(folder)
    except Exception as exc:  # a model without a tokeniser is still a model; said in the record
        why = f"{type(exc).__name__}: {str(exc)[:200]}"
    else:
        return None
    if beside and os.path.isfile(os.path.join(beside, "tokenizer.json")):
        for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja"):
            source = os.path.join(beside, name)
            if os.path.isfile(source):
                shutil.copyfile(source, os.path.join(folder, name))
        return None
    return f"its tokeniser couldn't be rebuilt from the GGUF ({why}), and none sits beside it"


def _chat_template(reader):
    value = field(reader, "tokenizer.chat_template")
    return value if isinstance(value, str) and value.strip() else None


def extras(found, folder, beside=None):
    """Write the tokeniser and chat template beside the weights. Returns None, or why the tokeniser couldn't be."""
    why = _write_tokeniser(found, folder, beside)
    template = _chat_template(_reader(found.path))
    if template and not os.path.isfile(os.path.join(folder, "chat_template.jinja")):
        with open(os.path.join(folder, "chat_template.jinja"), "w", encoding="utf-8") as fh:
            fh.write(template)
    return why


def gguf_files(folder):
    """The model GGUFs directly in `folder`, sorted, leaving out LoRA adapters and vision towers (mmproj)."""
    try:
        names = sorted(os.listdir(folder))
    except OSError:
        return []
    out = []
    for name in names:
        path = os.path.join(folder, name)
        if name.lower().endswith(".gguf") and os.path.isfile(path) and header_kind(path) == "model":
            out.append(name)
    return out


def header_kind(path):
    """`model`, `adapter` or `mmproj` for one GGUF, from its header alone; `model` when the header can't say."""
    from . import gguf_io

    try:
        metadata = gguf_io.read_header(path)["metadata"]
    except (gguf_io.GGUFError, OSError, ValueError, KeyError):
        return "model"
    declared = str(metadata.get("general.type") or "model").lower()
    if declared == "adapter" or "adapter.type" in metadata:
        return "adapter"
    if declared in ("mmproj", "clip-vision") or metadata.get("general.architecture") == "clip":
        return "mmproj"
    return "model"


def find(folder):
    """The GGUF in `folder` an unpack reads: the first model file by name, or None."""
    names = gguf_files(folder)
    return os.path.join(str(folder), names[0]) if names else None


def plan_folder(path, **options):
    """`plan`, reading a config.json beside the GGUF as the base config when one is there."""
    options.setdefault("local_config", os.path.join(os.path.dirname(str(path)), "config.json"))
    return plan(path, **options)


def convert(path, folder, *, found=None, beside=None, progress=None, memory=None, free=None, fetch=fetch_base_config):
    """Unpack the GGUF at `path` into a new bf16 folder. See `unpackers.unpack`."""
    return unpackers.unpack(
        UNPACKER, path, folder, found=found, beside=beside, progress=progress, memory=memory, free=free, fetch=fetch
    )


UNPACKER = unpackers.register(
    unpackers.Unpacker(name="gguf", find=find, plan=plan_folder, tensors=tensors, extras=extras)
)
