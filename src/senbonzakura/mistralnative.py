# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Write a transformers copy of a checkpoint in Mistral's native format.

The native format is `params.json` beside `consolidated*.safetensors`, with Mistral's own tensor
names. Two layouts are read: the dense text decoder (Mistral, Ministral, Devstral) and the same
decoder behind a Pixtral vision tower. Anything else in `params.json` is refused by name, and the
weights must be exactly the set the parameters describe.

The query and key projections are stored with their rows interleaved for a different rotary
convention, so they are reordered. FP8 weights are multiplied by their scale and written as
bfloat16. The output is written under a `.partial` name and renamed into place only when complete,
and a re-run on a finished output does nothing.

The tensor names and the row reordering follow the conversion scripts in transformers (Apache 2.0,
Hugging Face).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import torch
from safetensors import safe_open

from . import mxfp4
from ._prog import PROG
from .mxfp4 import _bf16_bytes, _discard_partial, _free_space_check, _hash_file, _write_index, _write_shard

MARKER_NAME = "senbonzakura-mistral.json"
MARKER_SCHEMA = 1
MAX_PARAMS_BYTES = 1 << 20
MAX_LAYERS = 1024
MAX_SIZE = 1 << 24
SHARD_BYTES = 5 << 30

_COMPANIONS = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
               "tokenizer.model", "tekken.json", "chat_template.jinja", "chat_template.json", "generation_config.json",
               "processor_config.json", "preprocessor_config.json", "SYSTEM_PROMPT.txt", "LICENSE", "README.md")

_KNOWN = frozenset({"dim", "n_layers", "head_dim", "hidden_dim", "n_heads", "n_kv_heads", "rope_theta", "norm_eps",
                    "vocab_size", "tied_embeddings", "max_position_embeddings", "max_seq_len", "llama_4_scaling",
                    "yarn", "quantization", "vision_encoder"})


class NativeFormatError(ValueError):
    """The folder can't be read as a Mistral native checkpoint."""


def _shards(src):
    return sorted(Path(src).glob("consolidated*.safetensors"))


def is_native(src):
    """Whether `src` is a folder holding only the native form of a model."""
    path = Path(src)
    return (path / "params.json").is_file() and not (path / "config.json").is_file() and bool(_shards(path))


def read_params(src):
    path = Path(src) / "params.json"
    try:
        if path.stat().st_size > MAX_PARAMS_BYTES:
            raise NativeFormatError(f"{path} is over {MAX_PARAMS_BYTES} bytes, which no real params.json is")
        params = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, RecursionError) as e:
        raise NativeFormatError(f"{src} has no readable params.json ({type(e).__name__}: {e})") from e
    if not isinstance(params, dict):
        raise NativeFormatError(f"{path} is not a JSON object")
    return params


def _count(params, key, *, limit=MAX_SIZE):
    value = params.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or not 0 < value <= limit:
        raise NativeFormatError(f"params.json: '{key}' must be a whole number between 1 and {limit}, not {value!r}")
    return value


def _number(params, key):
    value = params.get(key)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise NativeFormatError(f"params.json: '{key}' must be a number, not {value!r}")
    return float(value)


def _rope(params):
    theta = _number(params, "rope_theta")
    yarn = params.get("yarn")
    if not yarn:
        if params.get("llama_4_scaling"):
            raise NativeFormatError("params.json has llama_4_scaling without yarn, which this reader doesn't know")
        return {"rope_type": "default", "rope_theta": theta}
    scaling = params.get("llama_4_scaling") or {}
    return {"rope_type": "yarn", "rope_theta": theta, "factor": _number(yarn, "factor"),
            "beta_fast": _number(yarn, "beta"), "beta_slow": _number(yarn, "alpha"), "mscale": 1.0,
            "mscale_all_dim": 1.0 if scaling else 0.0,
            "llama_4_scaling_beta": _number(scaling, "beta") if scaling else 0.0,
            "original_max_position_embeddings": _count(yarn, "original_max_position_embeddings")}


def build_config(params):
    """The transformers `config.json` for `params`, refusing anything it would silently drop."""
    unknown = sorted(k for k, v in params.items() if k not in _KNOWN and v is not None)
    if unknown:
        raise NativeFormatError(
            f"params.json describes something this reader doesn't know ({', '.join(unknown)}). It reads the dense "
            f"Mistral decoder, with or without its vision tower.")
    heads = _count(params, "n_heads")
    text = {
        "hidden_size": _count(params, "dim"),
        "intermediate_size": _count(params, "hidden_dim"),
        "num_hidden_layers": _count(params, "n_layers", limit=MAX_LAYERS),
        "num_attention_heads": heads,
        "num_key_value_heads": _count(params, "n_kv_heads"),
        "head_dim": _count(params, "head_dim") if "head_dim" in params else params["dim"] // heads,
        "rms_norm_eps": _number(params, "norm_eps"),
        "vocab_size": _count(params, "vocab_size"),
        "hidden_act": "silu",
        "sliding_window": None,
        "tie_word_embeddings": bool(params.get("tied_embeddings")),
        "rope_parameters": _rope(params),
    }
    if "max_position_embeddings" in params:
        text["max_position_embeddings"] = _count(params, "max_position_embeddings")
    kind = "ministral3" if params.get("yarn") else "mistral"
    vision = params.get("vision_encoder")
    if vision is None:
        name = "Ministral3ForCausalLM" if kind == "ministral3" else "MistralForCausalLM"
        return {"architectures": [name], "model_type": kind, "dtype": "bfloat16", "bos_token_id": 1,
                "eos_token_id": 2, **text}
    if not isinstance(vision, dict) or vision.get("mm_projector_id") != "patch_merge" \
            or not vision.get("add_pre_mm_projector_layer_norm"):
        raise NativeFormatError("params.json has a vision tower other than the patch merging Pixtral one")
    width, tower_heads = _count(vision, "hidden_size"), _count(vision, "num_attention_heads")
    return {
        "architectures": ["Mistral3ForConditionalGeneration"], "model_type": "mistral3", "dtype": "bfloat16",
        "image_token_index": _count(vision, "image_token_id"),
        "spatial_merge_size": _count(vision, "spatial_merge_size"),
        "vision_feature_layer": -1, "projector_hidden_act": "gelu",
        "multimodal_projector_bias": bool(vision.get("adapter_bias")),
        "text_config": {"model_type": kind, **text},
        "vision_config": {
            "model_type": "pixtral", "hidden_size": width, "intermediate_size": _count(vision, "intermediate_size"),
            "num_hidden_layers": _count(vision, "num_hidden_layers", limit=MAX_LAYERS),
            "num_attention_heads": tower_heads, "head_dim": width // tower_heads, "hidden_act": "silu",
            "patch_size": _count(vision, "patch_size"), "image_size": _count(vision, "image_size"),
            "num_channels": _count(vision, "num_channels"),
            "rope_parameters": {"rope_type": "default", "rope_theta": _number(vision, "rope_theta")}},
    }


_ATTENTION = {"wq": "q_proj", "wk": "k_proj", "wv": "v_proj", "wo": "o_proj"}
_FEED_FORWARD = {"w1": "gate_proj", "w2": "down_proj", "w3": "up_proj"}
_FP8_EXTRAS = ("qscale_weight", "qscale_act")


def expected_tensors(config):
    """`{native name: (transformers name, heads to reorder rows by or 0)}` for every weight of `config`."""
    multimodal = config["model_type"] == "mistral3"
    text = config["text_config"] if multimodal else config
    prefix = "language_model." if multimodal else ""
    model = f"{prefix}model."
    out = {"tok_embeddings.weight": (f"{model}embed_tokens.weight", 0), "norm.weight": (f"{model}norm.weight", 0)}
    if not text["tie_word_embeddings"]:
        out["output.weight"] = (f"{prefix}lm_head.weight", 0)

    for i in range(text["num_hidden_layers"]):
        native, ours = f"layers.{i}", f"{model}layers.{i}"
        for theirs, name in _ATTENTION.items():
            heads = {"wq": text["num_attention_heads"], "wk": text["num_key_value_heads"]}.get(theirs, 0)
            out[f"{native}.attention.{theirs}.weight"] = (f"{ours}.self_attn.{name}.weight", heads)
        for theirs, name in _FEED_FORWARD.items():
            out[f"{native}.feed_forward.{theirs}.weight"] = (f"{ours}.mlp.{name}.weight", 0)
        out[f"{native}.attention_norm.weight"] = (f"{ours}.input_layernorm.weight", 0)
        out[f"{native}.ffn_norm.weight"] = (f"{ours}.post_attention_layernorm.weight", 0)
    if not multimodal:
        return out
    vision = config["vision_config"]
    for i in range(vision["num_hidden_layers"]):
        native, ours = f"vision_encoder.transformer.layers.{i}", f"vision_tower.transformer.layers.{i}"
        for theirs, name in _ATTENTION.items():
            heads = vision["num_attention_heads"] if theirs in ("wq", "wk") else 0
            out[f"{native}.attention.{theirs}.weight"] = (f"{ours}.attention.{name}.weight", heads)
        for theirs, name in _FEED_FORWARD.items():
            out[f"{native}.feed_forward.{theirs}.weight"] = (f"{ours}.feed_forward.{name}.weight", 0)
        for norm in ("attention_norm", "ffn_norm"):
            out[f"{native}.{norm}.weight"] = (f"{ours}.{norm}.weight", 0)
    out.update({
        "vision_encoder.ln_pre.weight": ("vision_tower.ln_pre.weight", 0),
        "vision_encoder.patch_conv.weight": ("vision_tower.patch_conv.weight", 0),
        "patch_merger.merging_layer.weight": ("multi_modal_projector.patch_merger.merging_layer.weight", 0),
        "pre_mm_projector_norm.weight": ("multi_modal_projector.norm.weight", 0),
        "vision_language_adapter.w_in.weight": ("multi_modal_projector.linear_1.weight", 0),
        "vision_language_adapter.w_out.weight": ("multi_modal_projector.linear_2.weight", 0),
    })
    if config["multimodal_projector_bias"]:
        for layer, name in (("w_in", "linear_1"), ("w_out", "linear_2")):
            out[f"vision_language_adapter.{layer}.bias"] = (f"multi_modal_projector.{name}.bias", 0)
    return out


def reorder_rows(weight, heads):
    """Regroup each head's rows from interleaved (real, imaginary) pairs into two halves."""
    rows, columns = weight.shape
    if rows % (2 * heads):
        raise NativeFormatError(f"a projection with {rows} rows can't be split into {heads} heads of even width")
    return weight.reshape(heads, rows // heads // 2, 2, columns).transpose(1, 2).reshape(rows, columns)


def plan(src):
    """The config and, per output shard, the tensors to write. Reads headers only."""
    config = build_config(read_params(src))
    expected = expected_tensors(config)
    found, shapes, scaled = {}, {}, set()
    for shard in _shards(src):
        try:
            with safe_open(str(shard), framework="pt") as handle:
                for name in handle.keys():  # noqa: SIM118 (safe_open is not a mapping)
                    base, _, leaf = name.rpartition(".")
                    if leaf in _FP8_EXTRAS or base.endswith("_fake_quantizer"):
                        if leaf == "qscale_weight":
                            scaled.add(f"{base}.weight")
                        found.setdefault(name, shard)
                        continue
                    found[name] = shard
                    shapes[name] = handle.get_slice(name).get_shape()
        except Exception as e:  # safetensors raises its own type, which is not an OSError or a ValueError
            raise NativeFormatError(f"{shard} is not a readable safetensors file ({type(e).__name__}: {e})") from e
    if not found:
        raise NativeFormatError(f"{src} has no consolidated*.safetensors to read")
    missing = sorted(set(expected) - set(shapes))
    extra = sorted(set(shapes) - set(expected))
    if missing or extra:
        raise NativeFormatError(
            f"the weights don't match params.json: {len(missing)} missing (first: {missing[:3]}), "
            f"{len(extra)} unexpected (first: {extra[:3]})")
    shards, group, size = [], [], 0
    for native, (name, heads) in expected.items():
        nbytes = 2
        for n in shapes[native]:
            nbytes *= n
        if group and size + nbytes > SHARD_BYTES:
            shards.append(group)
            group, size = [], 0
        group.append((native, name, shapes[native], nbytes, heads))
        size += nbytes
    shards.append(group)
    return {"config": config, "found": found, "scaled": scaled, "shards": shards,
            "bytes": sum(item[3] for g in shards for item in g)}


def _producer(found, scaled, native, heads):
    def produce():
        with safe_open(str(found[native]), framework="pt") as handle:
            weight = handle.get_tensor(native)
        if native in scaled:
            scale_name = f"{native.rpartition('.')[0]}.qscale_weight"
            with safe_open(str(found[scale_name]), framework="pt") as handle:
                weight = weight.float() * handle.get_tensor(scale_name).float()
        elif weight.dtype == torch.float8_e4m3fn:
            raise NativeFormatError(f"{native} is FP8 with no scale stored beside it")
        if heads:
            weight = reorder_rows(weight, heads)
        return _bf16_bytes(weight.to(torch.bfloat16).contiguous())

    return produce


def _fingerprint(src):
    h = hashlib.sha256()
    for path in [Path(src) / "params.json", *_shards(src)]:
        _hash_file(h, path.name, path)
    return h.hexdigest()


def _already_written(out, fingerprint):
    try:
        marker = json.loads((out / MARKER_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return marker.get("schema") == MARKER_SCHEMA and marker.get("source_fingerprint") == fingerprint


def convert(src, out, *, log=print):
    """Write a transformers bfloat16 copy of the native checkpoint `src` at `out`, and return a summary."""
    src, out = Path(src), Path(out)
    started = time.monotonic()
    if not (src / "tokenizer.json").is_file() and not (src / "tokenizer.model").is_file():
        raise NativeFormatError(
            f"{src} has no tokenizer.json or tokenizer.model, and tekken.json alone can't be read. Copy "
            f"tokenizer.json and tokenizer_config.json from the same model's transformers files into it.")
    todo = plan(src)
    fingerprint = _fingerprint(src)
    count = sum(len(g) for g in todo["shards"])
    if out.exists():
        if _already_written(out, fingerprint):
            log(f"  {out} already holds this conversion of this exact source, so nothing was written")
            return {"out": str(out), "reused": True, "tensors": count}
        raise NativeFormatError(f"{out} already exists and is not a conversion of this exact source. "
                                f"Choose another output, or remove {out} yourself.")
    log(f"converting {src.name} from Mistral's native format: {count} tensor(s), {todo['bytes'] / 1e9:.2f} GB")
    _free_space_check(out, todo["bytes"], log)
    partial = out.with_name(out.name + mxfp4.PARTIAL_SUFFIX)
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    try:
        written = {}
        total = len(todo["shards"])
        for index, group in enumerate(todo["shards"], 1):
            shard = "model.safetensors" if total == 1 else f"model-{index:05d}-of-{total:05d}.safetensors"
            _write_shard(partial / shard, [
                (name, "BF16", shape, nbytes, _producer(todo["found"], todo["scaled"], native, heads))
                for native, name, shape, nbytes, heads in group])
            written[shard] = [name for _, name, *_ in group]
            log(f"  wrote {shard}: {len(group)} tensor(s)")
        if total > 1:
            _write_index(partial, written, todo["bytes"])
        (partial / "config.json").write_text(json.dumps(todo["config"], indent=2) + "\n", encoding="utf-8")
        for name in _COMPANIONS:
            if (src / name).is_file():
                shutil.copy2(src / name, partial / name)
        marker = {"schema": MARKER_SCHEMA, "source_fingerprint": fingerprint, "tensors": count}
        (partial / MARKER_NAME).write_text(json.dumps(marker, indent=2) + "\n", encoding="utf-8")
        os.replace(partial, out)
    except BaseException as primary:
        _discard_partial(partial, primary, log)
        raise
    log(f"  wrote {out} in {time.monotonic() - started:.0f}s")
    return {"out": str(out), "reused": False, "tensors": count, "bytes": todo["bytes"]}


def main(argv=None):
    from .argresolve import ParserThatNamesUnknownFlags
    ap = ParserThatNamesUnknownFlags(
        allow_abbrev=False, prog="python -m senbonzakura.mistralnative",
        description="Write a transformers copy of a checkpoint in Mistral's native format (params.json with "
                    "consolidated safetensors), so it can be measured and edited. The source is left untouched.")
    ap.add_argument("src", help="local folder holding params.json and consolidated*.safetensors")
    ap.add_argument("out", help="folder to create for the transformers copy; must not exist yet")
    a = ap.parse_args(argv)
    try:
        convert(a.src, a.out, log=lambda m: print(m, flush=True))
    except (NativeFormatError, mxfp4.Mxfp4Error) as e:
        raise SystemExit(f"{PROG}: {e}") from e
    return 0


if __name__ == "__main__":   # pragma: no cover
    raise SystemExit(main())
