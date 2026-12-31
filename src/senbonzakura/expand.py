# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Write a bfloat16 copy of an MLX or NVIDIA Model Optimizer packed checkpoint.

The same answer `mxfp4` gives for gpt-oss: every reader and editor in this package consumes an
ordinary checkpoint, so a packed one is expanded once, on disk, a tensor at a time. `mlxquant` and
`fp4quant` say how each stored tensor is decoded; this module reads, lays out and writes.

MLX checkpoints are also named and shaped the MLX way (convolutions channels last, experts stacked
into one tensor), so their tensors are matched against the model transformers would build, and
a checkpoint that would leave any weight of that model unfilled is refused.

The output is written under a `.partial` name and renamed into place only when complete, and a
re-run on a finished output does nothing.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path

import torch

from . import fp4quant, mlxquant, modelmap, mxfp4, safeweights, streaming
from ._prog import PROG
from .crashsafe import atomic_write
from .mxfp4 import (
    _bf16_bytes,
    _catalogue,
    _discard_partial,
    _free_space_check,
    _hash_file,
    _shards,
    _write_index,
    _write_shard,
)
from .quantcommon import Item, QuantFormatError

MARKER_NAME = "senbonzakura-expand.json"
MARKER_SCHEMA = 1
#: A partial copy left untouched this long belongs to a run that is gone.
ABANDONED_AFTER_S = 24 * 60 * 60
MAX_CONFIG_BYTES = 32 << 20
MAX_TENSORS = 2_000_000

#: Files of the packed checkpoint that would tell a loader the output is still quantised.
_LEFT_BEHIND = ("hf_quant_config.json",)
_QUANT_KEYS = ("quantization", "quantization_config")

_TORCH_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64,
                 "U8": torch.uint8, "F8_E4M3": torch.uint8, "I8": torch.int8, "I16": torch.int16,
                 "U16": torch.int16, "I32": torch.int32, "U32": torch.int32, "I64": torch.int64}

#: How an MLX (mlx-lm, mlx-vlm) name prefix is spelled by transformers.
_PREFIXES = (("", ""), ("language_model.model.", "model.language_model."), ("language_model.lm_head", "lm_head"),
             ("language_model.", ""), ("language_model.", "model."), ("vision_tower.", "model.visual."),
             ("vision_tower.", "model.vision_tower."), ("multi_modal_projector.", "model.multi_modal_projector."),
             ("model.", "model.language_model."), ("language_model.model.", "model.text_model."), ("", "model."),
             ("language_model.model.embed_norm.", "model.language_model.embed_tokens.embed_norm."))

#: Where MLX puts stacked experts, and what transformers calls the same place.
_CONTAINERS = ((".switch_mlp.", ".experts."), (".experts.switch_glu.", ".experts."))

#: MLX names for leaves that transformers spells otherwise (LFM's gated MLP, gates and vision norms).
_LEAVES = ((".self_attn.gate_proj.", ".self_attn.g_proj."), (".feed_forward.gate_proj.", ".feed_forward.w1."),
           (".feed_forward.down_proj.", ".feed_forward.w2."), (".feed_forward.up_proj.", ".feed_forward.w3."),
           (".self_attn.k_layernorm.", ".self_attn.k_norm."), (".self_attn.q_layernorm.", ".self_attn.q_norm."),
           (".patchifier.", ".patch_embed."))

#: Inkling's MLX spellings. mlx-vlm's `sanitize` names them (MIT licence, the mlx-vlm authors) and
#: transformers' conversion table names the other side (Apache 2.0, Hugging Face).
_INKLING = tuple((re.compile(a), b) for a, b in (
    (r"controllers\.attn\.", "q_message_gate."), (r"controllers\.(k|v|mlp)\.", r"\1_message_gate."),
    (r"\.down_weight$", ".down_proj.weight"), (r"\.forget_weight$", ".forget_gate_proj.weight"),
    (r"\.gain_weight$", ".message_gate_proj.weight"), (r"\.mlp\.gate_weight$", ".mlp.gate.weight"),
    (r"\.mlp\.e_score_correction_bias$", ".mlp.gate.e_score_correction_bias"),
    (r"\.self_attn\.gate_proj\.", ".self_attn.o_proj.gate_proj."),
    (r"\.self_attn\.(q|k|v|o)_proj\.weight$", r".self_attn.\1_proj.linear.weight"),
    (r"\.self_attn\.(k|v)_sconv\.", r".self_attn.\1_proj.sconv."),
    (r"\.self_attn\.r_proj\.", ".self_attn.relative_position_bias.linear."),
    (r"\.self_attn\.rel_proj$", ".self_attn.relative_position_bias.proj"),
    (r"\.self_attn\.rel_scale$", ".self_attn.relative_position_bias.norm.scale"),
    (r"\.self_attn\.q_scale$", ".self_attn.q_proj.norm.scale"),
    (r"attn_sconv\.", "post_attention_convolution."), (r"mlp_sconv\.", "post_mlp_convolution."),
    (r"(convolution|sconv)\.conv\.weight$", r"\1.conv1d.weight"),
    (r"message_queries$", "message_input.query"),
    (r"vision_tower\.proj_in\.", "vision_tower.merger.linear_1."),
    (r"vision_tower\.proj_out\.", "vision_tower.merger.linear_2."),
    (r"position_embedding$", "position_embedding.weight"),
))

#: How MLX numbers a weight split over several tensors, and how transformers does.
_MLX_SHARD = re.compile(r"\.shards\.(\d+)\.weight$")

#: Channels-last convolution weights, by rank: how to bring MLX's axes into torch's order.
_CONV_ORDER = {3: (0, 2, 1), 4: (0, 3, 1, 2), 5: (0, 4, 1, 2, 3)}


#: Model types only MLX exports spell this way, and transformers' spelling. Their tensors are in the
#: MLX layout whether or not they are quantised.
_MLX_TYPES = {"lfm2-vl": "lfm2_vl"}


# ----------------------------------------------------------------------------- what a config says

def quant_block(config):
    """`(kind, block)` for a config this module expands, where kind is `mlx` or `modelopt`; else None.

    An MLX export that isn't quantised has an empty block.
    """
    for scope in (config, *(config.get(k) for k in modelmap.NESTED_CONFIG_KEYS)):
        if not isinstance(scope, dict):
            continue
        for key in _QUANT_KEYS:
            block = scope.get(key)
            if isinstance(block, dict) and str(block.get("quant_method", "")).lower() in fp4quant.METHODS:
                return "modelopt", block
            if mlxquant.is_block(block):
                return "mlx", block
    if config.get("model_type") in _MLX_TYPES:
        return "mlx", {}
    return None


def read_config(src):
    path = Path(src) / "config.json"
    try:
        if path.stat().st_size > MAX_CONFIG_BYTES:
            raise QuantFormatError(f"{path} is over {MAX_CONFIG_BYTES} bytes, which no real config is")
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as e:
        if isinstance(e, QuantFormatError):
            raise
        raise QuantFormatError(f"{src} has no readable config.json ({type(e).__name__}: {e})") from e
    if not isinstance(config, dict):
        raise QuantFormatError(f"{path} is not a JSON object")
    return config


def plain_config(config):
    """The config with every quantisation block removed, and an MLX model type spelled for transformers."""
    out = {k: v for k, v in config.items() if k not in _QUANT_KEYS}
    if out.get("model_type") in _MLX_TYPES:
        out["model_type"] = _MLX_TYPES[out["model_type"]]
    for key in modelmap.NESTED_CONFIG_KEYS:
        if isinstance(out.get(key), dict):
            out[key] = plain_config(out[key])
    return out


def expected_shapes(config):
    """`({name: shape}, tied names)` for the model transformers builds from `config`, on no device.

    No code from the model's repository is run.
    """
    import transformers
    from transformers.models.auto import modeling_auto

    try:
        with tempfile.TemporaryDirectory(prefix="senbon-shapes-") as folder:
            built_in = {k: v for k, v in plain_config(config).items() if k != "auto_map"}
            Path(folder, "config.json").write_text(json.dumps(built_in), encoding="utf-8")
            cfg = safeweights.load_pretrained_config(transformers.AutoConfig, folder)
        named = next(iter(config.get("architectures") or ()), None)
        model_class = getattr(transformers, named, None) if isinstance(named, str) else None
        with torch.device("meta"):
            if isinstance(model_class, type) and issubclass(model_class, transformers.PreTrainedModel):
                model = model_class(cfg)
            else:
                causal = type(cfg) in modeling_auto.MODEL_FOR_CAUSAL_LM_MAPPING
                auto = transformers.AutoModelForCausalLM if causal else transformers.AutoModelForImageTextToText
                model = auto.from_config(cfg, trust_remote_code=False)
    except (KeyError, ValueError, TypeError, AttributeError, RuntimeError, NotImplementedError, OSError) as e:
        raise QuantFormatError(
            f"transformers can't build a {config.get('model_type')!r} model, so the MLX tensor layout "
            f"can't be matched ({type(e).__name__}: {e})") from e
    shapes = {name: tuple(t.shape) for name, t in model.state_dict().items()}
    return shapes, set(getattr(model, "all_tied_weights_keys", None) or ())


# ----------------------------------------------------------------------------- layout

def _renames(name):
    for old, new in _PREFIXES:
        if not name.startswith(old):
            continue
        renamed = new + name[len(old):]
        forms = [renamed]
        for container, spelled in _CONTAINERS:
            if container in forms[-1]:
                forms.append(forms[-1].replace(container, spelled))
        for form in forms:
            yield form
            for leaf, spelled in _LEAVES:
                if leaf in form:
                    yield form.replace(leaf, spelled)
            yield _inkling(form)


def _inkling(name):
    for pattern, spelled in _INKLING:
        name = pattern.sub(spelled, name)
    return name


def name_shards(items, expected):
    """Give a weight MLX splits into `shards.N` the `shard_N` names transformers joins on load.

    Returns the items and the model weights their pieces fill together.
    """
    groups = {}
    for index, item in enumerate(items):
        found = _MLX_SHARD.search(item.name)
        if found is None:
            continue
        for name in _renames(item.name):
            stem = name[: _MLX_SHARD.search(name).start()] if _MLX_SHARD.search(name) else None
            if stem and f"{stem}.weight" in expected:
                groups.setdefault(stem, []).append((index, int(found.group(1))))
                break
    out, filled = list(items), set()
    for stem, members in groups.items():
        rows = sum(items[i].shape[0] for i, _ in members)
        want = expected[f"{stem}.weight"]
        if rows != want[0] or sorted(n for _, n in members) != list(range(len(members))):
            raise QuantFormatError(f"{stem}: {len(members)} shards of {rows} rows don't make the model's {want[0]}")
        for i, number in members:
            out[i] = Item(f"{stem}.shard_{number}.weight", items[i].shape, items[i].inputs, items[i].decode)
        filled.add(f"{stem}.weight")
    return out, filled


def _concat(first, second):
    def decode(*tensors):
        a, b = tensors[: len(first.inputs)], tensors[len(first.inputs):]
        return torch.cat((first.decode(*a) if first.decode else a[0],
                          second.decode(*b) if second.decode else b[0]), dim=1).contiguous()
    return decode


def fuse_experts(items, expected):
    """Join stacked MoE weights where the model keeps them fused.

    transformers holds the experts of several families as `experts.gate_up_proj` (gate first, then
    up, along the rows) and `experts.down_proj`, each one tensor of `[experts, rows, columns]`.
    """
    by_name = {i.name: i for i in items}
    out, used = [], set()
    for item in items:
        if item.name in used:
            continue
        for name in _renames(item.name):
            stem, _, leaf = name.rpartition(".experts.")
            if not stem or leaf not in ("down_proj.weight", "gate_proj.weight"):
                continue
            if leaf == "down_proj.weight" and f"{stem}.experts.down_proj" in expected:
                out.append(Item(f"{stem}.experts.down_proj", item.shape, item.inputs, item.decode))
                used.add(item.name)
                break
            fused = f"{stem}.experts.gate_up_proj"
            up = by_name.get(item.name.replace("gate_proj.weight", "up_proj.weight"))
            if leaf == "gate_proj.weight" and fused in expected and up is not None and len(up.shape) == 3:
                shape = (item.shape[0], item.shape[1] + up.shape[1], item.shape[2])
                out.append(Item(fused, shape, item.inputs + up.inputs, _concat(item, up)))
                used.update((item.name, up.name))
                break
    return out + [i for i in items if i.name not in used]


def _pick(item, order):
    def decode(*tensors):
        out = item.decode(*tensors) if item.decode else tensors[0]
        return out.permute(order).contiguous()
    return decode


def _expert(item, index):
    def decode(*tensors):
        out = item.decode(*tensors) if item.decode else tensors[0]
        return out[index].contiguous()
    return decode


def _fit_one(item, expected):
    for name in _renames(item.name):
        shape = expected.get(name)
        if shape == item.shape:
            return [Item(name, shape, item.inputs, item.decode)]
        order = _CONV_ORDER.get(len(item.shape))
        if shape is not None and order and shape == tuple(item.shape[i] for i in order):
            return [Item(name, shape, item.inputs, _pick(item, order))]
        if (name == "lm_head.weight" and shape and len(shape) == len(item.shape) == 2
                and shape[1] == item.shape[1] and shape[0] < item.shape[0]):
            return [Item(name, shape, item.inputs, _cut(item, (slice(0, shape[0]),)))]
    for name in _renames(item.name):
        if ".experts." not in name or len(item.shape) < 2:
            continue
        head, _, tail = name.partition(".experts.")
        split = [f"{head}.experts.{i}.{tail}" for i in range(item.shape[0])]
        if all(expected.get(n) == item.shape[1:] for n in split):
            return [Item(n, item.shape[1:], item.inputs, _expert(item, i)) for i, n in enumerate(split)]
    return [item]


def fit_layout(items, expected, tied=()):
    """Rename, transpose and split MLX items to the model's own names and shapes, or refuse.

    Every tensor of the model has to come out filled: an unfilled one would be initialised at
    random on load and measured as if it were the model's.
    """
    items, filled = name_shards(items, expected)
    fitted = [out for item in fuse_experts(items, expected) for out in _fit_one(item, expected)]
    have = {i.name: i.shape for i in fitted}
    if len(have) != len(fitted):
        raise QuantFormatError("two stored tensors map to the same model weight")
    wrong = sorted(n for n, s in have.items() if n in expected and expected[n] != s)
    missing = sorted(n for n in expected if n not in have and n not in tied and n not in filled
                     and not re.search(r"inv_freq|num_batches_tracked", n))
    if wrong or missing:
        first = wrong or missing
        what = "has the wrong shape for" if wrong else "leaves unfilled"
        raise QuantFormatError(
            f"this MLX checkpoint {what} {len(first)} weight(s) of the transformers model, "
            f"starting with {first[:3]}")
    return fitted


def trim_padding(items, expected):
    """Cut the zero padding a packed format adds to reach a whole group, where the model says so."""
    out = []
    for item in items:
        shape = expected.get(item.name)
        if (item.decode and shape and shape != item.shape and len(shape) == len(item.shape)
                and all(0 <= have - want < 32 for have, want in zip(item.shape, shape, strict=True))):
            cut = tuple(slice(0, n) for n in shape)
            out.append(Item(item.name, shape, item.inputs, _cut(item, cut)))
        else:
            out.append(item)
    return out


def _cut(item, cut):
    def decode(*tensors):
        return (item.decode(*tensors) if item.decode else tensors[0])[cut].contiguous()
    return decode


# ----------------------------------------------------------------------------- the plan

def plan_items(config, catalogue, *, shapes=expected_shapes):
    """What a packed checkpoint expands to, from its config and `{name: (dtype, shape)}` alone.

    Returns the kind, one `(item, dtype, bytes)` per output tensor, and a note or None.
    """
    found_block = quant_block(config)
    if found_block is None:
        raise QuantFormatError("not an MLX or NVIDIA Model Optimizer quantised checkpoint")
    kind, block = found_block
    if len(catalogue) > MAX_TENSORS:
        raise QuantFormatError(f"{len(catalogue)} tensors, and at most {MAX_TENSORS} are read")
    note = None
    if kind == "mlx":
        items = (mlxquant.read(catalogue, block) if block else
                 [Item(name, tuple(shape), (name,)) for name, (_, shape) in catalogue.items()])
        expected, tied = shapes(config)
        items = fit_layout(items, expected, tied)
    else:
        items = fp4quant.read(catalogue, block.get("quant_algo", "not given"))
        try:
            items = trim_padding(items, shapes(config)[0])
        except QuantFormatError as e:
            note = f"padding was not checked against the model: {e}"
    sized = []
    for item in items:
        dtype = "BF16" if item.decode else catalogue[item.inputs[0]][0]
        if dtype not in streaming.DTYPE_BYTES:
            raise QuantFormatError(f"{item.name}: dtype {dtype} can't be written")
        sized.append((item, dtype, torch.Size(item.shape).numel() * streaming.DTYPE_BYTES[dtype]))
    return kind, sized, note


def plan_conversion(src, *, shapes=expected_shapes):
    """What `convert` will write, from the headers alone: the items, their shards and byte counts."""
    src = Path(src)
    if not src.is_dir():
        raise QuantFormatError(f"{src} is not a folder; give the local directory that holds the checkpoint")
    config = read_config(src)
    if quant_block(config) is None:
        raise QuantFormatError(f"{src} is not an MLX or NVIDIA Model Optimizer quantised checkpoint")
    names = _shards(src)
    found, _ = _catalogue(src, names)
    catalogue = {name: (t.dtype, list(t.shape)) for name, (_, t) in found.items()}
    kind, sized, note = plan_items(config, catalogue, shapes=shapes)
    shards = {shard: [] for shard in names}
    for item, dtype, nbytes in sized:
        shards[found[item.inputs[0]][0]].append((item, dtype, nbytes))
    return {"kind": kind, "config": config, "found": found, "shards": shards,
            "bytes": sum(nbytes for _, _, nbytes in sized),
            "expanded": sum(1 for i, _, _ in sized if i.decode), "note": note}


# ----------------------------------------------------------------------------- writing

class _Source:
    """Reads input tensors, keeping the last set so a tensor split into experts is decoded once."""

    def __init__(self, src, found):
        self.src, self.found = src, found
        self.names, self.tensors = None, None

    def load(self, names):
        if names != self.names:
            self.names, self.tensors = None, None
            self.tensors = [self._one(n) for n in names]
            self.names = names
        return self.tensors

    def _one(self, name):
        shard, entry = self.found[name]
        if entry.dtype not in _TORCH_DTYPES:
            raise QuantFormatError(f"{name}: dtype {entry.dtype} can't be read")
        raw = bytearray(streaming.read_tensor(str(self.src / shard), entry))
        flat = torch.frombuffer(raw, dtype=_TORCH_DTYPES[entry.dtype]) if raw else torch.empty(
            0, dtype=_TORCH_DTYPES[entry.dtype])
        return flat.reshape(entry.shape)


def _producer(source, item, dtype):
    def produce():
        if item.decode is None:
            shard, entry = source.found[item.inputs[0]]
            return streaming.read_tensor(str(source.src / shard), entry)
        out = item.decode(*source.load(item.inputs))
        if tuple(out.shape) != tuple(item.shape) or out.dtype != torch.bfloat16:
            raise QuantFormatError(f"{item.name}: decoded to {out.dtype} {tuple(out.shape)}, planned {dtype} "
                                   f"{item.shape}")
        return _bf16_bytes(out)
    return produce


def _companions(src):
    """The files copied unchanged, in name order. Hidden entries (download caches) are left out."""
    files = []
    for entry in sorted(src.iterdir()):
        if entry.is_dir() or entry.name.startswith(".") or entry.suffix == ".safetensors" or entry.name in (
                "config.json", "model.safetensors.index.json", *_LEFT_BEHIND):
            continue
        if not entry.is_file():
            raise QuantFormatError(f"{entry.name} is not a plain file, so it can't be copied")
        files.append(entry)
    return files


def _fingerprint(src, shards):
    """A sha256 over every byte the conversion depends on."""
    h = hashlib.sha256()
    for path in (src / "config.json", *(src / s for s in shards), *_companions(src)):
        _hash_file(h, path.name, path)
    return h.hexdigest()


def read_marker(out):
    """The record a finished expansion keeps in its folder, or None when `out` isn't one."""
    try:
        doc = json.loads((Path(out) / MARKER_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) and doc.get("schema") == MARKER_SCHEMA else None


def _stats(src, shards):
    paths = (src / "config.json", *(src / s for s in shards), *_companions(src))
    return [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in paths]


def matching_copy(src, out):
    """The marker of the expanded copy at `out` when it was made from exactly this source, else None.

    Unchanged sizes and times are taken as unchanged files; anything else is settled by hashing.
    """
    src, out = Path(src), Path(out)
    marker = read_marker(out)
    if marker is None:
        return None
    shards = _shards(src)
    stats = _stats(src, shards)
    if marker.get("source_stat") == stats:
        return marker
    if marker.get("source_fingerprint") != _fingerprint(src, shards):
        return None
    marker["source_stat"] = stats
    with atomic_write(out / MARKER_NAME) as fh:
        fh.write(json.dumps(marker, indent=2) + "\n")
    return marker


def _remove_abandoned(out):
    """Remove partial copies of `out` that nothing has written to for a day."""
    for path in out.parent.glob(out.name + mxfp4.PARTIAL_SUFFIX + "*"):
        newest = max(p.stat().st_mtime for p in (path, *path.iterdir()))
        if time.time() - newest > ABANDONED_AFTER_S:
            shutil.rmtree(path)


def convert(src, out, *, log=print, shapes=expected_shapes, replace_stale=False):
    """Write a bfloat16 copy of the packed checkpoint `src` at `out`, and return a summary.

    A copy of exactly this source is left as it is. With `replace_stale`, an expanded copy of an
    older source is replaced; anything else already at `out` is refused.
    """
    src, out = Path(src), Path(out)
    started = time.monotonic()
    if out.exists():
        marker = matching_copy(src, out)
        if marker:
            log(f"  {out} already holds this conversion of this exact source, so nothing was written")
            return {"out": str(out), "reused": True, "tensors_expanded": marker["tensors_expanded"]}
        if not (replace_stale and read_marker(out)):
            raise QuantFormatError(f"{out} already exists and is not a conversion of this exact source. "
                                   f"Choose another output, or remove {out} yourself.")
    plan = plan_conversion(src, shapes=shapes)
    stats = _stats(src, plan["shards"])
    fingerprint = _fingerprint(src, plan["shards"])
    log(f"expanding {src.name} to bfloat16: {plan['expanded']} packed tensor(s), "
        f"{plan['bytes'] / 1e9:.2f} GB written")
    if plan["note"]:
        log(f"  {plan['note']}")
    out.parent.mkdir(parents=True, exist_ok=True)
    _remove_abandoned(out)
    _free_space_check(out, plan["bytes"], log)
    partial = Path(tempfile.mkdtemp(prefix=out.name + mxfp4.PARTIAL_SUFFIX + "-", dir=out.parent))
    try:
        source = _Source(src, plan["found"])
        written = {}
        for shard, entries in plan["shards"].items():
            _write_shard(partial / shard,
                               [(i.name, dtype, i.shape, nbytes, _producer(source, i, dtype))
                                for i, dtype, nbytes in entries])
            written[shard] = [i.name for i, _, _ in entries]
            log(f"  wrote {shard}: {len(entries)} tensor(s)")
        if len(written) > 1 or (src / "model.safetensors.index.json").exists():
            _write_index(partial, written, plan["bytes"])
        (partial / "config.json").write_text(json.dumps(plain_config(plan["config"]), indent=2) + "\n",
                                             encoding="utf-8")
        for entry in _companions(src):
            shutil.copy2(entry, partial / entry.name)
        marker = {"schema": MARKER_SCHEMA, "format": plan["kind"], "source_fingerprint": fingerprint,
                  "source_stat": stats, "tensors_expanded": plan["expanded"], "bytes": plan["bytes"]}
        (partial / MARKER_NAME).write_text(json.dumps(marker, indent=2) + "\n", encoding="utf-8")
        if replace_stale and out.exists() and matching_copy(src, out) is None and read_marker(out):
            shutil.rmtree(out)
        try:
            os.replace(partial, out)
        except OSError:
            if not (out.is_dir() and matching_copy(src, out)):
                raise
            log(f"  another run finished the same copy first, so that one is kept ({out})")
            shutil.rmtree(partial)
    except BaseException as primary:
        _discard_partial(partial, primary, log)
        raise
    log(f"  wrote {out} in {time.monotonic() - started:.0f}s")
    return {"out": str(out), "reused": False, "tensors_expanded": plan["expanded"], "bytes": plan["bytes"]}


def main(argv=None):
    from .argresolve import ParserThatNamesUnknownFlags
    ap = ParserThatNamesUnknownFlags(
        allow_abbrev=False, prog="python -m senbonzakura.expand",
        description="Write a bfloat16 copy of an MLX or NVIDIA NVFP4 quantised checkpoint, so it can "
                    "be measured and edited. The source is left untouched.")
    ap.add_argument("src", help="local folder holding the quantised checkpoint")
    ap.add_argument("out", help="folder to create for the bfloat16 copy; must not exist yet")
    a = ap.parse_args(argv)
    try:
        convert(a.src, a.out, log=lambda m: print(m, flush=True))
    except (QuantFormatError, mxfp4.Mxfp4Error, streaming.ShardError) as e:
        raise SystemExit(f"{PROG}: {e}") from e
    return 0


if __name__ == "__main__":   # pragma: no cover
    raise SystemExit(main())
