# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Refuse a model whose weights did not all load, rather than measuring random numbers.

WHY THIS EXISTS

transformers loads a checkpoint that lacks some of the model's weights without raising. It prints a
load report listing them as MISSING, fills each with freshly initialised random values, and hands
back a model that runs. Every figure taken from it is noise, and nothing downstream can tell.

Found on a timing run: a 1.7B checkpoint stored its layers as packed quantised tensors
(`weight._data` with a `_scale` beside it) and carried no `quantization_config`, so nothing knew how
to unpack them. Every layer's weights came up MISSING, the run went on to a projection, and two runs
had measured nothing before anybody read the report.

The list this reads is the one transformers builds for that report (`output_loading_info=True`), so
the guard and the printed report cannot disagree. Tied weights (an output head sharing the input
embedding) are not listed as missing, and neither are keys a model declares it may lack, so an
intact checkpoint reports an empty list. That was checked on transformers 5.17 with and without a
device map before this was relied on.

Unexpected keys alone are not refused: a checkpoint may carry extra tensors a model doesn't use, and
every weight the model needs can still be present. They're read only to say which fix applies.
"""
from __future__ import annotations

from ._prog import PROG

SHOWN = 5

# Name endings a packed or quantised checkpoint uses for the pieces of one weight. When the missing
# weights sit beside unexpected keys like these, the file is not incomplete; it is in a form this
# loader can't unpack, and the fix the reader needs is different.
_PACKED = ("._data", "_scale", ".qweight", ".qzeros", ".scales", ".absmax", ".quant_map",
           ".quant_state", "weight_packed", "input_scale", "output_scale")


def _names(info, key):
    return sorted(str(k) for k in (info or {}).get(key) or ())


def missing_weights(model_id, info, absent=()):
    """The refusal for a load that left weights missing, or None when every weight arrived.

    `absent` is the module prefixes an unpacked folder declares its source never held (a GGUF's vision
    tower, at most; `unpackers.absent_modules` checks that). Weights under them are allowed to be missing,
    because text measuring never runs them; any other missing weight is still refused.
    """
    absent = tuple(absent)
    missing = [k for k in _names(info, "missing_keys") if not (absent and k.startswith(absent))]
    if not missing:
        return None
    unexpected = _names(info, "unexpected_keys")
    shown = ", ".join(missing[:SHOWN])
    more = f" (and {len(missing) - SHOWN} more)" if len(missing) > SHOWN else ""
    packed = any(any(mark in k for mark in _PACKED) for k in unexpected)
    if packed:
        why = ("The file stores those weights in a packed, quantised form and doesn't say how to "
               "unpack them, so this loader can't read them. Use a copy saved as ordinary "
               "safetensors, or the original model it was made from.")
    else:
        why = ("The file is incomplete, or was saved for a different kind of model. Download it "
               "again, or check it's the model you meant.")
    return (f"{PROG}: the model '{model_id}' loaded with {len(missing)} of its weights "
            f"missing, so it would run on random numbers and every figure from it would be noise.\n"
            f"  missing: {shown}{more}\n"
            f"  {why}")


def _stored_keys(weights_map, cache):
    """The names a weights map holds, read from its key index so no offloaded tensor is loaded.

    accelerate wraps a module's weights map in a PrefixedDataset per level, and each wrapper
    prepends its prefix to the key before handing it on. The stored name is therefore the
    innermost prefix, then each outer one, then the leaf, so the prefixes are joined inside-out.
    `set()` walks the keys without reading any tensor, which a membership test would not.
    """
    prefixes = []
    base = weights_map
    while hasattr(base, "prefix") and hasattr(base, "dataset"):
        prefixes.append(base.prefix)
        base = base.dataset
    key = id(base)
    if key not in cache:
        cache[key] = set(base)
    return "".join(reversed(prefixes)), cache[key]


def _resolved_by_offload(module, cache):
    """The leaf names of this module that an accelerate offload hook can produce on the next forward."""
    weights_map = getattr(getattr(module, "_hf_hook", None), "weights_map", None)
    if weights_map is None:
        return frozenset()
    prefix, stored = _stored_keys(weights_map, cache)
    return frozenset(leaf for leaf in _leaves(module) if prefix + leaf in stored)


def _leaves(module):
    return [name for name, _ in module.named_parameters(recurse=False)] + [
        name for name, _ in module.named_buffers(recurse=False)]


def meta_tensors(model):
    """The names of parameters and buffers on the `meta` device that nothing will ever fill.

    A meta tensor is a shape with no data. An accelerate CPU or disk offload leaves exactly that
    on the module, with the real value in the module's hook, and the forward pass resolves it from
    there, so it is not a fault. Only a meta tensor that no hook can supply is named here.
    """
    cache = {}
    names = []
    for module_name, module in model.named_modules():
        resolved = _resolved_by_offload(module, cache)
        for leaf in _leaves(module):
            tensor = getattr(module, leaf)
            if getattr(tensor, "is_meta", False) and leaf not in resolved:
                names.append(f"{module_name}.{leaf}" if module_name else leaf)
    return names


def meta_refusal(model_id, model):
    """The refusal for a model with tensors still on `meta` after load, or None when none are.

    A `meta` tensor is a shape with no data behind it. transformers can leave one behind when a custom
    or remote-code module is not given a real value during loading, and the failure then surfaces
    later, inside a forward pass, as "Tensor on device meta is not on the expected device" (seen on
    a remote-code Gemma 4). Naming the tensors here is the loud version of the
    same fault, at load, before any measurement is taken on it.
    """
    names = meta_tensors(model)
    if not names:
        return None
    shown = ", ".join(names[:SHOWN])
    more = f" (and {len(names) - SHOWN} more)" if len(names) > SHOWN else ""
    return (f"{PROG}: the model '{model_id}' loaded with {len(names)} tensors on the meta device, "
            f"which hold no numbers, so every figure from it would fail or be noise.\n"
            f"  on meta: {shown}{more}\n"
            f"  The loader left these without weights. Check the checkpoint is complete and that its "
            f"modules are the ones transformers ships for it.")
