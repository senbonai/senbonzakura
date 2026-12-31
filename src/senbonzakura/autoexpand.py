# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Expand an MLX or NVIDIA ModelOpt model when it is loaded, from a folder or a Hub name.

`disk_need` answers what a model will take on disk before any weight is fetched, from the headers
alone, for an application that wants to show it. The size is the expanded one: a user is never shown
a separate transfer size. `expand_on_load` is what the loader calls: it says the size, checks there
is room, downloads a Hub model, and writes the bfloat16 copy into the unpack cache
(`SENBONZAKURA_UNPACK_DIR`), where later loads of the same source find it.
"""
from __future__ import annotations

import fnmatch
import hashlib
import os
from pathlib import Path

from . import expand
from .crashsafe import free_bytes_for
from .modelload import unpack_dir
from .mxfp4 import DISK_FLOOR_BYTES, DISK_MARGIN, Mxfp4Error
from .quantcommon import QuantFormatError
from .streaming import ShardError

#: What is fetched from a Hub repository: safetensors weights, config, tokenizer and templates.
#: No code and no pickle is downloaded, and nothing in a subfolder.
HUB_FILES = ("*.safetensors", "*.json", "*.jinja", "*.model", "*.txt", "*.tiktoken")


class ExpandRefusedError(Exception):
    """A packed model that won't be expanded. The message is the reason."""


def unpack_folder(src):
    """Where the expanded copy of the checkpoint in `src` is kept."""
    key = hashlib.sha256(str(Path(src).resolve()).encode()).hexdigest()[:24]
    return unpack_dir() / f"expanded-{key}"


def format_name(config):
    """The packed format a config declares, in words, such as `MLX 4 bit` or `NVIDIA NVFP4`."""
    kind, block = expand.quant_block(config)
    if kind == "mlx":
        if not block:
            return "MLX unquantised"
        mode = block.get("mode", "affine")
        return f"MLX {block.get('bits')} bit" if mode == "affine" else f"MLX {mode}"
    return f"NVIDIA {block.get('quant_algo') or 'ModelOpt'}".replace("_", " ")


def _hub_files(model_id, revision):
    """`({file name: size}, total not yet in the cache)` for the files a load would download."""
    from huggingface_hub import HfApi, try_to_load_from_cache
    info = HfApi().model_info(model_id, files_metadata=True, timeout=60,
                              **({"revision": revision} if revision else {}))
    sizes = {s.rfilename: s.size or 0 for s in info.siblings
             if "/" not in s.rfilename and any(fnmatch.fnmatch(s.rfilename, p) for p in HUB_FILES)}
    missing = sum(size for name, size in sizes.items()
                  if not isinstance(try_to_load_from_cache(model_id, name, revision=info.sha), str))
    return sizes, missing


def _hub_catalogue(model_id, revision):
    """The config and `{name: (dtype, shape)}` of a Hub model, from the headers alone."""
    from huggingface_hub import HfApi, hf_hub_download
    pinned = {"revision": revision} if revision else {}
    config_file = hf_hub_download(model_id, "config.json", **pinned)
    meta = HfApi().get_safetensors_metadata(model_id, **pinned)
    catalogue = {name: (t.dtype, list(t.shape))
                 for shard in meta.files_metadata.values() for name, t in shard.tensors.items()}
    return expand.read_config(Path(config_file).parent), catalogue


def _cached_snapshot(model_id, revision):
    from huggingface_hub import snapshot_download
    try:
        return Path(snapshot_download(model_id, local_files_only=True, allow_patterns=list(HUB_FILES),
                                      ignore_patterns=["*/*"], **({"revision": revision} if revision else {})))
    except (OSError, ValueError):
        return None


def _report(model_id, *, name, size, to_fetch, folder, reused):
    """The report a caller sees, and the bytes still to be fetched, which only the room check uses."""
    return ({"model": str(model_id), "format": name, "size_bytes": size, "free_bytes": free_bytes_for(folder),
             "folder": str(folder), "reused": reused}, to_fetch)


def _local_report(model_id, src):
    out = unpack_folder(src)
    marker = expand.matching_copy(src, out) if out.exists() else None
    config = expand.read_config(src)
    expanded = marker["bytes"] if marker else expand.plan_conversion(src)["bytes"]
    return _report(model_id, name=format_name(config), size=expanded, to_fetch=0, folder=out,
                   reused=bool(marker))


def disk_need(model_id, *, revision=None):
    """What this packed model will take on disk, from headers alone, with no weights fetched.

    Returns `size_bytes` (the expanded bfloat16 copy, which is the size to show for the model),
    `free_bytes` where the copy goes, its `folder`, the `format`, and `reused` when the copy already
    exists.
    """
    return _plan(model_id, revision)[0]


def _plan(model_id, revision):
    try:
        if Path(model_id).is_dir():
            return _local_report(model_id, Path(model_id))
        try:
            _, missing = _hub_files(model_id, revision)
        except Exception as unreachable:     # the HTTP library differs between huggingface_hub releases
            cached = _cached_snapshot(model_id, revision)
            if cached is None:
                raise ExpandRefusedError(f"'{model_id}' couldn't be reached on the Hub and isn't in the "
                                         f"cache: {unreachable}") from unreachable
            return _local_report(model_id, cached)
        cached = _cached_snapshot(model_id, revision) if not missing else None
        if cached is not None:
            return _local_report(model_id, cached)
        config, catalogue = _hub_catalogue(model_id, revision)
        _, sized, _ = expand.plan_items(config, catalogue)
        return _report(model_id, name=format_name(config), to_fetch=missing,
                       size=sum(nbytes for _, _, nbytes in sized),
                       folder=unpack_dir(), reused=False)
    except (QuantFormatError, Mxfp4Error, ShardError) as e:
        raise ExpandRefusedError(str(e)) from e
    except ExpandRefusedError:
        raise
    except Exception as e:
        raise ExpandRefusedError(f"what loading '{model_id}' needs couldn't be worked out: {e}") from e


def describe(need):
    """The model's size on disk, as one sentence."""
    if need["reused"]:
        return f"  this {need['format']} model was expanded earlier, so that copy is loaded ({need['folder']})"
    free = need["free_bytes"]
    room = f"; {free / 1e9:.1f} GB is free" if free is not None else "; free space could not be read"
    return (f"  this {need['format']} model is expanded to bfloat16 and takes "
            f"{need['size_bytes'] / 1e9:.2f} GB on disk under {need['folder']}{room}")


def _cache_device_folder():
    from huggingface_hub import constants
    return Path(constants.HF_HUB_CACHE)


def _device(path):
    p = Path(path).resolve()
    return os.stat(next(c for c in (p, *p.parents) if c.exists())).st_dev


def check_room(need, to_fetch=0):
    """Refuse when the expanded copy, and the packed files still to be fetched for it, don't fit."""
    wanted = {}
    for folder, size in ((_cache_device_folder(), to_fetch),
                         (Path(need["folder"]), 0 if need["reused"] else need["size_bytes"])):
        if size:
            entry = wanted.setdefault(_device(folder), [folder, 0])
            entry[1] += size
    for folder, size in wanted.values():
        free = free_bytes_for(folder)
        required = int(size * DISK_MARGIN) + DISK_FLOOR_BYTES
        if free is not None and free < required:
            raise ExpandRefusedError(
                f"'{need['model']}' needs about {required / 1e9:.1f} GB free at {folder} to be expanded, and only "
                f"{free / 1e9:.1f} GB is free. Free the space, or point HF_HOME or SENBONZAKURA_UNPACK_DIR at a "
                f"larger volume.")


def expand_on_load(model_id, *, revision=None, trust_remote_code=False, log=print):
    """Make the bfloat16 copy a load needs, and return the disk report with `folder` set to it.

    A Hub repository's Python files are fetched only with `trust_remote_code`, so the copy holds what
    the load will ask for.
    """
    need, to_fetch = _plan(model_id, revision)
    log(describe(need))
    check_room(need, to_fetch)
    try:
        if Path(model_id).is_dir():
            src = Path(model_id)
        else:
            fetch = trust_remote_code or to_fetch
            src = None if fetch else _cached_snapshot(model_id, revision)
            if src is None:
                from huggingface_hub import snapshot_download
                patterns = [*HUB_FILES, "*.py"] if trust_remote_code else list(HUB_FILES)
                src = Path(snapshot_download(model_id, allow_patterns=patterns, ignore_patterns=["*/*"],
                                             **({"revision": revision} if revision else {})))
        out = unpack_folder(src)
        summary = expand.convert(src, out, log=log, replace_stale=True)
    except Exception as e:     # network, disk and format failures alike, each quoted in the refusal
        raise ExpandRefusedError(f"'{model_id}' couldn't be expanded: {e}") from e
    return {**need, "folder": str(out), "reused": summary["reused"]}
