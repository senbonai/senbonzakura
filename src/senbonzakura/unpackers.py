# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Unpack a compressed model to an ordinary bf16 safetensors folder when it's opened, whatever stored it.

WHY THIS EXISTS

Every measurement, the block map, an edit and an export read a model through transformers, in full
precision, under its Hugging Face names. A model published only in a compressed form (a GGUF today) can
be read by all of them once it has been unpacked to that shape, so the unpacking is one step with one
output, and each format only has to say how to get there. GGUF is the first format; others plug in the
same way.

THE SHAPE OF AN UNPACKED FOLDER

`config.json`, the tokeniser files, `model-0000N-of-0000M.safetensors` with an index, every tensor in
bfloat16 under its Hugging Face name, and `SIDECAR`, which records the source file, the format, the
quant type it came from, the modules the source never held (`absent`, a vision tower at most) and any
notes. Everything that reads a model reads this folder as it reads any other; the sidecar is how a
reading says the weights were quantised.

HOW TO ADD A FORMAT

Write a module with three functions and register an `Unpacker` at its foot, as `gguf_import` does:

1. `find(folder)`: the file in `folder` this format reads, or None. Header bytes only; never load torch.
2. `plan(path, **options)`: read the header, build the transformers config, and return a `Plan` (below)
   naming every Hugging Face tensor the model expects and how many weights there are. Raise
   `UnpackError` with a plain reason for anything this format can't read; nothing is written yet.
3. `tensors(plan)`: yield `(hf_name, tensor)` one at a time, already dequantised, renamed, with any
   reordering the exporter did undone, and checked against `plan.expected`. One tensor in memory at a
   time is what lets a 30B model unpack on a laptop.

Optionally `extras(plan, folder, beside)` writes the tokeniser and chat template and returns None or why
it couldn't. Then add the format to `UNPACKERS` by calling `register`, add its tests (a round trip from a
real exporter, and every refusal), and the app picks it up: `find` and `unpack` are all it calls.

WHAT EVERY FORMAT GETS FOR FREE

The disk and memory check before the first byte (`check_room`), the `.partial` folder renamed only when
complete, sharding, the index, the config, the sidecar, the absent-module allowance at load time
(`absent_modules`, limited to vision and audio modules by `ABSENT_WORDS`), and dropping those modules
again when an edited model is saved (`saveable_state_dict`).
"""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
from pathlib import Path

SCHEMA = "senbonzakura-unpacked/1"

#: The record written beside an unpacked model.
SIDECAR = "unpacked-source.json"

#: One output shard holds this much before the next one starts.
SHARD_BYTES = 4 * 1024**3

#: The unpacked copy is written at two bytes a weight, and this much again is left free beside it.
DISK_MARGIN = 1.05

#: Words a module that a source may lack must contain. A declared absent module outside these is refused,
#: so the allowance can never cover a decoder block.
ABSENT_WORDS = ("vision", "visual", "image", "audio", "mm_projector", "multi_modal")


class UnpackError(Exception):
    """A model this tool won't unpack, with the reason in plain words."""


@dataclasses.dataclass
class Plan:
    """What a format's `plan` returns: everything worked out from the header, before any numbers are read.

    path: the source file. format: the registered name. quant: the source's quant label (Q3_K_M), or None.
    squeezed: the quantised tensor types it holds. config: the transformers config of the result.
    model_class: the transformers class name. expected: Hugging Face name -> shape, for every tensor the
    model needs. absent: module prefixes the source never holds. weights: how many numbers in all.
    largest: the most numbers in one tensor. notes: anything a reader should know. detail: the format's own.
    """

    path: str
    format: str
    quant: str | None
    squeezed: list
    config: object
    model_class: str
    expected: dict
    absent: tuple
    weights: int
    largest: int
    notes: list = dataclasses.field(default_factory=list)
    base_model: str | None = None
    detail: object = None


@dataclasses.dataclass(frozen=True)
class Unpacker:
    """One format: how to find its file, plan from its header, yield its tensors, and write its extras."""

    name: str
    find: object
    plan: object
    tensors: object
    extras: object = None


UNPACKERS = {}


def register(unpacker):
    """Add a format. A second registration of the same name replaces the first, so a reload is harmless."""
    UNPACKERS[unpacker.name] = unpacker
    return unpacker


def _load_builtin():
    # The built-in formats register themselves on import; importing here keeps this module free of them.
    from . import gguf_import  # noqa: F401


def find(folder):
    """`(unpacker, path)` for the first registered format that recognises a file in `folder`, or None."""
    _load_builtin()
    for unpacker in UNPACKERS.values():
        path = unpacker.find(folder)
        if path:
            return unpacker, path
    return None


def check_absent(prefixes):
    """The prefixes, when every one names a vision or audio module; an `UnpackError` otherwise."""
    for prefix in prefixes:
        if not any(word in prefix for word in ABSENT_WORDS):
            raise UnpackError(f"{prefix} can't be declared absent: only a vision or audio module may be")
    return tuple(prefixes)


#: The most working memory one slice of an unpack takes beside its tensor: a slice of rows at 32 bit and the
#: unpacker's own temporaries, with room to spare. A slice is never larger than the tensor it belongs to, so a
#: small tensor is charged its own 32 bit size rather than this whole reserve.
SLICE_BYTES = 1536 * 1024**2


def requirements(found):
    """`(disk_bytes, memory_bytes)` the unpack needs: the bf16 copy with a margin, and the largest step.

    The largest step is the largest tensor at bf16, twice over for a reorder, and one slice being unpacked into it,
    capped at that tensor's 32 bit size.
    """
    slice_bytes = min(SLICE_BYTES, int(found.largest) * 4)
    return int(found.weights * 2 * DISK_MARGIN), int(found.largest * 2 * 2 + slice_bytes)


def check_room(found, folder, *, memory=None, free=None):
    """Refuse, before any work, when the disk under `folder` or the free memory can't hold the unpack."""
    from . import resources

    disk, peak = requirements(found)
    parent = Path(folder).resolve().parent
    free = shutil.disk_usage(parent).free if free is None else free
    if free < disk:
        raise UnpackError(
            f"unpacking this model to bf16 writes about {resources.fmt_bytes(disk)}, and "
            f"{resources.fmt_bytes(free)} is free on the disk that holds {parent}. Free some space, "
            f"then try again."
        )
    if memory is None:
        memory, _source = resources.host_memory_budget()
    if memory is not None and memory < peak:
        raise UnpackError(
            f"unpacking this model needs about {resources.fmt_bytes(peak)} of memory at its largest "
            f"step, and {resources.fmt_bytes(memory)} is free. Close other programs, then try again."
        )
    return disk, peak


def write_sidecar(folder, record):
    with open(os.path.join(str(folder), SIDECAR), "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2, sort_keys=True)
        fh.write("\n")


def read_sidecar(folder):
    """An unpacked folder's record, or None when it isn't one."""
    try:
        with open(os.path.join(str(folder), SIDECAR), encoding="utf-8") as fh:
            record = json.load(fh)
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) and record.get("schema") == SCHEMA else None


def absent_modules(folder):
    """The module prefixes an unpacked folder declares its source never held, checked; () for any other folder."""
    record = read_sidecar(folder) if folder and os.path.isdir(str(folder)) else None
    if not record:
        return ()
    return check_absent(tuple(record.get("absent") or ()))


def saveable_state_dict(model):
    """The state dict to save for a model whose source lacked some modules, without them, or None.

    The absent modules were filled at random when the model loaded, so saving them would hand on a vision
    tower that was never trained. None means save as usual.
    """
    absent = tuple(getattr(model, "senbon_absent", ()) or ())
    if not absent:
        return None
    return {k: v for k, v in model.state_dict().items() if not k.startswith(absent)}


def carry_sidecar(source, out):
    """Copy an unpacked folder's record into a model saved from it, so the copy still says what it came from.
    Returns True when there was one to copy.

    It also carries the custom code files the saved config names in `auto_map`, because a saved folder
    whose config points at code it does not contain fails for anyone who loads it with `trust_remote_code`.
    """
    carry_custom_code(source, out)
    record = read_sidecar(source) if source else None
    if record is None:
        return False
    write_sidecar(out, {**record, "derived": True})
    return True


def carry_custom_code(source, out):
    """Copy the `.py` files a saved config's `auto_map` names from the source model, and return their names.

    `source` is a folder, or a Hub id whose cached snapshot holds the code. A named file the source does not
    hold is refused by name, because the folder would otherwise be saved with a config that cannot load it.
    """
    config_path = Path(out) / "config.json"
    if not config_path.is_file():
        return []
    config = json.loads(config_path.read_text(encoding="utf-8"))
    names = _custom_code_names(config.get("auto_map") or {})
    if not names:
        return []
    folder = _source_folder(source)
    for name in names:
        if folder is None or not (folder / name).is_file():
            raise UnpackError(
                f"the saved config names custom code in {name}, which the source ({source}) does not hold, "
                f"so {out} would not load with trust_remote_code. Copy {name} from the model's repository "
                f"into {out}.")
        shutil.copyfile(folder / name, Path(out) / name)
    return names


def _custom_code_names(auto_map):
    """The module file each `auto_map` value names.

    `module.Class` is `module.py`, and a repository reference keeps only its module.
    """
    names = set()
    for ref in auto_map.values():
        for value in (ref if isinstance(ref, list) else [ref]):
            if isinstance(value, str) and value:
                names.add(value.split("--")[-1].split(".")[0] + ".py")
    return sorted(names)


def _source_folder(source):
    """The folder holding a model's files.

    That is the folder itself, or the cached snapshot of a Hub id. None when neither exists.
    """
    if not isinstance(source, str) or not source:
        return None
    if os.path.isdir(source):
        return Path(source)
    # A Hub id is `namespace/name`, one slash and no path shape. Anything else that is not a folder has no snapshot.
    if source.count("/") != 1 or source.startswith((".", "/", "~")) or "\\" in source:
        return None
    from huggingface_hub import try_to_load_from_cache
    cached = try_to_load_from_cache(repo_id=source, filename="config.json")
    return Path(cached).parent if isinstance(cached, str) else None


def _numel(shape):
    n = 1
    for d in shape:
        n *= int(d)
    return n


def unpack(unpacker, path, folder, *, found=None, beside=None, progress=None, memory=None, free=None, **options):
    """Write the model at `path` as a bf16 Hugging Face safetensors folder at `folder`. Returns the record.

    Written to `<folder>.partial` and renamed only when every tensor is in, so a stopped unpack never leaves
    a folder that looks finished.
    """
    if os.path.lexists(folder):
        raise UnpackError(f"{folder} already exists, so nothing was written")
    found = found or unpacker.plan(path, **options)
    check_room(found, folder, memory=memory, free=free)
    partial = str(folder) + ".partial"
    shutil.rmtree(partial, ignore_errors=True)
    os.makedirs(partial)
    try:
        record = _write(unpacker, found, partial, beside, progress)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    os.replace(partial, folder)
    return record


def _write(unpacker, found, partial, beside, progress):
    from safetensors.torch import save_file

    shard, size, files, index = {}, 0, [], {}
    total = len(found.expected) or 1

    def flush():
        nonlocal shard, size
        name = f"part-{len(files) + 1:05d}.safetensors"
        save_file(shard, os.path.join(partial, name), metadata={"format": "pt"})
        files.append(name)
        for key in shard:
            index[key] = name
        shard, size = {}, 0

    for done, (name, tensor) in enumerate(unpacker.tensors(found), 1):
        if name in index or name in shard:
            raise UnpackError(f"{name} came out twice, so the source isn't one model")
        if size and size + tensor.numel() * 2 > SHARD_BYTES:
            flush()
        shard[name] = tensor.contiguous()
        size += tensor.numel() * 2
        if progress:
            progress(done, total)
    flush()
    needed = {k for k in found.expected if not k.startswith(tuple(found.absent))}
    missing = sorted(needed - set(index))
    if missing:
        more = f" and {len(missing) - 5} more" if len(missing) > 5 else ""
        raise UnpackError("the source doesn't hold every tensor the model needs: " + ", ".join(missing[:5]) + more)
    final = {}
    for i, name in enumerate(files, 1):
        final[name] = f"model-{i:05d}-of-{len(files):05d}.safetensors"
        os.replace(os.path.join(partial, name), os.path.join(partial, final[name]))
    with open(os.path.join(partial, "model.safetensors.index.json"), "w", encoding="utf-8") as fh:
        json.dump(
            {
                "metadata": {"total_size": sum(_numel(found.expected[k]) * 2 for k in index)},
                "weight_map": {k: final[v] for k, v in sorted(index.items())},
            },
            fh,
            indent=2,
        )
    config = found.config
    config.architectures = [found.model_class]
    config.dtype = "bfloat16"
    config.save_pretrained(partial)
    tokeniser = unpacker.extras(found, partial, beside) if unpacker.extras else None
    record = {
        "schema": SCHEMA,
        "format": found.format,
        "source": os.path.basename(found.path),
        "quant": found.quant,
        "squeezed": list(found.squeezed),
        "dtype": "bfloat16",
        "files": sorted(final.values()),
        "tensors": len(index),
        "absent": list(found.absent),
        "notes": list(found.notes),
        "tokeniser": tokeniser,
        "base_model": found.base_model,
        "model_class": found.model_class,
    }
    write_sidecar(partial, record)
    return record
