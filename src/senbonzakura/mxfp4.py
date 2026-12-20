# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Expand an MXFP4 checkpoint (gpt-oss as published) into an ordinary bfloat16 checkpoint.

WHY THIS EXISTS

gpt-oss ships its mixture-of-experts weights as 4-bit floats: each expert tensor is stored as
`*_blocks` (two FP4 values packed per byte) and `*_scales` (one shared power-of-two scale per 32
values). Every editor in this package rewrites tensors in place at their own width, and the
streamed bake in particular copies a shard byte for byte with each edited tensor the same size as
before. So an MXFP4 source cannot be edited where it stands, and until this module existed the
editor refused it with no way forward.

WHY A CONVERSION AND NOT A LOAD-TIME EXPANSION

The bf16 checkpoint is written once, one tensor at a time, and then every existing reader and
editor (the resident loader, the streamed bake, `convert`) consumes it unchanged. The alternative,
expanding inside the loader, would hand transformers' own quantiser the job at every load, would
give the streamed bake nothing to read, and would leave the expanded weights in memory only. The
cost of the conversion is disk: about 3.8x the packed expert bytes (0.53 bytes per parameter becomes 2), written once.

THE NUMERICS are transformers' own, and they are matched exactly. transformers'
`integrations/mxfp4.py` defines the FP4 table (`FP4_VALUES`), the nibble order (low nibble is the
even element), the scale (`scales - 127`, applied with `torch.ldexp`), and the transposition of the
result (`out.transpose(1, 2)`, from `[experts, rows, groups * 32]` to `[experts, groups * 32, rows]`,
which is the `[experts, in, out]` layout `GptOssExperts` declares). The test suite compares this
module against that function bit for bit.

ONE DEVIATION, stated because it is one: an E8M0 scale of 255 is the format's reserved NaN code,
and a large enough scale can push a value past the bfloat16 range. transformers multiplies by 2^128
and writes infinities without a word. This module refuses the checkpoint in both cases, because an
infinity or a NaN in an expert weight is a corrupt file, not a value to edit.

WHAT IT GUARANTEES

* Peak memory is one expert tensor (its blocks, its scales and its bfloat16 output), never a
  shard and never the model. The conversion reads through `streaming`, the same shard reader the
  streamed bake uses.
* Every tensor that is not an expert pair is copied byte for byte with its dtype.
* The output is written under a `.partial` name and renamed into place only when complete, so an
  interrupted run leaves nothing that looks like a converted model. A re-run on a finished output
  says so and does no work.
* A malformed input is refused with the reason, before any output is written where it can be
  avoided. No output tensor ever holds an infinity or a NaN: an expansion that would produce one is
  refused, and its partial output is removed.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import struct
import time
from pathlib import Path

import torch

from . import streaming
from ._prog import PROG
from .crashsafe import free_bytes_for

#: The FP4 (E2M1) values a 4-bit code stands for, in code order. Copied from transformers'
#: `integrations/mxfp4.py` (`FP4_VALUES`); the sign is the high bit of the nibble.
FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)

#: Elements sharing one scale, and the bytes that hold them (two FP4 values per byte).
GROUP = 32
BYTES_PER_GROUP = GROUP // 2

#: The E8M0 scale is a biased exponent: the value is 2^(byte - 127).
SCALE_BIAS = 127
SCALE_NAN = 255

#: Rows converted per chunk inside one expert tensor. Bounds the int64 index temporaries the lookup
#: makes, which are eight bytes per element and the largest transient in this module.
ROWS_PER_CHUNK = 1 << 20

BLOCKS_SUFFIX = "_blocks"
SCALES_SUFFIX = "_scales"
MARKER_NAME = "senbonzakura-mxfp4.json"
MARKER_SCHEMA = 2
PARTIAL_SUFFIX = ".partial"

#: Head-room kept free on top of the expanded size, for the marker, the copied tokenizer files and
#: the filesystem's own overhead.
DISK_MARGIN = 1.05
DISK_FLOOR_BYTES = 1 << 30


class Mxfp4Error(ValueError):
    """A checkpoint this module will not convert, phrased for the person holding it."""


# ----------------------------------------------------------------------------- the numerics

def dequantise(blocks, scales, *, rows_per_chunk=None):
    """Expand one packed expert tensor to bfloat16, in transformers' layout.

    `blocks` is `[..., rows, groups, 16]` uint8 and `scales` is `[..., rows, groups]` uint8, where
    `groups * 32` is the contraction width. The result is `[..., groups * 32, rows]` bfloat16, the
    transposed form `GptOssExperts` declares. Raises `Mxfp4Error` for anything that is not that.
    """
    _check_pair(blocks, scales)
    prefix = tuple(blocks.shape[:-2])
    if not prefix:
        raise Mxfp4Error(f"the expert blocks have shape {tuple(blocks.shape)}, which has no expert or row axis")
    groups, width = blocks.shape[-2], blocks.shape[-1]
    rows_total = math.prod(prefix) * groups
    packed = blocks.reshape(rows_total, width)
    exponents = scales.reshape(rows_total, 1).to(torch.int32) - SCALE_BIAS
    lut = torch.tensor(FP4_VALUES, dtype=torch.bfloat16, device=blocks.device)
    out = torch.empty(rows_total, width * 2, dtype=torch.bfloat16, device=blocks.device)
    step = rows_per_chunk or ROWS_PER_CHUNK
    for r0 in range(0, rows_total, step):
        r1 = min(r0 + step, rows_total)
        chunk = packed[r0:r1]
        sub = out[r0:r1]
        sub[:, 0::2] = lut[(chunk & 0x0F).to(torch.int)]
        sub[:, 1::2] = lut[(chunk >> 4).to(torch.int)]
        torch.ldexp(sub, exponents[r0:r1], out=sub)
        if not bool(torch.isfinite(sub).all()):
            raise Mxfp4Error(
                f"expanding rows {r0} to {r1} of an expert tensor produced an infinity, because a scale "
                f"byte is large enough to push a value past the bfloat16 range. Writing it would put an "
                f"infinity into the weights, so the checkpoint is refused.")
    result = out.reshape(*prefix, groups, width * 2).reshape(*prefix, groups * width * 2)
    return result.transpose(-1, -2).contiguous()


def _check_pair(blocks, scales):
    if blocks.dtype != torch.uint8 or scales.dtype != torch.uint8:
        raise Mxfp4Error(
            f"the expert tensor's blocks are {str(blocks.dtype).removeprefix('torch.')} and its "
            f"scales are {str(scales.dtype).removeprefix('torch.')}, and both must be uint8 "
            f"(the packed 4-bit values and their scale bytes)")
    if blocks.dim() < 2:
        raise Mxfp4Error(f"the expert blocks have shape {tuple(blocks.shape)}, too few dimensions")
    if blocks.shape[-1] != BYTES_PER_GROUP:
        raise Mxfp4Error(
            f"the expert blocks hold {blocks.shape[-1]} bytes per group, and MXFP4 holds "
            f"{BYTES_PER_GROUP} (32 values at two per byte)")
    if tuple(scales.shape) != tuple(blocks.shape[:-1]):
        raise Mxfp4Error(
            f"the expert scales have shape {tuple(scales.shape)} but the blocks imply "
            f"{tuple(blocks.shape[:-1])}, one scale per group of 32 values")
    if blocks.numel() == 0:
        raise Mxfp4Error("an expert tensor is empty, which is a truncated or corrupt checkpoint")
    if bool((scales == SCALE_NAN).any()):
        raise Mxfp4Error(
            f"an expert scale is {SCALE_NAN}, which the MXFP4 format reserves as NaN; expanding it "
            f"would write infinities into the weights, so the checkpoint is refused")


# ----------------------------------------------------------------------------- the checkpoint

def _is_mxfp4_checkpoint(src):
    try:
        cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise Mxfp4Error(f"{src} has no readable config.json ({type(e).__name__}: {e})") from e
    qc = cfg.get("quantization_config")
    return isinstance(qc, dict) and str(qc.get("quant_method", "")).lower() == "mxfp4"


def _shards(src):
    index_path = src / "model.safetensors.index.json"
    names = sorted(p.name for p in src.glob("*.safetensors"))
    if not names:
        raise Mxfp4Error(f"{src} holds no .safetensors files, so there is nothing to convert")
    if index_path.exists():
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
            listed = sorted(set(index["weight_map"].values()))
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise Mxfp4Error(f"{index_path.name} is not a readable shard index ({e})") from e
        if listed != names:
            raise Mxfp4Error(
                f"{index_path.name} names shards {listed} but the folder holds {names}; "
                f"the checkpoint is incomplete or was edited by hand")
    return names


def _catalogue(src, names):
    """Every tensor across every shard, keyed by name, each with the shard that holds it."""
    found = {}
    per_shard = {}
    for shard in names:
        entries = streaming.tensors(str(src / shard))
        per_shard[shard] = entries
        for t in entries:
            if t.name in found:
                raise Mxfp4Error(f"tensor {t.name!r} is in two shards, {found[t.name][0]} and {shard}")
            found[t.name] = (shard, t)
    return found, per_shard


def _expert_pairs(found):
    """`{base name: (blocks entry, scales entry)}` for every packed expert tensor, refusing orphans."""
    pairs = {}
    for name in found:
        if name.endswith(BLOCKS_SUFFIX):
            base = name[: -len(BLOCKS_SUFFIX)]
            if base + SCALES_SUFFIX not in found:
                raise Mxfp4Error(f"{name!r} has no matching {base + SCALES_SUFFIX!r} in the checkpoint")
            pairs[base] = (name, base + SCALES_SUFFIX)
    for name in found:
        if name.endswith(SCALES_SUFFIX) and name[: -len(SCALES_SUFFIX)] + BLOCKS_SUFFIX not in found:
            raise Mxfp4Error(f"{name!r} has no matching {name[: -len(SCALES_SUFFIX)] + BLOCKS_SUFFIX!r}")
    for base in pairs:
        if base in found:
            raise Mxfp4Error(f"{base!r} already exists beside its packed form, so the expansion would clash")
    return pairs


def _tensor_array(raw, entry):
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(entry.shape)


def _refuse_reserved_scales(base, shard, entry):
    """Refuse an expert whose scales hold the reserved NaN code, before any output is written.

    Read here, one tensor at a time, because the check has to happen in the plan: a refusal found
    during the write would leave the earlier shards on disk for nothing.
    """
    scales = _tensor_array(streaming.read_tensor(str(shard), entry), entry)
    if bool((scales == SCALE_NAN).any()):
        raise Mxfp4Error(
            f"{base}: an expert scale is {SCALE_NAN}, which the MXFP4 format reserves as NaN; expanding it "
            f"would write infinities into the weights, so the checkpoint is refused")


def _expanded_shape(blocks_shape):
    """`[..., rows, groups, 16]` packed becomes `[..., groups * 32, rows]` bfloat16, as `dequantise` does."""
    *prefix, rows, groups, _ = blocks_shape
    return [*prefix, groups * GROUP, rows]


def plan_conversion(src):
    """What `convert` will write, without writing it: names, byte counts and shard assignment.

    Read-only and cheap (headers only). Refuses every checkpoint the conversion would refuse, so a
    caller can ask before it commits any disk.
    """
    src = Path(src)
    if not src.is_dir():
        raise Mxfp4Error(f"{src} is not a folder; give the local directory that holds the checkpoint")
    if not _is_mxfp4_checkpoint(src):
        raise Mxfp4Error(f"{src} is not an MXFP4 checkpoint (its config.json has no mxfp4 quantization_config)")
    names = _shards(src)
    found, per_shard = _catalogue(src, names)
    pairs = _expert_pairs(found)
    expanded = {}
    for base, (bname, sname) in pairs.items():
        _b_shard, b_entry = found[bname]
        s_shard, s_entry = found[sname]
        if b_entry.dtype != "U8" or s_entry.dtype != "U8":
            raise Mxfp4Error(
                f"{base}: blocks are {b_entry.dtype} and scales are {s_entry.dtype}; both must be U8")
        blocks_shape = b_entry.shape
        if len(blocks_shape) < 3 or blocks_shape[-1] != BYTES_PER_GROUP:
            raise Mxfp4Error(f"{base}: blocks have shape {blocks_shape}, which is not [..., rows, groups, 16]")
        if tuple(s_entry.shape) != tuple(blocks_shape[:-1]):
            raise Mxfp4Error(f"{base}: scales have shape {s_entry.shape} for blocks {blocks_shape}")
        if math.prod(blocks_shape) == 0:
            raise Mxfp4Error(
                f"{base}: the expert tensor is empty (shape {tuple(blocks_shape)}), which is a truncated or "
                f"corrupt checkpoint")
        _refuse_reserved_scales(base, src / s_shard, s_entry)
        out_shape = _expanded_shape(blocks_shape)
        expanded[base] = {"blocks": bname, "scales": sname, "shape": out_shape,
                          "bytes": math.prod(out_shape) * 2}
    total_out = sum(e["bytes"] for e in expanded.values())
    paired = {n for pair in pairs.values() for n in pair}
    passthrough = sum(t.nbytes for shard in names for t in per_shard[shard] if t.name not in paired)
    return {"shards": names, "expanded": expanded, "expanded_bytes": total_out,
            "passthrough_bytes": passthrough, "per_shard": per_shard, "found": found}


def _write_shard(out_path, items):
    """Write one safetensors shard from `(name, dtype, shape, byte source)` items, streamed.

    A byte source is either a callable returning the bytes, called once per tensor so only one is
    alive at a time, or a `bytes`-like. The header is computed first from the declared shapes, so
    nothing needs to be held to know where each tensor will sit.
    """
    header = {"__metadata__": {"format": "pt"}}
    offset = 0
    for name, dtype, shape, nbytes, _ in items:
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    blob = json.dumps(header, separators=(",", ":")).encode("utf-8")
    blob += b" " * (-len(blob) % 8)
    with open(out_path, "wb") as fh:
        fh.write(struct.pack("<Q", len(blob)))
        fh.write(blob)
        for name, _dtype, _shape, nbytes, source in items:
            data = source() if callable(source) else source
            if len(data) != nbytes:
                raise Mxfp4Error(f"{name!r} produced {len(data)} bytes, and its header declares {nbytes}")
            fh.write(data)


def _bf16_bytes(tensor):
    return memoryview(tensor.contiguous().reshape(-1).view(torch.uint8).numpy())


def _write_expanded_shard(src, shard, plan, *, out_dir, log):
    """Stream one output shard: pass-through tensors as they are, expert pairs expanded one at a time."""
    found = plan["found"]
    entries = plan["per_shard"][shard]
    consumed_scales = {e["scales"] for e in plan["expanded"].values()}
    items = []
    for t in entries:
        if t.name in consumed_scales:
            continue
        if t.name.endswith(BLOCKS_SUFFIX) and t.name[: -len(BLOCKS_SUFFIX)] in plan["expanded"]:
            base = t.name[: -len(BLOCKS_SUFFIX)]
            info = plan["expanded"][base]
            items.append((base, "BF16", info["shape"], info["bytes"],
                          _expand_callable(src, found, info)))
            continue
        items.append((t.name, t.dtype, t.shape, t.nbytes,
                      _raw_callable(src, shard, t)))
    out_path = out_dir / shard
    _write_shard(out_path, items)
    log(f"  wrote {shard}: {len(items)} tensor(s), {out_path.stat().st_size / 1e9:.2f} GB")


def _raw_callable(src, shard, entry):
    def read():
        return streaming.read_tensor(str(src / shard), entry)
    return read


def _expand_callable(src, found, info):
    def expand():
        b_shard, b_entry = found[info["blocks"]]
        s_shard, s_entry = found[info["scales"]]
        blocks = _tensor_array(streaming.read_tensor(str(src / b_shard), b_entry), b_entry)
        scales = _tensor_array(streaming.read_tensor(str(src / s_shard), s_entry), s_entry)
        expanded = dequantise(blocks, scales)
        if list(expanded.shape) != list(info["shape"]):
            raise Mxfp4Error(f"{info['blocks']}: expanded to {tuple(expanded.shape)}, expected {info['shape']}")
        data = _bf16_bytes(expanded)
        del blocks, scales, expanded
        return data
    return expand


#: What the free-space figure cannot see under WSL. The guest reads a sparse virtual disk file whose
#: apparent size is what `statvfs` reports, and the Windows volume that file lives on can be far smaller.
WSL_CAVEAT = ("this is the Linux guest's own view of its virtual disk. Under WSL the disk is a sparse file "
              "on a Windows volume, and that volume's free space is not visible from here, so the real room "
              "may be less than this figure. Check the Windows drive it lives on before a large write")


def under_wsl():
    """Whether this process runs under WSL, where the free-space figure describes a virtual disk.

    The kernel string names Microsoft under WSL1 and WSL2 alike. Both signals are read, because either
    alone can be absent in a minimal image.
    """
    try:
        if "microsoft" in Path("/proc/version").read_text(encoding="utf-8", errors="replace").lower():
            return True
    except OSError:
        pass
    return bool(os.environ.get("WSL_DISTRO_NAME"))


def _free_space_check(out, needed, log):
    free = free_bytes_for(out)
    need = int(needed * DISK_MARGIN) + DISK_FLOOR_BYTES
    caveat = f" {WSL_CAVEAT}." if under_wsl() else ""
    if free is None:
        log("  disk: free space could not be read on this filesystem, so none was checked." + caveat)
        return
    if free < need:
        raise Mxfp4Error(
            f"the bf16 copy needs about {need / 1e9:.1f} GB free beside {out}, and only "
            f"{free / 1e9:.1f} GB is free there. Free the space or write the output on a larger volume."
            + caveat)
    log(f"  disk: {free / 1e9:.1f} GB free by the filesystem, {need / 1e9:.1f} GB needed." + caveat)


def _companion_files(src):
    """The files the conversion copies unchanged, validated, in name order.

    One list for both the copy and the fingerprint. The fingerprint has to cover exactly what is copied:
    a tokenizer that changed in the source but was not hashed would be reused, stale, with the old file in it.
    """
    files = []
    for entry in sorted(src.iterdir()):
        if (
            entry.name == "config.json"
            or entry.suffix == ".safetensors"
            or entry.name == "model.safetensors.index.json"
        ):
            continue
        if entry.is_dir():
            raise Mxfp4Error(
                f"{entry.name}/ is a subfolder of the checkpoint, which the conversion does not know how to "
                f"copy. Remove it from the source or convert the files by hand.")
        if not entry.is_file():
            raise Mxfp4Error(
                f"{entry.name} is neither a file nor a folder (a broken link, perhaps), so it cannot be copied"
            )
        files.append(entry)
    return files


def _copy_companions(src, out_dir, log):
    for entry in _companion_files(src):
        shutil.copy2(entry, out_dir / entry.name)
    log("  copied the tokenizer and configuration files unchanged")


def _write_config(src, out_dir):
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    cfg.pop("quantization_config", None)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")


def _write_index(out_dir, shard_entries, total):
    weight_map = {}
    for shard, names in shard_entries.items():
        for name in names:
            weight_map[name] = shard
    doc = {"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))}
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


#: The read size for hashing a shard, which bounds the memory the fingerprint holds at once.
FINGERPRINT_CHUNK = 8 << 20


def source_fingerprint(src):
    """A sha256 over every byte the conversion depends on: the config, the index, and every shard.

    A folder NAME is not an identity, and neither is a size or a header. A retrained checkpoint keeps
    its shapes, its dtypes and its byte count, so none of those change when its weights do; only the
    bytes do. So every shard is hashed in full, in chunks, which costs one sequential read of the source
    before the conversion starts (about 13 GB for gpt-oss-20b, a fraction of the conversion's own work).
    """
    h = hashlib.sha256()
    for name in ("config.json", "model.safetensors.index.json"):
        path = src / name
        if path.exists():
            _hash_file(h, name, path)
    for shard in _shards(src):
        _hash_file(h, shard, src / shard)
    for path in _companion_files(src):
        _hash_file(h, path.name, path)
    return h.hexdigest()


def _hash_file(h, name, path):
    h.update(name.encode() + b"\0" + str(path.stat().st_size).encode() + b"\0")
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(FINGERPRINT_CHUNK), b""):
            h.update(chunk)
    h.update(b"\0")


def _marker_matches(out, src, fingerprint):
    try:
        doc = json.loads((out / MARKER_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (doc.get("schema") == MARKER_SCHEMA and doc.get("source") == src.name
            and doc.get("source_fingerprint") == fingerprint)


def _discard_partial(partial, primary, log):
    """Remove a failed conversion's partial output, loudly if that removal fails.

    The error that stopped the conversion stays the one raised. A failed removal is reported with its
    path and attached to that error as a note, so the person sees both and knows what to delete.
    """
    try:
        shutil.rmtree(partial)
    except OSError as cleanup:
        message = (f"could not remove the partial conversion at {partial} ({cleanup}); remove it by hand "
                   f"before the next run")
        log(f"WARNING: {message}")
        primary.add_note(message)


def convert(src, out, *, log=print):
    """Write a bf16 copy of an MXFP4 checkpoint at `out`. Returns a summary dict.

    Idempotent: an `out` that already holds this conversion is reported and left alone. An `out`
    that exists and is not this conversion is refused, because it could be someone's work.
    """
    src, out = Path(src), Path(out)
    started = time.monotonic()
    plan = plan_conversion(src)
    fingerprint = source_fingerprint(src)
    if out.exists():
        if _marker_matches(out, src, fingerprint):
            log(f"  {out} already holds this conversion of this exact source, so nothing was written")
            return {"out": str(out), "reused": True, "tensors_expanded": len(plan["expanded"])}
        raise Mxfp4Error(
            f"{out} already exists and is not a conversion of this exact {src.name} (a different "
            f"checkpoint, or the same one changed since it was converted). Choose another output, or "
            f"remove {out} yourself if you no longer need it.")
    log(f"expanding {src.name} to bfloat16: {len(plan['expanded'])} expert tensor(s) in "
        f"{len(plan['shards'])} shard(s), {plan['expanded_bytes'] / 1e9:.2f} GB expanded")
    _free_space_check(out, plan["expanded_bytes"] + plan["passthrough_bytes"], log)

    partial = out.with_name(out.name + PARTIAL_SUFFIX)
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    try:
        shard_names = {}
        for shard in plan["shards"]:
            _write_expanded_shard(src, shard, plan, out_dir=partial, log=log)
            written = streaming.tensors(str(partial / shard))
            shard_names[shard] = [t.name for t in written]
        total = sum(t.nbytes for shard in plan["shards"] for t in streaming.tensors(str(partial / shard)))
        _write_index(partial, shard_names, total)
        _write_config(src, partial)
        _copy_companions(src, partial, log)
        marker = {"schema": MARKER_SCHEMA, "source": src.name, "source_fingerprint": fingerprint,
                  "tensors_expanded": len(plan["expanded"]), "bytes": total,
                  "took_s": round(time.monotonic() - started, 1)}
        (partial / MARKER_NAME).write_text(json.dumps(marker, indent=2) + "\n", encoding="utf-8")
        os.replace(partial, out)
    except BaseException as primary:
        _discard_partial(partial, primary, log)
        raise
    log(f"  wrote {out} in {time.monotonic() - started:.0f}s")
    return {"out": str(out), "reused": False, "tensors_expanded": len(plan["expanded"]), "bytes": total}


def main(argv=None):
    from .argresolve import ParserThatNamesUnknownFlags
    ap = ParserThatNamesUnknownFlags(
        allow_abbrev=False,
        prog="python -m senbonzakura.mxfp4",
        description="Write a bfloat16 copy of an MXFP4 checkpoint (gpt-oss as published), so the "
                    "editor can rewrite it. The source is left untouched.")
    ap.add_argument("src", help="local folder holding the MXFP4 checkpoint")
    ap.add_argument("out", help="folder to create for the bfloat16 copy; must not exist yet")
    a = ap.parse_args(argv)
    try:
        convert(a.src, a.out, log=lambda m: print(m, flush=True))
    except Mxfp4Error as e:
        raise SystemExit(f"{PROG}: {e}") from e
    return 0


if __name__ == "__main__":   # pragma: no cover
    raise SystemExit(main())
