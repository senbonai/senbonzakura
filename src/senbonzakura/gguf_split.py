# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""A model split over several GGUF files (`name-00001-of-00003.gguf`), read as one.

WHY IT EXISTS

Big models are published as several files of a few gigabytes each, because a hosting service caps a file's size.
llama.cpp's `gguf-split` writes them: every part is a complete GGUF of its own (a header, a tensor table and its tensor
data), the first part carries all the model's settings, and each part records its place in three keys
(`split.no`, `split.count`, `split.tensors.count`, which `gguf.Keys.Split` names). Nothing joins the parts but those
keys and the file names, so a missing or swapped part can only be told by checking them.

gguf-py has the writing half of this (`GGUFWriter(split_max_size=...)`, the tests make real split files with it) and
nothing for reading, so the reading half is here.

WHAT IS CHECKED, EACH WITH A PLAIN REFUSAL

* every part the first part's name promises is in the folder, and any that are missing are named;
* every part's own `split.no` (counted from 0, as llama.cpp writes it) and `split.count` agree with its file name, and
  the parts agree with each other;
* a file that says it is one part of a split model but isn't named like one is refused, because its siblings can't be
  found;
* the first part carries the settings (an architecture), and no two parts claim one architecture each that differ;
* the tensor counts add up to `split.tensors.count`, and no tensor name is held in two parts;
* a part that can't be read as a GGUF is named, not skipped.

NEVER ONE WHOLE FILE IN MEMORY. A `SplitReader` opens each part with gguf-py's own reader, which maps the file instead
of reading it, and lists every part's tensors in order. A tensor's bytes are read only when it is unpacked, one at a
time, as for a file of one part.

CAPS. A part count past `MAX_PARTS` is refused before any file is opened, and a part's header is read up to
`MAX_PART_HEADER_BYTES` and no further, so a folder of hostile files can't make the check read gigabytes.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import re

from . import gguf_io
from ._lazyre import LazyPattern
from .unpackers import UnpackError

#: `name-00001-of-00003.gguf`: llama.cpp's own spelling, five digits each.
_SPLIT = LazyPattern(r"^(?P<stem>.+)-(?P<number>\d{5})-of-(?P<count>\d{5})\.gguf$", re.IGNORECASE)

#: The most parts one model may have. The biggest published models use a few hundred; this stops a name claiming 99,999.
MAX_PARTS = 1024

#: How much of a part's head is read. Later parts hold a tensor table and a few keys; the first part also holds the
#: tokeniser, which `gguf_io.MAX_HEADER_BYTES` allows for.
MAX_PART_HEADER_BYTES = 64 * 1024 * 1024

#: The three keys llama.cpp records a part's place in (`gguf.Keys.Split`).
KEY_NO = "split.no"
KEY_COUNT = "split.count"
KEY_TENSORS = "split.tensors.count"


class GGUFSplitError(UnpackError):
    """A set of GGUF parts this module won't read as one model, with the reason in plain words.

    `missing` lists the part file names that are absent, when that is the reason, so a caller can name them. `kind` says
    which sort of refusal it is, so a front end can treat them differently: `"missing"` (a part isn't there),
    `"damaged"` (a part's header or tensor table can't be read, which is a damaged or partial download) and `"mismatch"`
    (every part is there and readable, but they aren't one model).
    """

    def __init__(self, message, *, missing=(), kind="mismatch"):
        super().__init__(message)
        self.missing = tuple(missing)
        self.kind = kind


@dataclasses.dataclass(frozen=True)
class Part:
    """What a split file name says: the model's stem, this part's number and how many parts there are."""

    stem: str
    number: int
    count: int


@dataclasses.dataclass(frozen=True)
class Group:
    """A checked set of parts: their paths in order, the model's architecture and the tensors across all of them."""

    paths: tuple
    architecture: str | None
    tensors: int


def parse(name):
    """The `Part` a GGUF file name describes, or None when it isn't one part of a split model."""
    found = _SPLIT.match(os.path.basename(str(name)))
    if not found:
        return None
    return Part(found.group("stem"), int(found.group("number")), int(found.group("count")))


def is_split(name):
    """Whether a GGUF file name is one part of a model split over several files."""
    return parse(name) is not None


def part_names(name):
    """Every part file name a split model's name promises, in order.

    Refuses a part count that is zero or past the cap.
    """
    part = parse(name)
    if part is None:
        raise GGUFSplitError(f"{os.path.basename(str(name))} isn't one part of a split GGUF")
    if part.count < 1 or part.count > MAX_PARTS:
        raise GGUFSplitError(
            f"{os.path.basename(str(name))} says the model is split into {part.count} parts, and this reads between 1 "
            f"and {MAX_PARTS}, so the file name is wrong or the file isn't what it says"
        )
    if not 1 <= part.number <= part.count:
        raise GGUFSplitError(
            f"{os.path.basename(str(name))} is part {part.number} of {part.count}, which can't be: the part number "
            f"has to be between 1 and {part.count}"
        )
    return [f"{part.stem}-{n:05d}-of-{part.count:05d}.gguf" for n in range(1, part.count + 1)]


def _listing(folder):
    try:
        return {name.lower(): name for name in os.listdir(folder)}
    except OSError as exc:
        raise GGUFSplitError(
            f"the folder {folder} couldn't be listed to find the other parts ({exc.strerror or exc})"
        ) from exc


def _words(names):
    names = list(names)
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def find_parts(path):
    """The paths of every part of the split model `path` belongs to, in order, or a refusal naming what is missing.

    `path` may be any one part. A file that isn't one part of a split model comes back as the one path itself, so a
    caller can treat every GGUF alike.
    """
    path = str(path)
    if not is_split(path):
        return [path]
    folder = os.path.dirname(path) or "."
    present = _listing(folder)
    wanted = part_names(path)
    found, missing = [], []
    for name in wanted:
        actual = present.get(name.lower())
        if actual is None:
            missing.append(name)
        else:
            found.append(os.path.join(folder, actual))
    if missing:
        noun = "is" if len(missing) == 1 else "are"
        raise GGUFSplitError(
            f"this model is split into {len(wanted)} GGUF files, and {_words(missing)} {noun} missing from the "
            f"folder. Download {'it' if len(missing) == 1 else 'them'} into the same folder as the other parts, "
            f"then try again.",
            missing=missing,
            kind="missing",
        )
    return found


def _head(path, read):
    try:
        header = read(path, max_bytes=MAX_PART_HEADER_BYTES)
    except (gguf_io.GGUFError, OSError, ValueError) as exc:
        raise GGUFSplitError(
            f"{os.path.basename(path)}, one part of a split GGUF, couldn't be read ({exc}). The file may be damaged or "
            f"only partly downloaded: download it again.",
            kind="damaged",
        ) from exc
    return header


def _integer(metadata, key):
    value = metadata.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def inspect(path, *, read=gguf_io.read_header, names=None):
    """Check every part of the split model `path` belongs to, and return the `Group`; refuse with a plain reason.

    `read` reads one header and returns `{"metadata", "tensor_count", ...}`, as `gguf_io.read_header` does; the app
    passes its own capped reader. `names`, when given, is the list of tensor names for each part (used by callers that
    already read them) and is otherwise read with the same `read` and `gguf_io.read_tensor_info`.
    """
    if not is_split(path):
        header = _head(str(path), read)
        metadata = header.get("metadata") or {}
        said = _integer(metadata, KEY_COUNT)
        if said is not None and said > 1:
            raise GGUFSplitError(
                f"{os.path.basename(str(path))} is one part of a model split into {said} files, but its name doesn't "
                f"say so, so the other parts can't be found. Use the file names the parts were published under "
                f"(name-00001-of-{said:05d}.gguf and so on)."
            )
        return Group((str(path),), metadata.get("general.architecture"), int(header.get("tensor_count", 0)))
    paths = find_parts(path)
    count = len(paths)
    architecture = None
    total = 0
    claimed = None
    for index, part in enumerate(paths, 1):
        header = _head(part, read)
        metadata = header.get("metadata") or {}
        label = os.path.basename(part)
        number = _integer(metadata, KEY_NO)
        said = _integer(metadata, KEY_COUNT)
        if number is not None and number != index - 1:
            raise GGUFSplitError(
                f"{label} says it is part {number + 1} of the split model, but its file name says part {index}, so the "
                f"parts aren't from one download. Download every part again."
            )
        if said is not None and said != count:
            raise GGUFSplitError(
                f"{label} says the model has {said} parts, but its file name says {count}, so the parts aren't from "
                f"one download. Download every part again."
            )
        tensors = _integer(metadata, KEY_TENSORS)
        if tensors is not None:
            if claimed is not None and tensors != claimed:
                raise GGUFSplitError(
                    f"the parts disagree on how many tensors the model has ({claimed} and {tensors}), so they aren't "
                    f"from one download. Download every part again."
                )
            claimed = tensors
        mine = metadata.get("general.architecture")
        if isinstance(mine, str) and mine:
            if architecture is not None and mine != architecture:
                raise GGUFSplitError(
                    f"the parts are of different designs ({architecture} and {mine}), so they aren't one model"
                )
            architecture = mine
        total += int(header.get("tensor_count", 0))
    if architecture is None:
        raise GGUFSplitError(
            f"none of the {count} parts says what design the model is, so they can't be read as one model. Download "
            f"the first part again, because it carries the model's settings."
        )
    if claimed is not None and claimed != total:
        raise GGUFSplitError(
            f"the parts hold {total} tensors between them and the model says it has {claimed}, so a part is damaged or "
            f"belongs to another download. Download every part again."
        )
    return Group(tuple(paths), architecture, total)


def tensor_names(paths, *, read_tensors=gguf_io.read_tensor_info):
    """Every part's tensor names, or a refusal naming a tensor two parts both hold. Returns the names in order."""
    seen = {}
    ordered = []
    for part in paths:
        try:
            infos = read_tensors(part, max_bytes=MAX_PART_HEADER_BYTES)
        except (gguf_io.GGUFError, OSError, ValueError) as exc:
            raise GGUFSplitError(
                f"{os.path.basename(part)}, one part of a split GGUF, has a tensor table that couldn't be read "
                f"({exc}). Download it again.",
                kind="damaged",
            ) from exc
        for info in infos:
            name = info["name"]
            if name in seen:
                raise GGUFSplitError(
                    f"the tensor {name} is held in both {os.path.basename(seen[name])} and "
                    f"{os.path.basename(part)}, so the parts aren't one model"
                )
            seen[name] = part
            ordered.append(name)
    return ordered


class SplitReader:
    """gguf-py's reader, over every part of a split model: `fields` from the first part, `tensors` from all of them.

    Each part is opened by gguf-py's own reader, which maps its file and reads nothing until a tensor's `data` is
    touched, so the model is never held whole.
    """

    def __init__(self, readers, paths):
        self.readers = list(readers)
        self.paths = tuple(paths)
        self.fields = self.readers[0].fields
        self.tensors = [tensor for reader in self.readers for tensor in reader.tensors]


def open_reader(path, reader_class):
    """A reader over the file at `path`, or over every part when it is one part of a split model.

    `reader_class` is gguf-py's `GGUFReader`; it is passed in so this module never imports gguf itself.
    """
    if not is_split(path):
        return reader_class(str(path))
    group = inspect(path)
    tensor_names(group.paths)
    return SplitReader([reader_class(p) for p in group.paths], group.paths)


@contextlib.contextmanager
def reading_parts(gguf_module):
    """For the length of the block, `gguf_module.GGUFReader(path)` reads every part when `path` is one part of a split
    model.

    This is for code that opens the reader by name and can't be handed one, such as transformers' own GGUF loader, which
    reads the settings and decides whether the embedding is tied from every tensor's name. Given only the first part it
    would miss an output head held in the last. A call with any other argument, or for a file that isn't split, goes
    to the real reader unchanged. Not safe to use from two threads at once.
    """
    original = gguf_module.GGUFReader

    def opener(path, *args, **kwargs):
        if args or kwargs or not is_split(path):
            return original(path, *args, **kwargs)
        return open_reader(path, original)

    gguf_module.GGUFReader = opener
    try:
        yield
    finally:
        gguf_module.GGUFReader = original
