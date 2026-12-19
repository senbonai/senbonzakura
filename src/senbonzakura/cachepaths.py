# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo

"""Which links a model's files may follow, and how a file is opened once it has passed.

A Hugging Face cache is made of links by design: every weight in `snapshots/<rev>/` is a link into
`blobs/`. A reader that refuses every link cannot read a normal cache, and a reader that follows
every link can be sent anywhere on the disk by a folder someone else shared. This module is the one
rule both readers use (the Format reshard fence and the research mode cage):

1. A link is followed only when its resolved target is inside the model's own folder.
2. A shared store keeps many models' blobs in one `blobs/` folder beside the models. A link from a
   model into that folder is followed only when the blob's record lists this model's own blob entry
   by name. Any other shared blob, including another model's blob, is refused. A missing, unreadable
   or oversized record is refused too, so the answer on a doubt is always no.
3. A chain of links is followed hop by hop, every hop must stay inside the model or the shared folder,
and a chain longer
   than `MAX_LINKS` hops, or one that comes back to a link it has already passed, is refused.
4. A file is opened once. The real path is resolved, the file is opened, and the path is resolved
   again and compared with the open file. If anything moved between the check and the open, the read
   is refused. A check that is not tied to the open is a race the attacker wins.

Every refusal raises `LinkRefusedError` with a plain sentence that names the file and says it wasn't
read. Nothing here passes a raw system error on to a person, because a person reads these messages.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, BinaryIO

if TYPE_CHECKING:
    from collections.abc import Callable

#: The most links one chain may pass before it is refused. A real cache is two hops
#: (snapshot to model blob to shared blob).
MAX_LINKS = 8
#: A record names a model's blobs, one short line each. Anything larger is refused unread past this size.
MAX_RECORD_BYTES = 4096

_WINDOWS_REPARSE_POINT = 0x400
#: Read once at import so the Windows branch can be driven on any machine by the tests.
_IS_WINDOWS = os.name == "nt"
_OUTSIDE = "is a link to somewhere outside the model's folder, so it wasn't read."
_JUNCTION = "is a shortcut or junction, which this doesn't follow, so it wasn't read."
_NOT_LISTED = "is a link to a shared file that this model's own record doesn't list, so it wasn't read."
_NO_RECORD = "is a link to a shared file whose record could not be read, so it wasn't read."


class LinkRefusedError(ValueError):
    """A path cannot be read because of where its links lead. The message is the plain reason."""


def model_folder(folder):
    """The model's own folder for a snapshot or model path (`models--org--name`), or `folder` itself for
    anything else.
    """
    parent = os.path.dirname(folder)
    if os.path.basename(folder).startswith("models--"):
        return folder
    if os.path.basename(parent) == "snapshots" and os.path.basename(os.path.dirname(parent)).startswith("models--"):
        return os.path.dirname(parent)
    return folder


def _shared_blobs(model):
    """The hub's shared blob folder when this model sits in a hub that keeps one, else None."""
    if not os.path.basename(model).startswith("models--"):
        return None
    blobs = os.path.join(os.path.dirname(model), "blobs")
    return blobs if os.path.isdir(blobs) else None


def _inside(real, root_real):
    return real == root_real or real.startswith(root_real.rstrip(os.sep) + os.sep)


def _is_windows_link(path):
    if os.path.islink(path):
        return True
    if hasattr(os.path, "isjunction") and os.path.isjunction(path):
        return True
    try:
        return bool(os.lstat(path).st_file_attributes & _WINDOWS_REPARSE_POINT)
    except AttributeError:
        return False


def _check_hop(current, name, model_real, shared_real):
    if _IS_WINDOWS and _is_windows_link(current):
        raise LinkRefusedError(f"{name} {_JUNCTION}")
    real = os.path.realpath(current)
    if _inside(real, model_real) or (shared_real is not None and _inside(real, shared_real)):
        return
    raise LinkRefusedError(f"{name} {_OUTSIDE}")


def _check_record(real, name, model, entry):
    """A shared blob is followed only when its record names this model's own blob entry by name.

    The record is written beside the blob by the hub, not by the model, so a folder cannot name a blob
    into another model's record by editing its own links. It must list `<model folder>/blobs/<entry>`.
    """
    if entry is None:
        raise LinkRefusedError(f"{name} {_NOT_LISTED}")
    wanted = f"{os.path.basename(model)}/blobs/{os.path.basename(entry)}"
    try:
        with open(real + ".refs", "rb") as handle:
            data = handle.read(MAX_RECORD_BYTES + 1)
    except OSError as exc:
        raise LinkRefusedError(f"{name} {_NO_RECORD}") from exc
    if len(data) > MAX_RECORD_BYTES:
        raise LinkRefusedError(f"{name} {_NO_RECORD}")
    try:
        lines = data.decode("utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise LinkRefusedError(f"{name} {_NO_RECORD}") from exc
    if wanted not in (line.strip() for line in lines):
        raise LinkRefusedError(f"{name} {_NOT_LISTED}")


def resolve_within(path, root):
    """The verified real path of `path`, if every link on the way stays inside the model or its shared blobs.

    `root` is the model's folder (a snapshot path is accepted and mapped to its model). Otherwise
    LinkRefusedError. Nothing is opened or read as a file here, except a shared blob's record, which is
    read in full and checked. `open_within` is the call that reads the file, and it resolves again.
    """
    name = os.path.basename(path) or path
    try:
        model = model_folder(root)
        model_real = os.path.realpath(model)
        shared = _shared_blobs(model)
        shared_real = os.path.realpath(shared) if shared is not None else None
        own_blobs = os.path.realpath(os.path.join(model, "blobs"))
        current, seen, entry = path, set(), None
        for _hop in range(MAX_LINKS + 1):
            if not os.path.islink(current):
                break
            if current in seen:
                raise LinkRefusedError(f"{name} links back to itself, so it wasn't read.")
            seen.add(current)
            if entry is None and os.path.realpath(os.path.dirname(current)) == own_blobs:
                entry = current
            current = os.path.join(os.path.dirname(current), os.readlink(current))
            _check_hop(current, name, model_real, shared_real)
        else:
            raise LinkRefusedError(f"{name} is linked through too many other files to follow, so it wasn't read.")
        _check_hop(path, name, model_real, shared_real)
        real = os.path.realpath(path)
        if not _inside(real, model_real):
            _check_record(real, name, model, entry)
    except OSError as exc:
        raise LinkRefusedError(f"{name} could not be checked, so it wasn't read.") from exc
    return real


def _changed(name):
    return LinkRefusedError(
        f"{name} changed while it was being read, so it wasn't read. Try again once nothing is changing in the folder."
    )


def open_within(path, root, *, _between_check_and_open: Callable[[str], None] | None = None) -> BinaryIO:
    """Open `path` for binary reading, once, and only if it resolves inside `root`.

    The file is opened at the real path that `resolve_within` checked. The path is then resolved again
    and must still name that same file (same device and inode), or the file is closed and the read is
    refused. `_between_check_and_open` is a test seam: it runs after the check and before the open, so a
    test can swap the link at the exact point where a race would land.
    """
    name = os.path.basename(path) or path
    real = resolve_within(path, root)
    if _between_check_and_open is not None:
        _between_check_and_open(path)
    try:
        handle = open(real, "rb")  # noqa: SIM115  the caller owns the handle and closes it
    except OSError as exc:
        raise LinkRefusedError(f"{name} could not be opened, so it wasn't read.") from exc
    try:
        again = resolve_within(path, root)
        same = again == real and os.path.samestat(os.fstat(handle.fileno()), os.stat(again))
    except LinkRefusedError:
        handle.close()
        raise
    except OSError as exc:
        handle.close()
        raise _changed(name) from exc
    if not same:
        handle.close()
        raise _changed(name)
    return handle


def is_within(path, root):
    """True when `path` resolves inside `root`. A reader that must say why calls `resolve_within`."""
    try:
        resolve_within(path, root)
    except LinkRefusedError:
        return False
    return True
