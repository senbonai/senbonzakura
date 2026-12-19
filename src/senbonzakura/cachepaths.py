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
   and a chain longer than `MAX_LINKS` hops, or one that comes back to a link it has already passed,
   is refused.
4. A file is opened once. The real path is resolved, the file is opened, and the path is resolved
   again and compared with the open file. If anything moved between the check and the open, the read
   is refused. A check that is not tied to the open is a race the attacker wins.

The walk itself is the Rust crate `sz-cachepaths`, which the engine binds as `senbonzakura._native`.
This module keeps the names callers use and the one step that stays in Python: the open and the
same-file check in `open_within`. The same-file check needs the file identity of the open handle, and
the standard library exposes that on Windows only through an unstable API, so it stays here.

Every refusal raises `LinkRefusedError` with a plain sentence that names the file and says it wasn't
read. Nothing here passes a raw system error on to a person, because a person reads these messages.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, BinaryIO

from . import _native

if TYPE_CHECKING:
    from collections.abc import Callable

LinkRefusedError = _native.LinkRefusedError
#: The most links one chain may pass before it is refused. A real cache is two hops
#: (snapshot to model blob to shared blob).
MAX_LINKS = _native.LINK_MAX_LINKS
#: A record names a model's blobs, one short line each. Anything larger is refused unread past this size.
MAX_RECORD_BYTES = _native.LINK_MAX_RECORD_BYTES


def model_folder(folder):
    """The model's own folder for a snapshot or model path (`models--org--name`), or `folder` itself for
    anything else.
    """
    return _native.link_model_folder(os.fspath(folder))


def resolve_within(path, root):
    """The verified real path of `path`, if every link on the way stays inside the model or its shared blobs.

    `root` is the model's folder (a snapshot path is accepted and mapped to its model). Otherwise
    LinkRefusedError. Nothing is opened or read as a file here, except a shared blob's record, which is
    read in full and checked. `open_within` is the call that reads the file, and it resolves again.
    """
    return _native.link_resolve_within(os.fspath(path), os.fspath(root))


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
    return _native.link_is_within(os.fspath(path), os.fspath(root))
