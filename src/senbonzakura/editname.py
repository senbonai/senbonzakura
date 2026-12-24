# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The default name for an edited copy: the base model's name with `-senbonzakura-abliterated` after it.

Community tools name a refusal-removed model by ending its name in the tool, so `Qwen3-1.7B` edited by one
tool becomes `Qwen3-1.7B-heretic`. This tool's copies end in `-senbonzakura-abliterated`, and the GGUF
quant tag goes after that, as in `Qwen3-1.7B-senbonzakura-abliterated-Q4_K_M.gguf`.

The name is only a default. Whoever runs the edit may type another, and a typed name is kept as typed.

A hub id is `org/name`, and the org is dropped, because the copy is not the org's. Characters that a file
system or a URL may not hold become hyphens, so the name is always safe as a folder or a file name. The suffix
is never doubled.
"""
from __future__ import annotations

import re

#: What every default edited name ends in. The hyphens are part of the identifier, so they stay.
SUFFIX = "-senbonzakura-abliterated"

#: The longest a default name may be, suffix included, so that no name overruns a file system's limit.
MAX_LENGTH = 120

#: The fallback stem when the base name has nothing usable in it, such as a name written only in another alphabet.
FALLBACK_STEM = "model"

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


def base_stem(base):
    """The base model's own name: its last path or id part, with each unsafe run of characters made a hyphen.

    Returns an empty string when nothing usable is left, so the caller decides the fallback.
    """
    text = str(base).strip().replace("\\", "/").rstrip("/")
    last = text.rsplit("/", 1)[-1]
    return _UNSAFE.sub("-", last).strip("-.")


def edited_name(base):
    """The default name for an edited copy of `base`: `<base stem>-senbonzakura-abliterated`.

    A base that already ends in the suffix keeps one copy of it, and the name is capped so it stays within
    `MAX_LENGTH`. A base with no usable characters is named after `FALLBACK_STEM`.
    """
    stem = base_stem(base)
    if stem.lower().endswith(SUFFIX):
        stem = stem[: -len(SUFFIX)]
    elif stem.lower() == SUFFIX[1:]:
        stem = ""
    stem = stem[: MAX_LENGTH - len(SUFFIX)].rstrip("-.") or FALLBACK_STEM
    return stem + SUFFIX


def resolve_out(args):
    """Give `args.out` its default when no `--out` was typed: the base model's edited name, from `--model`.

    The default cannot be written into `add_argument`, because argparse fills defaults before it knows the model.
    A value that was typed is kept exactly as it was typed.
    """
    if getattr(args, "out", None) is None:
        args.out = edited_name(getattr(args, "model", None) or "model")
    return args
