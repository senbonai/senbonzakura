# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Editing a stock quantised model: the route, the format check, the provenance and the measured difference.

WHAT IS HERE, AND WHAT IS NOT

The candidate's edit loads the base model, applies the edit in four bit, and writes a quantised copy back in the
same format. Loading and editing the weights needs torch and a card, so they are not built here. What is built
is the part that is pure logic: the plan that says which stock file is edited, from which base, into which file;
the format check that refuses a stock file this build cannot write back; the provenance record that says where
the base came from; and the report of the measured difference between the stock file and the edited copy.

THE BASE LINK IS AN INPUT

The candidate finds the base through the architecture watcher. The watcher lives on another branch and is not
merged into this one, so the base repository is passed in by the caller and validated here, at the boundary.
Nothing is guessed from a filename: a stock file that names no base is a refusal in the caller, not a plan here.

THE DEFAULT IS A MEASUREMENT, NEVER AN EQUALITY CLAIM

The difference report states each measured difference and says plainly that the edited copy is not claimed to
equal the stock file plus the edit. The equality study needs a GPU and is not part of this build.

THE SWITCH

`EDIT_ENABLED` is a constant set to `False`. A plan is refused with a plain reason while it is off, for the
reason given for the plugin switch: nothing outside the program should be able to turn on the writing of
edited weights.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from . import gguf_export, gguf_io, quantise
from ._lazyre import LazyPattern

#: Whether a stock file may be edited at all. OFF in this build.
EDIT_ENABLED = False

#: The bit width the base is loaded at for the edit. Four bit, as the candidate sets.
EDIT_BITS = 4

#: The written claim, printed with every report. Fixed text, so no report can drop it.
NOT_CLAIMED = ("Equality between the edited copy and the stock file plus the edit is NOT claimed. "
               "The differences below are measured, not proven equal.")

#: A Hugging Face style repository name: an owner and a name, each starting with a letter or digit and then
#: holding letters, digits, '.', '_' or '-'.
_REPO = LazyPattern(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")


class EditRefusedError(Exception):
    """An edit was refused, with the reason in the message. Nothing is written when this is raised."""


# The bare name predates the Error suffix; kept so existing imports keep working.
EditRefused = EditRefusedError


@dataclass(frozen=True)
class EditPlan:
    """The stock file, the base it came from, the format it is written back in, and the file it will become."""

    stock: Path
    base_repo: str
    quant: str
    architecture: str
    target: Path


def plan(stock, out_dir, *, base_repo):
    """The plan for one edit, or a refusal naming the first thing wrong. Nothing is written here."""
    if not EDIT_ENABLED:
        raise EditRefusedError(
            "editing a stock quantised model is switched off in this build, so no edited copy is written. "
            "Nothing was changed.")
    path = Path(stock)
    if not path.is_file():
        raise EditRefusedError(f"the stock file {path} is not a file, so there is nothing to edit")
    if path.suffix.lower() != quantise.GGUF_SUFFIX:
        raise EditRefusedError(
            f"the stock file {path.name} does not end in {quantise.GGUF_SUFFIX}, so it is not a GGUF file")
    out = Path(out_dir)
    if not out.is_dir():
        raise EditRefusedError(f"the output folder {out} is not a folder")
    try:
        head = gguf_io.read_header(path)
    except gguf_io.GGUFError as e:
        raise EditRefusedError(f"{path.name} is not a GGUF this reader can parse ({e}), so it was not edited") from e
    quant = head.get("file_type")
    if quant not in gguf_export.QUANT_SIZES:
        raise EditRefusedError(
            f"the stock file is {quant!r}, which an edit cannot write back. The formats it can write are: "
            f"{', '.join(gguf_export.QUANT_SIZES)}.")
    architecture = head.get("architecture")
    if not architecture:
        raise EditRefusedError(f"{path.name} names no architecture in its header, so the edit cannot be checked")
    if not isinstance(base_repo, str) or not _REPO.match(base_repo) or ".." in base_repo:
        raise EditRefusedError(
            f"the base {base_repo!r} is not a repository name. It is an owner and a name, separated by a slash, "
            f"with letters, digits, '.', '_' and '-' only.")
    target = out / f"{path.stem}-edit{quantise.GGUF_SUFFIX}"
    if target.exists():
        raise EditRefusedError(
            f"{target.name} is already in the output folder. It was left alone; move it aside to edit again.")
    return EditPlan(stock=path, base_repo=base_repo, quant=quant, architecture=architecture, target=target)


def provenance(edit_plan: EditPlan) -> dict:
    """The record that says where the edited copy's base came from. Keys are fixed so two records compare cleanly."""
    return {
        "architecture": edit_plan.architecture,
        "base": edit_plan.base_repo,
        "edit_bits": EDIT_BITS,
        "format": edit_plan.quant,
        "kind": "stock-edit",
        "stock": edit_plan.stock.name,
    }


def _number(value, metric, which):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise EditRefusedError(
            f"the {which} figure for {metric!r} is {value!r}, which is not a finite number, "
            f"so no difference is reported")
    return float(value)


def difference(original: dict, edited: dict, metrics) -> dict:
    """The measured difference, per metric, with the fixed statement that equality is not claimed.

    Each metric must be named once, and present with a finite number on both sides. A missing or broken figure is a
    refusal rather than a difference computed from nothing.
    """
    names = tuple(metrics)
    if not names:
        raise EditRefusedError("no metric was named, so there is no difference to report")
    if len(set(names)) != len(names):
        raise EditRefusedError("a metric is named twice, so one difference would be reported twice")
    rows = []
    for name in names:
        if name not in original or name not in edited:
            raise EditRefusedError(
                f"{name!r} is missing from one of the two measurements, so its difference is not reported")
        before = _number(original[name], name, "stock")
        after = _number(edited[name], name, "edited")
        rows.append({"metric": name, "stock": before, "edited": after, "difference": after - before})
    return {"claim": NOT_CLAIMED, "rows": rows}
