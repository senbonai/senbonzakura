# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The GGUF export job: quantised copies of one GGUF, one step per size.

WHAT IT DOES

Each size is a separate step. A step quantises the source with `quantise.run`, into a temporary folder
beside the target, checks the result with `gguf_io.verify` against the size it was asked for, and only then
renames it into place. A target that is already there and verifies is kept, so re-running after an
interruption does not write the same file twice. A target that is there and does not verify is refused and
left alone, because a file of that name that is not what it claims is not ours to overwrite.

THE SIZE LIST IS DATA

`QUANT_SIZES` is read from `quantise.QUANT_TYPES`, minus the two conversions (F16 and BF16) that are not
quantisations. Adding a size to `quantise` makes it available here with no change to this file.

WHAT SHIPS ON, AND WHAT IS OFF

Q4_K_M is the only size enabled by default, as the candidate's default says. Every other size is refused with
a reason while `EXTRA_SIZES_ENABLED` is False. The constant is not read from the environment, for the reason
given in `plugins.py`: nothing outside the program should be able to widen what it writes.

WHAT IT REFUSES BEFORE ANY WORK

A missing or non-GGUF source, a missing output folder, a size that is not in the list or named twice, an
imatrix that is not a file, and a target that would land on the source itself. Each is refused before the
first byte is written, so a refusal costs nothing.
"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from . import gguf_io, quantise

#: The size an export writes when the caller names none.
DEFAULT_SIZES = ("Q4_K_M",)

#: Every quantisation `quantise` can write. F16 and BF16 are conversions, not quantisations, so they are left out.
QUANT_SIZES = tuple(t for t in quantise.QUANT_TYPES if t not in ("F16", "BF16"))

#: Whether sizes beyond `DEFAULT_SIZES` may be written at all. OFF in this build.
EXTRA_SIZES_ENABLED = False

#: The folder prefix a step builds its file in before the rename. One folder per size, so two steps never share one.
WORK_PREFIX = ".export-"


class ExportError(Exception):
    """An export was refused or failed, with the reason in the message and the cause chained."""


@dataclass(frozen=True)
class Step:
    """One size to write: the source it comes from, the file it will become, and the imatrix it uses, if any."""

    size: str
    source: Path
    target: Path
    imatrix: Path | None


def plan(source, out_dir, *, sizes=None, imatrix=None):
    """The steps for one export, or a refusal naming the first thing wrong. Nothing is written here."""
    src = Path(source)
    if not src.is_file():
        raise ExportError(f"the source {src} is not a file, so there is nothing to export")
    if src.suffix.lower() != quantise.GGUF_SUFFIX:
        raise ExportError(f"the source {src.name} does not end in {quantise.GGUF_SUFFIX}, so it is not a GGUF file")
    out = Path(out_dir)
    if not out.is_dir():
        raise ExportError(f"the output folder {out} is not a folder")
    chosen = DEFAULT_SIZES if sizes is None else tuple(sizes)
    if not chosen:
        raise ExportError("no size was named, so there is nothing to write")
    seen = set()
    for size in chosen:
        if size not in QUANT_SIZES:
            raise ExportError(f"{size!r} is not a size this export writes. The sizes are: {', '.join(QUANT_SIZES)}.")
        if size in seen:
            raise ExportError(f"{size} is named twice, so it would be written twice. Name each size once.")
        seen.add(size)
        if size not in DEFAULT_SIZES and not EXTRA_SIZES_ENABLED:
            raise ExportError(
                f"{size} is switched off in this build. Only {', '.join(DEFAULT_SIZES)} is written, "
                f"so nothing was exported.")
    im = None
    if imatrix is not None:
        im = Path(imatrix)
        if not im.is_file():
            raise ExportError(f"the importance matrix {im} is not a file, so the export was not started")
    steps = []
    for size in chosen:
        target = out / quantise.default_output(src, size).name
        if target.resolve() == src.resolve():
            raise ExportError(f"the target {target.name} would be the source itself, so it was refused")
        steps.append(Step(size=size, source=src, target=target, imatrix=im))
    return steps


def _quantise(argv, log):
    return quantise.run(argv, log=log)


def _work_folder(step):
    return step.target.parent / f"{WORK_PREFIX}{step.size}"


def _clear(folder):
    if folder.exists():
        shutil.rmtree(folder)


def run(steps, *, quantiser=None, verifier=None, log=print):
    """Write each step's target, or keep the one already there, and return what each step did.

    `quantiser` and `verifier` default to `quantise.run` and `gguf_io.verify`. They are parameters so a test can
    stand in for the llama tools, which need a built binary and a checkpoint.
    Returns a list of (size, target, status), where status is "written" or "kept".
    """
    quantiser = quantiser if quantiser is not None else _quantise
    verifier = verifier if verifier is not None else gguf_io.verify
    results = []
    for step in steps:
        if step.target.exists():
            try:
                verifier(step.target, expect_quant=step.size)
            except (gguf_io.GGUFError, OSError) as e:
                raise ExportError(
                    f"{step.target.name} is already in the output folder and is not a {step.size} file that "
                    f"verifies ({e}). It was left alone. Move it aside to export again.") from e
            log(f"export: kept {step.target.name}, which already verifies as {step.size}")
            results.append((step.size, step.target, "kept"))
            continue
        work = _work_folder(step)
        _clear(work)
        work.mkdir()
        staged = work / step.target.name
        argv = [str(step.source), str(staged), "--type", step.size]
        if step.imatrix is not None:
            argv += ["--imatrix", str(step.imatrix)]
        try:
            try:
                status = quantiser(argv, log)
            except Exception as e:
                raise ExportError(f"quantising to {step.size} failed: {type(e).__name__}: {e}") from e
            if status not in (None, 0):
                raise ExportError(f"quantising to {step.size} exited {status}. Nothing was written.")
            try:
                verifier(staged, expect_quant=step.size)
            except (gguf_io.GGUFError, OSError) as e:
                raise ExportError(f"the {step.size} file did not verify ({e}). Nothing was written.") from e
            os.replace(staged, step.target)
        finally:
            _clear(work)
        log(f"export: wrote {step.target.name} as {step.size}")
        results.append((step.size, step.target, "written"))
    return results
