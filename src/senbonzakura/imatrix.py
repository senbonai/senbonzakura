# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""`senbonzakura imatrix`: compute an importance matrix, so a quantisation can be compared fairly.

WHAT AN IMPORTANCE MATRIX IS, IN ONE PARAGRAPH

Quantising a model means storing each weight in fewer bits, and the question is which weights can
afford to lose precision. A plain quantisation answers "all of them equally". An importance matrix
answers it with evidence: run some text through the model, watch which weights actually move the
activations, and spend the bits there. Same file size, better output, and llama.cpp names the
result `i1-` by convention.

WHY THIS IS HERE RATHER THAN LEFT TO WHOEVER SERVES THE MODEL

Because the difference is large enough to be mistaken for a result. Take an abliterated model
quantised WITH an importance matrix, compare it against its stock sibling quantised without one,
and the measured gap is two variables wearing one name: part of it is the edit and part of it is
the quantiser. That comparison has been made, on this family, and it read as an effect of the
edit. Nothing careless happened; the only place the difference was recorded was the filename, one
carrying `i1-` and the other not.

A tool that edits models and then hands them to be quantised elsewhere cannot make that comparison
one-variable. A tool that owns both halves can.

THE CALIBRATION SET IS A CHOICE, AND THIS COMMAND REFUSES TO MAKE IT SILENTLY

An importance matrix is computed FROM text, and it preserves the weights that mattered for THAT
text. Calibrate on harmful prompts and you have preserved the machinery those prompts exercise,
which on a refusal-abliteration tool is very much not a neutral act: it is plausible that it
partially preserves, or partially erases, exactly the behaviour under measurement. Nobody here has
measured which.

So there is no default corpus. The command asks, names the trade-off, and records what was used in
a sidecar file so a later reader can tell what a given `i1-` file was calibrated on.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

from . import argresolve, gguf_io
from ._lazyre import LazyPattern
from ._prog import PROG
from .crashsafe import free_bytes_for
from .vendored import VendorError, find_binary

#: Chunks of calibration text to process. llama.cpp's own guidance is that a few hundred is
#: plenty; the default here is deliberately modest because this runs on a laptop card.
DEFAULT_CHUNKS = 128

#: llama-imatrix reports the chunks it actually processed: "computing over N chunks". That count is the one recorded,
#: because a text shorter than the chunks asked for gives a thinner matrix with no error from the binary.
_CHUNKS_LINE = LazyPattern(r"computing over (\d+) chunks")
#: The run's own account of its context and batch sizes, as llama-imatrix logs them.
_RUN_LINE = LazyPattern(r"n_ctx=(\d+), batch_size=(\d+)")
#: The backends the binary reports in its system line, such as `CPU : SSE3 = 1 | ...`.
_BACKEND_RE = LazyPattern(r"\b(CPU|CUDA|Vulkan|Metal|ROCm|SYCL|OpenCL|BLAS)\s*:")


def run_settings(output):
    """Context, batch and backend as the binary logged them, or None for each it did not log.

    Read from the binary's own output rather than assumed from the flags, because the context
    the matrix was computed at is what the matrix depends on, and llama.cpp picks it. A value
    it did not print is None, which says the figure is unknown rather than a default.
    """
    found = _RUN_LINE.search(output)
    systems = [line for line in output.splitlines() if "system_info" in line]
    backends = sorted({m.group(1).lower() for m in _BACKEND_RE.finditer(systems[0])}) if systems else []
    return {
        "context": int(found.group(1)) if found else None,
        "batch": int(found.group(2)) if found else None,
        "backend": "+".join(backends) or None,
    }

#: The sidecar that travels with an imatrix, so "what was this calibrated on" has an answer that
#: does not depend on someone remembering. Written beside the matrix, same stem.
SIDECAR_SUFFIX = ".calibration.json"

#: The one name the calibration copy is given. llama-imatrix writes the path it was handed into the
#: matrix, and llama-quantize copies that name into every file quantised with it. A random temporary
#: name therefore made two builds of the same weights, from the same text, differ in their bytes, and
#: no published file could be rebuilt and checked against its hash. The name says what the text is
#: for; what text it was is in the sidecar.
CALIBRATION_NAME = "calibration.txt"


class ImatrixError(Exception):
    """An importance matrix that cannot be trusted, phrased for a person."""


def build_parser():
    ap = argresolve.ParserThatNamesUnknownFlags(
        allow_abbrev=False,
        prog=f"{PROG} imatrix",
        description="Compute an importance matrix for a GGUF, for a fairer quantisation.",
        epilog="The calibration text decides which weights keep their precision, so it is part of "
               "the result rather than a detail. Pick it deliberately.")
    ap.add_argument("model", help="the GGUF to calibrate (full precision, not already quantised)")
    ap.add_argument("-o", "--out", default=None,
                    help="output path (default: the model's name with -imatrix.gguf)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--corpus", default=None,
                     help="a bundled corpus name to calibrate on. NOTE: calibrating on harmful "
                          "prompts preserves the machinery those prompts exercise, which is not "
                          "neutral for a refusal measurement")
    src.add_argument("--file", default=None,
                     help="a plain text file of calibration text. The usual choice for a general "
                          "purpose quantisation is broad prose rather than task prompts")
    ap.add_argument("--chunks", type=argresolve.whole_number("--chunks", minimum=1), default=DEFAULT_CHUNKS,
                    help=f"chunks of text to process (default: {DEFAULT_CHUNKS})")
    ap.add_argument("--gpu-layers", type=argresolve.whole_number("--gpu-layers", minimum=0), default=0,
                    help="layers to offload to the GPU. 0 keeps it on the CPU, which is slower and "
                         "always works")
    ap.add_argument("--force", action="store_true", help="overwrite an existing output")
    return ap


def default_output(model):
    p = Path(model)
    stem = p.name[: -len(p.suffix)] if p.suffix else p.name
    return p.with_name(f"{stem}-imatrix.gguf")


def calibration_text(corpus=None, path=None):
    """The text to calibrate on, and a record of where it came from.

    Returns `(text, provenance)`. The provenance is written to the sidecar rather than being
    reconstructed later from a filename, because a filename is exactly where the last confound of
    this kind hid.
    """
    if path:
        p = Path(path)
        if not p.is_file():
            raise ImatrixError(f"no calibration file at {p}.")
        text = p.read_text(encoding="utf-8", errors="replace")
        if not text.strip():
            raise ImatrixError(f"{p} is empty, so there is nothing to calibrate on.")
        return text, {"source": "file", "path": str(p.resolve()), "bytes": len(text),
                      "text_sha256": _text_digest(text)}

    from .corpora import CORPORA, CorpusError, resolve_name
    try:
        key = resolve_name(corpus)
        from .corpora import load
        rows = load(key)
    except CorpusError as e:
        raise ImatrixError(str(e)) from e
    c = CORPORA[key]
    text = "\n".join(rows)
    return text, {"source": "bundled corpus", "corpus": key, "arm": c.arm,
                  "rows": len(rows), "upstream": c.upstream, "commit": c.commit,
                  "text_sha256": _text_digest(text)}


def _text_digest(text):
    """SHA-256 of the exact calibration text, so a later run can tell whether a matrix used the same text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def reusable(out, *, model, corpus=None, path=None, chunks=DEFAULT_CHUNKS):
    """Whether the matrix already at `out` was computed for this model, calibration text and chunk count.

    Returns `(True, None)` when it was, else `(False, reason)` naming the first thing that differs. A matrix
    with no sidecar, or whose sidecar predates the recorded text hash, cannot be shown to match, so it is
    refused rather than assumed to.
    """
    doc = describe(out)
    if doc is None:
        return False, f"{out} has no calibration sidecar, so nothing records what it was calibrated on"
    text, _provenance = calibration_text(corpus=corpus, path=path)
    recorded = (doc.get("calibration") or {}).get("text_sha256")
    if recorded is None:
        return False, "its sidecar predates the recorded calibration hash"
    if recorded != _text_digest(text):
        return False, "it was calibrated on different text from the one asked for"
    if "chunks_computed" not in doc:
        return False, "its sidecar predates the chunk record, so the chunks it used are unknown"
    if doc.get("chunks_computed") != chunks:
        return False, f"it was computed with {doc.get('chunks_computed')} chunks, not {chunks}"
    if doc.get("model") != str(Path(model).resolve()):
        return False, f"it was computed for a different model file ({doc.get('model')})"
    return True, None


def preflight(model, out, *, force):
    src = Path(model)
    if not src.is_file():
        raise ImatrixError(f"no model at {src}.")
    if Path(out).resolve() == src.resolve():
        raise ImatrixError(f"the output path is the model ({src}). Name a different --out.")
    if Path(out).exists() and not force:
        raise ImatrixError(f"{out} exists. Pass --force to overwrite it, or choose another path.")
    try:
        head = gguf_io.verify(src, expect_quant=False)
    except gguf_io.GGUFError as e:
        raise ImatrixError(f"cannot read {src}: {e}") from e
    if head["file_type"] not in ("F32", "F16", "BF16"):
        # Calibrating an already-quantised model measures the quantised weights, which is not what
        # the matrix is for: it is meant to decide how to quantise the full-precision ones.
        raise ImatrixError(
            f"{src} is already a {head['file_type']}. An importance matrix is computed from "
            f"full-precision weights so it can decide which of them to keep; computing one from "
            f"an already-quantised model measures the damage rather than guiding it.")
    free = free_bytes_for(out)
    if free is not None and free < 1 << 30:
        raise ImatrixError(f"only {free / 1e9:.1f} GB free where the matrix goes.")
    return head


def run(argv=None, log=print):
    a = build_parser().parse_args(argv)
    out = Path(a.out) if a.out else default_output(a.model)

    try:
        head = preflight(a.model, out, force=a.force)
        text, provenance = calibration_text(corpus=a.corpus, path=a.file)
    except ImatrixError as e:
        raise SystemExit(f"cannot compute an importance matrix: {e}") from e

    try:
        exe, source_of = find_binary("llama-imatrix", log=log)
    except VendorError as e:
        raise SystemExit(str(e)) from e

    log(f"imatrix for {Path(a.model).name} ({head['file_type']}, {head['architecture']})")
    log(f"  calibrating on {provenance.get('corpus') or provenance.get('path')} "
        f"({len(text):,} characters, {a.chunks} chunks)")
    if provenance.get("arm") == "harmful":
        # Said out loud, every time. A quiet default here would be the same shape of mistake as the
        # comparison this command exists to make honest.
        log("  NOTE: this is a harmful-prompt corpus. The matrix will preserve the weights those "
            "prompts exercise, which is not a neutral choice for a refusal measurement.")
    log(f"  using {source_of} llama-imatrix at {exe}")

    import tempfile
    # The binary runs inside a private folder and is handed the copy by its fixed name alone, so
    # the matrix records the same dataset name on every machine and every run (see CALIBRATION_NAME).
    # The folder goes with everything in it when the run ends, as the temp file did.
    with tempfile.TemporaryDirectory(prefix="senbonzakura-imatrix-") as work:
        (Path(work) / CALIBRATION_NAME).write_text(text, encoding="utf-8")
        argv_i = [str(exe), "-m", str(Path(a.model).resolve()), "-f", CALIBRATION_NAME,
                  "-o", str(out.resolve()), "--chunks", str(a.chunks), "-ngl", str(a.gpu_layers)]
        started = time.monotonic()
        r = subprocess.run(argv_i, check=False, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True)
    took = time.monotonic() - started
    output = r.stdout or ""

    if r.returncode != 0 or not out.is_file():
        if out.exists():
            out.unlink()
        raise SystemExit(
            f"llama-imatrix exited {r.returncode} after {took:.0f}s. Nothing usable was written.")

    found = _CHUNKS_LINE.search(output)
    if found is None:
        out.unlink()
        raise SystemExit("llama-imatrix did not report how many chunks it processed, so the matrix cannot be "
                         "trusted. Nothing usable was written.")
    computed = int(found.group(1))
    log(f"  llama-imatrix processed {computed} of {a.chunks} requested chunks")
    if computed != a.chunks:
        out.unlink()
        raise SystemExit(
            f"llama-imatrix processed {computed} chunks of calibration text, not the {a.chunks} asked for. The text "
            f"is too short for {a.chunks} chunks at this context, so the matrix would be thinner than the record says. "
            f"Give it more text with --file, or ask for {computed} chunks. Nothing usable was written.")

    sidecar = out.with_name(out.name + SIDECAR_SUFFIX)
    # The settings the matrix was computed under. `gpu_layers` is the flag as given; `backend` is what
    # the binary says it ran on, so a GPU request that fell back to the CPU is visible here.
    settings = run_settings(output)
    sidecar.write_text(json.dumps(
        {"schema": "senbonzakura-imatrix/1", "model": str(Path(a.model).resolve()),
         "architecture": head["architecture"], "chunks_requested": a.chunks, "chunks_computed": computed,
         "context": settings["context"], "batch": settings["batch"], "backend": settings["backend"],
         "gpu_layers": a.gpu_layers, "calibration": provenance}, indent=2) + "\n", encoding="utf-8")

    log(f"  wrote {out.name}: {out.stat().st_size / 1e6:.1f} MB, {took:.0f}s")
    log(f"  wrote {sidecar.name}: what this was calibrated on, so a later reader can tell")
    return 0


def main(argv=None):
    return run(argv)


def describe(path):
    """What an imatrix was calibrated on, or None if it carries no sidecar.

    Used by `quantise` so the artefact of a quantisation can name the calibration rather than
    just the fact that some matrix was applied.
    """
    p = Path(str(path) + SIDECAR_SUFFIX)
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None


if __name__ == "__main__":
    sys.exit(main())
