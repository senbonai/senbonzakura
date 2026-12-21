#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Does the packed corpora blob hold the payload the pins say it does?

WHY IT EXISTS

`corpora.bin` is built by `senbonzakura corpora` and is not in this repository (the desktop app
carries a packed copy); its pins are. The source CSVs are pinned by hash, but a blob replaced by
hand, or packed from a different registry, would otherwise pass unnoticed. This unpacks the blob
in the folder the engine reads through the same `bundled.unpack` the loader uses, and compares
what comes out with the payload hash recorded at build time. CI runs it right after building.

WHAT IT CHECKS, IN ORDER

  1. The blob and the pins can be read at all.
  2. The pins record a payload hash. An older pins file without one fails here, on purpose:
     nothing then proves the blob came from a build.
  3. The blob unpacks (its integrity tag holds) and the payload hashes to the recorded value.
  4. The payload has the expected schema, exactly the registered corpora, and the row count each
     registry entry records, with every row a non-empty string.

Exit 0 when all four hold. Exit 1 otherwise, with one plain line per reason on stderr.

    python tools/ci/check_corpora_blob.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from senbonzakura import bundled, corpora  # noqa: E402  (imported after the sys.path insert above)

PINS = ROOT / "src" / "senbonzakura" / "vendor" / "corpora-pins.json"
SCHEMA = "senbonzakura-corpora/1"
REBUILD = "python tools/packaging/build_corpora.py"


def blob_path():
    """Where the loader finds the blob: beside the packed track, under its registered name."""
    return Path(bundled.data_path()).parent / corpora.CORPORA_BLOB


def problems(blob, pins):
    """Every reason the blob fails its pin, as plain sentences. An empty list means it passed."""
    try:
        raw = blob.read_bytes()
    except FileNotFoundError:
        return [f"the corpora blob is not at {blob}. Build it with {REBUILD}."]
    except OSError as e:
        return [f"the corpora blob at {blob} could not be read: {e}"]
    try:
        pin_doc = json.loads(pins.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return [f"the pins file is not at {pins}."]
    except (OSError, UnicodeDecodeError, ValueError) as e:
        return [f"the pins file at {pins} could not be read as JSON: {e}"]
    recorded = pin_doc.get("payload") if isinstance(pin_doc, dict) else None
    if not isinstance(recorded, dict) or not isinstance(recorded.get("sha256"), str):
        return [(f"{pins.name} records no payload hash, so nothing shows the blob came from a "
                 f"build. Run {REBUILD} and commit the pins with the blob.")]
    try:
        payload = bundled.unpack(raw)
    except ValueError as e:
        return [f"the corpora blob does not unpack: {e}"]
    digest = hashlib.sha256(payload).hexdigest()
    if digest != recorded["sha256"] or len(payload) != recorded.get("bytes"):
        return [(f"the blob unpacks to a payload with sha256 {digest} ({len(payload)} bytes), but "
                 f"the pins record {recorded['sha256']} ({recorded.get('bytes')} bytes). The blob "
                 f"and the pins are out of step: run {REBUILD} and commit both together.")]
    try:
        doc = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        return [f"the payload is not JSON: {e}"]
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        return [(f"the payload's schema is {doc.get('schema') if isinstance(doc, dict) else None!r}, "
                 f"not {SCHEMA!r}")]
    table = doc.get("corpora")
    if not isinstance(table, dict):
        return ["the payload has no corpora table"]
    reasons = []
    if set(table) != set(corpora.CORPORA):
        reasons.append(f"the payload holds {sorted(table)} but the registry expects "
                       f"{sorted(corpora.CORPORA)}")
    for key in sorted(set(table) & set(corpora.CORPORA)):
        rows = table[key]
        if not isinstance(rows, list):
            reasons.append(f"{key}: the rows are not a list")
            continue
        want = corpora.CORPORA[key].rows
        if len(rows) != want:
            reasons.append(f"{key}: {len(rows)} prompts, but the registry records {want}")
        bad = [i for i, row in enumerate(rows) if not isinstance(row, str) or not row.strip()]
        if bad:
            reasons.append(f"{key}: {len(bad)} row(s) are empty or not text, the first at "
                           f"index {bad[0]}")
    if not isinstance(doc.get("notices"), str) or not doc["notices"].strip():
        reasons.append("the payload carries no licence notices")
    return reasons


def main(argv=None):
    """`check_corpora_blob.py [BLOB [PINS]]`: the engine's blob and the committed pins when no paths are given."""
    argv = list(argv or [])
    blob = Path(argv[0]) if argv else blob_path()
    pins = Path(argv[1]) if len(argv) > 1 else PINS
    reasons = problems(blob, pins)
    if reasons:
        for reason in reasons:
            print(f"check_corpora_blob: {reason}", file=sys.stderr)
        return 1
    print(f"check_corpora_blob: {blob} matches its pinned payload and holds "
          f"{len(corpora.CORPORA)} corpora with their registered row counts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
