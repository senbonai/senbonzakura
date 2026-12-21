#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Does a fresh build from the pinned upstream sources reproduce the pinned corpora payload?

WHY IT EXISTS

The packed corpora are not in this repository (the desktop app carries a packed copy), so what is
committed is the pins: each source's sha256 and the payload's. This goes back to the sources: it
fetches each pinned upstream file, verifies its sha256 against the pin, rebuilds the prompts and
the payload, and compares the payload with its pin. When a packed blob is present in the folder the
engine reads (one `senbonzakura corpora` built, or the app's copy supplied through
SENBONZAKURA_DATA_DIR), the fresh pack is compared with it byte for byte as well. A registry that
drifted from its sources, or a blob that a person edited, fails here.

HOW IT STAYS SAFE

  * Each source is verified against its pinned sha256 and length BEFORE anything reads it. A
    mismatch, a missing pin or a missing source fails the whole run. Nothing is partly used.
  * Network goes only to `https://raw.githubusercontent.com`. A redirect to any other host is
    refused, so the pins are the only addresses this ever contacts.
  * Each request has a timeout, and each source has a size cap well above the largest pinned file.
  * No credential is read or sent. The sources are public files at pinned commits.
  * Nothing is written to disk. Sources live in memory for the run, so there is no cache to clean.
  * Every failure is one plain line and a non-zero exit. An unavailable source is a failure, never a
    pass, so the check cannot go green on a network it could not reach.

FLAGS

    python tools/ci/check_corpora_rederive.py                 # fetch the pinned sources
    python tools/ci/check_corpora_rederive.py --sources DIR   # use copies already downloaded to DIR
                                                              # (named <commit12>-<file>, as the builder
                                                              # caches them); no network at all
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from senbonzakura import bundled, corpora, corporabuild  # noqa: E402

PINNED_HOST = "raw.githubusercontent.com"
TIMEOUT_S = 30.0
#: The largest pinned source is about 199 KB. Ten times that still fits, and a file past it is not the
#: one the pin describes, whatever its hash is.
MAX_SOURCE_BYTES = 2 * 1024 * 1024
REBUILD = "python tools/packaging/build_corpora.py"


class SourceError(Exception):
    """A source that cannot be used, said in a form a person can act on."""


class _PinnedHostsOnly(urllib.request.HTTPRedirectHandler):
    """Refuses a redirect that leaves the pinned host, so the pins are the only addresses contacted."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        host = urllib.parse.urlsplit(newurl).hostname
        if host != PINNED_HOST:
            raise SourceError(f"{req.full_url} redirected to {host}, which is not a pinned source host")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = urllib.request.build_opener(_PinnedHostsOnly)


def source_url(corpus):
    return f"https://{PINNED_HOST}/{corpus.upstream}/{corpus.commit}/{corpus.path}"


def fetch(url, *, timeout=TIMEOUT_S, max_bytes=MAX_SOURCE_BYTES, opener=None):
    """The bytes at one pinned URL, bounded in time and in size. Never reads past the cap."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "https" or parts.hostname != PINNED_HOST:
        raise SourceError(f"refusing to fetch {url}: the only source host is https://{PINNED_HOST}")
    open_url = (opener or _OPENER.open)
    try:
        with open_url(url, timeout=timeout) as response:
            data = response.read(max_bytes + 1)
    except (urllib.error.URLError, OSError) as e:
        raise SourceError(f"could not fetch {url}: {e}") from e
    if len(data) > max_bytes:
        raise SourceError(f"{url} is larger than {max_bytes} bytes, so it is not the file its pin describes")
    return data


def verify(data, key, files):
    """Refuses bytes that do not match the pin for their source. Called before any use of them."""
    pin = files.get(key)
    if not isinstance(pin, dict) or not isinstance(pin.get("sha256"), str):
        raise SourceError(f"{key} has no pinned sha256, so its contents cannot be trusted. "
                          f"Run {REBUILD} to record it.")
    digest = hashlib.sha256(data).hexdigest()
    if digest != pin["sha256"] or len(data) != pin.get("bytes"):
        raise SourceError(f"{key}: sha256 is {digest} ({len(data)} bytes) and the pin records "
                          f"{pin['sha256']} ({pin.get('bytes')} bytes). A file at a pinned commit "
                          f"cannot change, so investigate before touching the pin.")
    return data


def load_source(corpus, files, *, sources_dir=None, timeout=TIMEOUT_S, max_bytes=MAX_SOURCE_BYTES,
                opener=None):
    """One verified source, from a local folder when one is given, otherwise from its pinned URL."""
    key = corporabuild.source_key(corpus)
    if sources_dir is None:
        data = fetch(source_url(corpus), timeout=timeout, max_bytes=max_bytes, opener=opener)
    else:
        local = Path(sources_dir) / f"{corpus.commit[:12]}-{Path(corpus.path).name}"
        try:
            with local.open("rb") as f:
                data = f.read(max_bytes + 1)
        except OSError as e:
            raise SourceError(f"{key}: could not read {local}: {e}") from e
        if len(data) > max_bytes:
            raise SourceError(f"{local} is larger than {max_bytes} bytes, so it is not the pinned file")
    return verify(data, key, files)


def rederive(files, *, sources_dir=None, timeout=TIMEOUT_S, max_bytes=MAX_SOURCE_BYTES, opener=None):
    """The payload bytes a fresh build produces from the pinned sources, using the builder's own code."""
    sources = {}
    for _key, corpus in sorted(corpora.CORPORA.items()):
        skey = corporabuild.source_key(corpus)
        if skey not in sources:
            sources[skey] = load_source(corpus, files, sources_dir=sources_dir, timeout=timeout,
                                        max_bytes=max_bytes, opener=opener)
    payload = {}
    for key in sorted(corpora.CORPORA):
        corpus = corpora.CORPORA[key]
        prompts = corpora.extract(sources[corporabuild.source_key(corpus)], corpus)
        corpora.check_count(corpus, prompts)
        payload[key] = prompts
    return corporabuild.assemble(payload)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def problems(pins_doc, blob=None, *, sources_dir=None, timeout=TIMEOUT_S, max_bytes=MAX_SOURCE_BYTES,
             opener=None):
    """Every reason a fresh build fails to reproduce the pinned payload, and `blob` when one is given.

    Empty means it reproduces. `blob=None` compares the payload with its pin alone; a `blob` path
    that cannot be read is a reason, never a pass.
    """
    files = pins_doc.get("files") or {}
    try:
        raw = rederive(files, sources_dir=sources_dir, timeout=timeout, max_bytes=max_bytes,
                       opener=opener)
    except (SourceError, corpora.CorpusError) as e:
        return [str(e)]
    reasons = []
    recorded = pins_doc.get("payload")
    if not isinstance(recorded, dict) or not isinstance(recorded.get("sha256"), str):
        reasons.append(f"the pins record no payload hash to compare against. Run {REBUILD}.")
    elif _sha(raw) != recorded["sha256"] or len(raw) != recorded.get("bytes"):
        reasons.append(f"a fresh build gives payload sha256 {_sha(raw)} ({len(raw)} bytes), but the pins "
                       f"record {recorded['sha256']}. The registry or the prompt filters changed without "
                       f"the pins being rebuilt, or the pins are stale.")
    if blob is None:
        return reasons
    try:
        committed = blob.read_bytes()
    except OSError as e:
        return [*reasons, f"the corpora blob at {blob} could not be read: {e}"]
    packed = bundled.pack(raw)
    if packed != committed:
        reasons.append(f"a fresh pack is {len(packed)} bytes with sha256 {_sha(packed)}, but the "
                       f"blob at {blob} is {len(committed)} bytes with sha256 {_sha(committed)}. The blob "
                       f"was not built from these sources with this code. Rebuild it with {REBUILD}.")
    return reasons


def build_parser():
    ap = argparse.ArgumentParser(prog="check_corpora_rederive",
                                 description="Re-derive the corpora from their pinned sources and compare.")
    ap.add_argument("--sources", type=Path, default=None,
                    help="a folder of already downloaded sources, named as the builder caches them; "
                         "no network is used")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    found = Path(bundled.data_path()).parent / corpora.CORPORA_BLOB
    blob = found if found.is_file() else None
    try:
        pins_doc = json.loads(corporabuild.PINS.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as e:
        print(f"check_corpora_rederive: the pins file could not be read: {e}", file=sys.stderr)
        return 1
    reasons = problems(pins_doc, blob, sources_dir=args.sources)
    if reasons:
        for reason in reasons:
            print(f"check_corpora_rederive: {reason}", file=sys.stderr)
        return 1
    if blob is None:
        print(f"check_corpora_rederive: a fresh build from the pinned sources reproduces the pinned payload; "
              f"there is no packed blob at {found} to compare as well")
    else:
        print(f"check_corpora_rederive: a fresh build from the pinned sources reproduces the pinned payload "
              f"and the blob at {blob} byte for byte")
    return 0


if __name__ == "__main__":
    sys.exit(main())
