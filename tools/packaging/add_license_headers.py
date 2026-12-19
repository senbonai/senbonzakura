#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Put the licence and copyright on every source file, once, idempotently.

WHY IT MATTERS MORE THAN IT LOOKS

AGPL section 5 asks a modified work to carry appropriate legal notices, and a project whose only
copyright line is in `LICENSE` has asserted nothing about the files themselves. Files travel: they
get vendored, pasted into issues, and lifted into other projects, and a file with no header is a
file whose licence a downstream reader has to guess. The guess is usually "permissive".

WHAT IT WRITES, AND WHERE

Two lines at the very top, above the module docstring, matching the twelve modules that already
carry the SPDX line:

    # SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
    # Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>

A shebang stays first, because a `#!` on line two is not a shebang. `from __future__` imports are
untouched: they must precede code, and comments are not code.

WHAT IT WILL NOT TOUCH

Vendored third-party source, which carries somebody else's copyright and where adding ours would
be a false claim. That exclusion is the reason this is a script rather than a `sed`.

    python tools/packaging/add_license_headers.py --check    # exit 1 if any file is missing a header
    python tools/packaging/add_license_headers.py            # add them

RELICENSING

`--relicense` swaps the SPDX identifier on the header line of every source file under `--root`
from `RELICENSE_FROM` to `RELICENSE_TO`. Only the first twelve lines are looked at, and only a
line that is exactly `# SPDX-License-Identifier: <old id>` or `// SPDX-License-Identifier: <old id>`
is changed. Every file is read and checked before anything is written: a file the tool cannot
read, cannot decode as UTF-8, or carries the old id twice in its header stops the whole run with
nothing written. Each write is atomic, so an interrupted run leaves whole files behind, and a
second run finds nothing left to change.

    python tools/packaging/add_license_headers.py --relicense --dry-run --root open
    python tools/packaging/add_license_headers.py --relicense --root open
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import io
import os
import pathlib
import re
import stat
import sys
import tempfile

#: PEP 263: an encoding declaration is only honoured on line 1 or line 2.
_ENCODING_RE = re.compile(r"^[ \t\f]*#.*?coding[:=][ \t]*([-_.a-zA-Z0-9]+)")

SPDX = "# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0"
COPYRIGHT = "# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>"

#: Ours to licence. Everything under `vendor/` is somebody else's and is deliberately absent.
#: `checker/src` joined this on 2026-09-28 and its absence was a real gap rather than an oversight
#: of scope. `senbonzakura-check` is a second distribution on PyPI whose pitch is 44 KB with no
#: dependencies, so being lifted wholesale into somebody else's tree is the likely outcome rather
#: than a hypothetical, and a file with no header is a file whose licence that reader has to guess.
#: It was outside this tool AND outside the lint paths, so nothing enforced its headers at all. They
#: were all present when this was added; that was luck, and now it is checked.
ROOTS = ("src/senbonzakura", "tools", "tests", "head-to-head", "checker/src")
SKIP = ("/vendor/", "egg-info", "__pycache__", "/node_modules/")


def targets(root):
    for path in sorted(pathlib.Path(root).rglob("*.py")):
        if not any(s in str(path) for s in SKIP):
            yield path


def needs_header(text):
    head = text.splitlines()[:5]
    return not any(line.startswith("# SPDX-License-Identifier") for line in head), \
        not any(line.startswith("# Copyright") for line in head)


def apply(path, *, check=False):
    """Return True when the file was (or would be) changed."""
    text = path.read_text(encoding="utf-8")
    want_spdx, want_copyright = needs_header(text)
    if not (want_spdx or want_copyright):
        return False
    if check:
        return True

    lines = text.splitlines(keepends=True)
    # A shebang must stay on line 1 or it stops being a shebang, and an encoding declaration
    # must stay on line 1 or 2 or Python ignores it silently. Inserting between the two pushed
    # the declaration to line 3 and quietly disabled it; nothing in this repository carries one
    # today, so this was latent rather than live, and a latent corruption in a tool that rewrites
    # every file in the tree is worth closing anyway.
    at = 0
    for i, line in enumerate(lines[:2]):
        if i == 0 and line.startswith("#!"):
            at = 1
        elif _ENCODING_RE.match(line):
            at = i + 1

    # Insert each line at the right place rather than blindly at the top. The first version put
    # the copyright ABOVE an existing SPDX line, inverting the conventional order in the twelve
    # files that already had one: SPDX first, then copyright.
    if want_spdx:
        lines.insert(at, SPDX + "\n")
        at += 1
    else:
        # Land the copyright immediately after the SPDX line that is already there.
        for i, line in enumerate(lines[:5]):
            if line.startswith("# SPDX-License-Identifier"):
                at = i + 1
                break
    if want_copyright:
        lines.insert(at, COPYRIGHT + "\n")
    path.write_text("".join(lines), encoding="utf-8")
    return True


RELICENSE_FROM = "AGPL-3.0-or-later"
RELICENSE_TO = "PolyForm-Noncommercial-1.0.0"
RELICENSE_EXTENSIONS = (".py", ".rs", ".sh", ".toml")
#: Third-party or generated trees. Only names of directories below the root are matched.
RELICENSE_SKIP_DIRS = frozenset({"vendor", "node_modules", "target", "build"})
RELICENSE_HEADER_LINES = 12
_RELICENSE_LINE_RE = re.compile(r"(?:#|//) SPDX-License-Identifier: " + re.escape(RELICENSE_FROM) + r"\Z")


class RelicenseError(Exception):
    """A file that the relicense run will not touch. Carries the plain reason for the operator."""


@dataclasses.dataclass
class RelicenseReport:
    changed: list[pathlib.Path] = dataclasses.field(default_factory=list)
    unchanged: int = 0
    refused: list[tuple[pathlib.Path, str]] = dataclasses.field(default_factory=list)
    near_misses: list[pathlib.Path] = dataclasses.field(default_factory=list)
    links_skipped: list[pathlib.Path] = dataclasses.field(default_factory=list)


def _split_keep(text):
    # newline="" keeps \r\n intact and splits on \r, \n and \r\n only, so line numbers match an editor.
    return io.StringIO(text, newline="").readlines()


def relicense_candidates(root, report):
    """Yield every in-scope file under root. Symlinks are recorded and never followed."""
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        base = pathlib.Path(dirpath)
        kept = []
        for name in sorted(dirnames):
            if (base / name).is_symlink():
                report.links_skipped.append(base / name)
            elif name not in RELICENSE_SKIP_DIRS:
                kept.append(name)
        dirnames[:] = kept
        for name in sorted(filenames):
            path = base / name
            if path.suffix not in RELICENSE_EXTENSIONS:
                continue
            if path.is_symlink():
                report.links_skipped.append(path)
                continue
            yield path


def relicense_text(text):
    """Return the header-swapped text, or None when the header has no old id.

    Raises RelicenseError when the old id appears twice in the header.
    """
    lines = _split_keep(text)
    hits = [i for i, line in enumerate(lines[:RELICENSE_HEADER_LINES]) if _RELICENSE_LINE_RE.match(line.rstrip("\r\n"))]
    if len(hits) > 1:
        where = ", ".join(str(i + 1) for i in hits)
        raise RelicenseError(
            f"the id {RELICENSE_FROM} appears on header lines {where}; refusing to guess which to change"
        )
    if not hits:
        return None
    i = hits[0]
    lines[i] = lines[i].replace(RELICENSE_FROM, RELICENSE_TO, 1)
    return "".join(lines)


def _mentions_old_id_in_header(text):
    head = _split_keep(text)[:RELICENSE_HEADER_LINES]
    return any(RELICENSE_FROM in line for line in head)


def _atomic_write(path, text):
    """Write text to path through a temp file in the same folder, then rename over it."""
    mode = stat.S_IMODE(path.stat().st_mode)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".relicense-tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        # The temp file is ours alone; if the failure happened before it was created, there is nothing to remove.
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise


def relicense(root, *, dry_run=False):
    """Plan the swap for every file under root, then write only if nothing was refused."""
    report = RelicenseReport()
    planned = []
    for path in relicense_candidates(root, report):
        try:
            text = path.read_bytes().decode("utf-8")
        except OSError as exc:
            report.refused.append((path, f"cannot read the file: {exc.strerror or exc}"))
            continue
        except UnicodeDecodeError as exc:
            report.refused.append((path, f"not valid UTF-8 (byte {exc.start}); the header cannot be read"))
            continue
        try:
            new = relicense_text(text)
        except RelicenseError as exc:
            report.refused.append((path, str(exc)))
            continue
        if new is None:
            if _mentions_old_id_in_header(text):
                report.near_misses.append(path)
            else:
                report.unchanged += 1
            continue
        planned.append((path, new))
    report.changed = [path for path, _ in planned]
    if report.refused or dry_run:
        return report
    for path, new in planned:
        _atomic_write(path, new)
    return report


def _relicense_main(a):
    root = pathlib.Path(a.root)
    if not root.is_dir():
        print(f"relicense: {root} is not a folder; nothing was read", file=sys.stderr)
        return 1
    report = relicense(root, dry_run=a.dry_run)
    for path in report.links_skipped:
        print(f"skipped symlink (not followed): {path}", file=sys.stderr)
    for path in report.near_misses:
        print(f"left alone, old id is in the first {RELICENSE_HEADER_LINES} lines "
              f"but not as an exact header line: {path}", file=sys.stderr)
    if report.refused:
        for path, reason in report.refused:
            print(f"refused {path}: {reason}", file=sys.stderr)
        print(f"relicense: refused {len(report.refused)} file(s); nothing was written", file=sys.stderr)
        return 1
    verb = "would change" if a.dry_run else "changed"
    if a.dry_run:
        for path in report.changed:
            print(f"would change {path}")
    print(f"relicense: {verb} {len(report.changed)}, unchanged {report.unchanged}, "
          f"left alone {len(report.near_misses)}, symlinks skipped {len(report.links_skipped)}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true",
                    help="report what is missing and change nothing; exit 1 if any file is")
    ap.add_argument("--relicense", action="store_true",
                    help=f"swap the SPDX id {RELICENSE_FROM} for {RELICENSE_TO} in file headers")
    ap.add_argument("--dry-run", action="store_true",
                    help="with --relicense: print what would change and write nothing")
    ap.add_argument("--root", default=".",
                    help="with --relicense: the folder to walk (default: the current folder)")
    a = ap.parse_args(argv)
    if a.relicense and a.check:
        ap.error("--relicense and --check cannot be combined")
    if not a.relicense and (a.dry_run or a.root != "."):
        ap.error("--dry-run and --root only apply with --relicense")
    if a.relicense:
        return _relicense_main(a)

    found = [p for root in ROOTS if pathlib.Path(root).is_dir() for p in targets(root)]
    if not found:
        print("no source files found; run this from the repository root", file=sys.stderr)
        return 1

    changed = [p for p in found if apply(p, check=a.check)]
    if a.check:
        if changed:
            print(f"{len(changed)} of {len(found)} file(s) have no licence header:",
                  file=sys.stderr)
            for p in changed:
                print(f"  {p}", file=sys.stderr)
            return 1
        print(f"licence headers: {len(found)} file(s), all present")
        return 0
    print(f"licence headers: added to {len(changed)} of {len(found)} file(s)")
    return 0


if __name__ == "__main__":   # pragma: no cover
    sys.exit(main())
