# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The engine's source headers name the licence the engine is released under.

The licence changed from the old copyleft terms to PolyForm-Noncommercial-1.0.0 for everything built
from here on, and no gate read the SPDX line, so a file could keep announcing the old terms for
as long as nobody looked. This test is that gate.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

OLD = "AGPL-3.0-or-later"
NEW = "PolyForm-Noncommercial-1.0.0"
HEAD_LINES = 12
SKIP_DIRS = frozenset({"vendor", "node_modules", "target", "build", ".git", "__pycache__", ".venv", "venv"})
OLD_LINE = re.compile(r"^(#|//) SPDX-License-Identifier: " + re.escape(OLD) + r"$")


def _sources():
    for path in sorted(REPO.rglob("*")):
        if path.is_file() and not path.is_symlink() and not (SKIP_DIRS & set(path.relative_to(REPO).parts)):
            yield path


def test_no_engine_source_header_names_the_old_licence():
    offenders = []
    for path in _sources():
        try:
            head = path.read_bytes().decode("utf-8").splitlines()[:HEAD_LINES]
        except UnicodeDecodeError:
            continue
        if any(OLD_LINE.match(line) for line in head):
            offenders.append(str(path.relative_to(REPO)))
    assert not offenders, f"these headers still name {OLD}: {offenders}"


def test_the_build_stamp_names_the_current_licence():
    stamp = (REPO / "setup.py").read_text(encoding="utf-8")
    assert f"# SPDX-License-Identifier: {NEW}\\n" in stamp
    assert f"# SPDX-License-Identifier: {OLD}\\n" not in stamp
    assert "PolyForm Noncommercial License 1.0.0" in (REPO / "LICENSE").read_text(encoding="utf-8")


def test_the_scan_crate_declares_the_current_licence():
    cargo = (REPO / "rust" / "crates" / "sz-scan" / "Cargo.toml").read_text(encoding="utf-8")
    assert f'license = "{NEW}"' in cargo
