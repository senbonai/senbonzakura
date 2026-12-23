# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Put llama.cpp's own `gguf-py`, vendored at the pinned tag, ahead of the PyPI `gguf` package.

WHY THIS EXISTS

Unpacking a GGUF reads quant types and tensor names that llama.cpp's own `gguf-py` knows the day they land, and the PyPI
package of that name doesn't (it shares a version number with llama.cpp's and differs in contents, so no version
constraint can tell them apart; `convert.py` has the measured case). Before this module a GGUF of a newer design or a
newer quant type was refused with "update gguf", though nobody could act on that. The decision is to ship
llama.cpp's gguf-py pinned by commit and checksum, from a release at least 7 days old, and this is where it is used.

HOW IT IS PINNED

`vendor/pins.json` (`llama_conversion`) names the tag, its commit and the archive and content checksums, and
`tools/packaging/vendor_llama.py` fetches and verifies `gguf-py/gguf/` into `vendor/src/gguf-py/`, which the wheel
ships. The PyPI package stays a declared dependency as the fallback for a checkout that hasn't
fetched the vendored tree.

WHAT `activate` DOES

It puts `vendor/src/gguf-py` first on `sys.path` and imports `gguf` from there. If a `gguf` from somewhere else was
imported already it is dropped from `sys.modules` first, so the next import is the vendored one. Call it before
the first `import gguf` of a program (the unpack child does), and every later import in that process gets the
pinned code.
It returns where `gguf` came from, `"vendored"` or `"installed"`, so a caller can say so in a refusal.
"""

from __future__ import annotations

import sys
from pathlib import Path

from . import vendored

#: The folder that holds the `gguf` package, once `tools/packaging/vendor_llama.py` has fetched it.
GGUF_PY = "gguf-py"


def vendored_path():
    """The vendored `gguf-py` folder, or None when this checkout hasn't fetched it."""
    path = Path(vendored.VENDOR_SRC) / GGUF_PY
    return path if (path / "gguf" / "__init__.py").is_file() else None


def _is_under(module, folder):
    where = getattr(module, "__file__", None)
    if not where:
        return False
    try:
        Path(where).resolve().relative_to(Path(folder).resolve())
    except ValueError:
        return False
    return True


def activate():
    """Make `import gguf` read the vendored gguf-py. Returns `"vendored"`, or `"installed"` when none is vendored."""
    folder = vendored_path()
    if folder is None:
        return "installed"
    loaded = sys.modules.get("gguf")
    if loaded is not None and _is_under(loaded, folder):
        return "vendored"
    if loaded is not None:
        for name in [n for n in sys.modules if n == "gguf" or n.startswith("gguf.")]:
            del sys.modules[name]
    text = str(folder)
    if text in sys.path:
        sys.path.remove(text)
    sys.path.insert(0, text)
    import gguf

    if not _is_under(gguf, folder):
        raise ImportError(
            f"the vendored gguf-py at {folder} was put first on the path, but `import gguf` still found {gguf.__file__}"
        )
    return "vendored"


def source():
    """Where the `gguf` this process uses came from: `"vendored"`, `"installed"`, or `"not imported"`."""
    loaded = sys.modules.get("gguf")
    folder = vendored_path()
    if loaded is None:
        return "not imported"
    return "vendored" if folder is not None and _is_under(loaded, folder) else "installed"
