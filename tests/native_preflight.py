# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Refuse to run the suite against a stale compiled module, once, with the reason.

WHY THIS EXISTS

The compiled half, `senbonzakura._native`, is built from `rust/` and copied beside the Python.
When the Rust side gains a function and the copy is not rebuilt, the import still succeeds, the
old module simply lacks the new name, and the failure arrives far from its cause. On 2026-12-12 the
GPU machine imported a `_native.abi3.so` without `host_available_bytes`, and six tests in
`test_resources_memory.py` failed with an AttributeError that said nothing about a build. The
suite was right to fail and wrong to fail six times without a sentence that named the fix.

WHERE THE LIST OF NAMES COMES FROM

Nobody types the list. `required_symbols` reads the package's own source and collects every
`_native.<name>` attribute access and every `from ._native import <name>`. The code that needs a
name is the thing that declares it, so the list cannot fall behind the code the way a hand-kept
constant would. The check then asks the real module for each name. A name the code uses and the
module lacks is the exact fault this file exists to catch.

WHAT IT DOES NOT CATCH

A name fetched with `getattr(_native, variable)` is invisible to the scan, because the name is not
in the source. The package does not do that today. If it starts to, the scan misses that name and
the failure falls back to the old, late AttributeError.

Platform: the import is by module name, `senbonzakura._native`, so Python finds `.so` on Linux and
macOS and `.pyd` on Windows without this file knowing which. Nothing here depends on a file name.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from types import ModuleType

#: Shown verbatim in the refusal. Run from the repository root, which is where the suite is run
#: from, so the paths are the ones a person can paste.
REBUILD_COMMAND = (
    "cd open/rust && cargo build --release --offline --locked "
    "&& cp target/release/lib_native.so ../src/senbonzakura/_native.abi3.so"
)

MODULE = "senbonzakura._native"


class NativeModuleError(Exception):
    """The compiled module cannot be used; the message is the plain-language refusal."""


def _package_dir() -> Path:
    import senbonzakura

    return Path(senbonzakura.__file__).resolve().parent


def required_symbols(package_dir: Path) -> tuple[str, ...]:
    """Every name the package reads from the compiled module, sorted and without duplicates.

    Only files that mention `_native` are parsed, so the scan costs a text search across the
    package and a parse of the handful of files that need one. A file that does not parse is an
    error, not a skipped file: a silently unparsed module would hide the names it uses.
    """
    names: set[str] = set()
    for path in sorted(Path(package_dir).glob("*.py")):
        source = path.read_text(encoding="utf-8")
        if "_native" not in source:
            continue
        for node in ast.walk(ast.parse(source, filename=str(path))):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "_native":
                names.add(node.attr)
            elif isinstance(node, ast.ImportFrom) and node.module == "_native":
                names.update(alias.name for alias in node.names)
    return tuple(sorted(names))


def _refusal(reason: str, missing: Iterable[str] = ()) -> str:
    lines = [
        f"{MODULE} cannot be used: {reason}.",
        "The compiled module is stale or was never built for this checkout.",
    ]
    missing = list(missing)
    if missing:
        lines.append(f"It lacks: {', '.join(missing)}.")
    lines += [
        "Rebuild it from the repository root:",
        f"  {REBUILD_COMMAND}",
        "On Windows, copy the library cargo produced into src/senbonzakura/ as _native.pyd instead.",
    ]
    return "\n".join(lines)


def check_native_module(
    *,
    importer: Callable[[str], ModuleType] = importlib.import_module,
    symbols: Iterable[str] | None = None,
    package_dir: Path | None = None,
) -> ModuleType:
    """Import the compiled module and confirm every name the package reads is present.

    Returns the module on success. Raises NativeModuleError with the rebuild command when the
    import fails or a name is missing. The parameters exist so tests can drive both failures with
    a fake module; the suite calls it with none of them.
    """
    try:
        module = importer(MODULE)
    except ImportError as exc:
        raise NativeModuleError(_refusal(f"it would not import ({exc})")) from exc
    if symbols is not None:
        wanted = tuple(symbols)
    else:
        wanted = required_symbols(package_dir if package_dir is not None else _package_dir())
    missing = [name for name in wanted if not hasattr(module, name)]
    if missing:
        raise NativeModuleError(_refusal("the module is out of date", missing))
    return module
