# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Regular expressions compiled on first use rather than when their module is imported.

Some of our modules compile a pattern at module top, and the commands that never use that pattern
still pay for the compile on every start. The cost is small per pattern, but it is paid by every
command that imports the module, including the ones that never touch a model. `LazyPattern` stands
in for the compiled object: the first method call or attribute read compiles it, and every later
call goes straight to the compiled pattern.

What a caller sees is the compiled pattern's own behaviour. `search`, `match`, `sub` and the rest are
reached through `__getattr__`, and `pattern` and `flags` read the same values `re.compile` would
give. What it does not do is pass as a compiled pattern to the `re` module functions, which accept
only a string or a compiled object; the call sites in this package use methods, so that never arises.
"""
import re


class LazyPattern:
    """A regular expression that compiles itself the first time it is used.

    A bad pattern is still a bad pattern: it raises `re.error` at first use, not at import, and the
    tests exercise every pattern this way, so a typo is caught by the suite rather than by a user.
    """

    __slots__ = ("_compiled", "_flags", "_source")

    def __init__(self, source, flags=0):
        self._source = source
        self._flags = flags
        self._compiled = None

    def _compile(self):
        if self._compiled is None:
            self._compiled = re.compile(self._source, self._flags)
        return self._compiled

    def __getattr__(self, name):
        return getattr(self._compile(), name)

    def __repr__(self):
        return f"LazyPattern({self._source!r}, flags={self._flags!r})"
