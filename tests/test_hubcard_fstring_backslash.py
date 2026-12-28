# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
r"""hubcard.py must not put a backslash inside the braces of an f-string.

Python 3.11, which the project still supports, rejects `f'{f("\\u2192")}'` with a SyntaxError, so the
module cannot be imported at all on that interpreter. Python 3.12 accepts it, which is why the defect
was invisible on every row that ran 3.12 or newer. This test checks the rule itself, on the syntax
tree, so it holds whichever interpreter runs it.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

HUBCARD = Path(__file__).resolve().parents[1] / "src" / "senbonzakura" / "hubcard.py"


def backslashed_fstring_expressions(source: str) -> list[tuple[int, str]]:
    """Return (line, expression text) for every f-string replacement field that contains a backslash."""
    found: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.JoinedStr):
            continue
        for part in node.values:
            if isinstance(part, ast.FormattedValue):
                text = ast.get_source_segment(source, part.value) or ""
                if "\\" in text:
                    found.append((part.lineno, text))
    return found


def test_hubcard_has_no_backslash_inside_an_fstring_brace():
    source = HUBCARD.read_text(encoding="utf-8")
    offending = backslashed_fstring_expressions(source)
    assert not offending, (
        f"hubcard.py has {len(offending)} f-string field(s) with a backslash inside the braces, "
        f"which Python 3.11 cannot compile: {offending}. Move the escape out of the braces, "
        f"for example into a module constant."
    )


def test_the_checker_finds_a_backslash_in_a_field():
    """The check must be able to fail, or the test above is a pass that proves nothing."""
    bad = "x = f'<a>{g(\"\\u2192\")}</a>'\n"
    good = "x = f'<a>{g(ARROW)}</a>'\nARROW = '\\u2192'\n"
    if sys.version_info < (3, 12):
        # Before 3.12 the parser itself refuses the field, which is the fault the check exists to catch.
        with pytest.raises(SyntaxError):
            backslashed_fstring_expressions(bad)
    else:
        assert len(backslashed_fstring_expressions(bad)) == 1
    assert backslashed_fstring_expressions(good) == []
