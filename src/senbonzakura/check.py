# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""`senbonzakura check`, which lives in the `senbonzakura-check` distribution.

WHY THIS SHIM EXISTS

The checker ships as its own distribution so that `pip install senbonzakura-check`
costs seconds and pulls nothing, while `pip install senbonzakura` keeps meaning "I want to
abliterate a model". Two distributions cannot both own files inside one import package,
so the checker owns `senbonzakura_check` and this package depends on it.

That leaves `senbonzakura check` needing somewhere to dispatch to, and this is it. The direction
matters: the big package imports the small one, never the other way round. Nothing under
`senbonzakura_check` may import `senbonzakura`, and a test walks its import graph to keep that
true, because an upward import would silently put torch back into the torch-free distribution
and would only show up on somebody else's machine.

The checker's own route is `python -m senbonzakura_check`, which needs nothing but the small
distribution. Both routes reach the same code.
"""
from senbonzakura_check.cli import build_parser, main

__all__ = ["build_parser", "main"]


if __name__ == "__main__":
    # THE GUARD THIS SHIM IS REQUIRED TO CARRY, and the first version did not.
    #
    # `tests/test_exit_status.py` exists because eight modules once had no `__main__` guard, so
    # `python -m senbonzakura.<module>` executed nothing and exited 0 while the documentation
    # invoked them that way. Without this line the shim reintroduced that exact defect for
    # `check`: the package form exited 2 on a missing argument and the module form exited 0
    # having run nothing, and the two disagreed about whether anything had happened.
    raise SystemExit(main())
