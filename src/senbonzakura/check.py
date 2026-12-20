# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""`senbonzakura check`, which lives in `senbonzakura.checker`.

WHY THIS SHIM EXISTS

The checker shipped as its own distribution, `senbonzakura-check`, and owned a top-level import
package of its own, so `senbonzakura check` needed somewhere in this package to dispatch to, and
this is it. The checker has since been folded into this package as `senbonzakura.checker`, and
the shim stays because it is the module the `check` subcommand is delegated to.

The direction still matters: the rest of the engine imports the checker, never the other way
round. Nothing under `senbonzakura.checker` may import the rest of `senbonzakura`, its version
module aside, and a test walks its import graph to keep that true, because an upward import would
silently put torch back into the one command that reads result files without it.

`python -m senbonzakura check` and `python -m senbonzakura.check` both reach the same code. There
is no separate checker command any more.
"""
from senbonzakura.checker.cli import build_parser, main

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
