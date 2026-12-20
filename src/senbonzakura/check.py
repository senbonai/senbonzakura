# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""`senbonzakura check`, which lives in `senbonzakura.checker`.

WHY THIS SHIM EXISTS

The checker shipped as its own distribution, `senbonzakura-check`, and owned a top-level import
package of its own, so `senbonzakura check` needed somewhere in this package to dispatch to, and
this is it. The checker has since been folded into this package as `senbonzakura.checker`, and
the shim stays because it is the module the `check` subcommand is delegated to.

IT PARSES AND FORWARDS, rather than re-exporting the checker's `main`. A module that imports a
parser is answerable for every flag it declares, and one that only re-exports it reads none of
them, so the flag audit reported every checker flag as dropped here. Parsing and handing the
whole namespace to `run_parsed` is the shape `entry.py` already has, and the audit treats a
module that forwards and reads nothing as unable to drop a flag, with no exception named for it.

`python -m senbonzakura check` and `python -m senbonzakura.check` both reach the same code. There
is no separate checker command any more.
"""
from senbonzakura.checker.cli import build_parser, run_parsed

__all__ = ["build_parser", "main"]


def main(argv=None, out=None, clock=None):
    """Parse a `check` command line and hand the namespace to the checker."""
    args = build_parser().parse_args(argv)
    return run_parsed(args, out=out, clock=clock)


if __name__ == "__main__":
    # THE GUARD THIS SHIM IS REQUIRED TO CARRY, and the first version did not.
    #
    # `tests/test_exit_status.py` exists because eight modules once had no `__main__` guard, so
    # `python -m senbonzakura.<module>` executed nothing and exited 0 while the documentation
    # invoked them that way. Without this line the shim reintroduced that exact defect for
    # `check`: the package form exited 2 on a missing argument and the module form exited 0
    # having run nothing, and the two disagreed about whether anything had happened.
    raise SystemExit(main())
