# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""`python -m senbonzakura_check`: the checker's one command line route.

The checker has no console script, so this is how a pipeline that installed only the small
distribution reaches it. The exit status is the one `main` returns, so a finding exits 1 and an
unreadable file exits 2, which is what the CI steps that call it rely on.
"""
import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
