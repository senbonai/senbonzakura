#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Thin shim: the validation experiments now live in the package as `senbonzakura validate`.

Kept because run specs on the measurement machines invoke this path, and a spec that has already
been launched should not break because the code moved. New work should use the subcommand.
"""
import sys

from senbonzakura.validate import main

if __name__ == "__main__":
    sys.exit(main())
