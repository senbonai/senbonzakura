# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The names a person types to run this package, as they appear in every message it prints.

There is no console script any more (the app is the only way in), so the module form is the
only form that exists. Keeping it here means a rename touches one line, and a guard test
fails if a message names the bare command again.
"""

PROG = "python -m senbonzakura"
CHECK_PROG = "python -m senbonzakura check"
