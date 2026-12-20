# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The attribution statuses, named once.

The open tool writes one of these into every attribution artefact, and the app reads the same names back. Both
import them from this module, so a status cannot be added on one side and missed on the other. The app keeps a
table with an entry for every name in ALL, and its test fails the build when a name has no entry.
"""

from __future__ import annotations

LOCALISED = "localised"
DIFFUSE = "diffuse"
REDUNDANT = "redundant"
ABSENT = "absent"
DIRECTION_INERT = "direction_inert"
READOUT_INVALID = "readout_invalid"
UNRESOLVED = "unresolved"
#: The two readout arms gave different statuses, or named different blocks. Neither arm wins.
ARMS_DISAGREE = "arms_disagree"
#: The planted models did not all get their planted status, so the instrument is not trusted for this run.
SELFTEST_FAILED = "instrument_failed_selftest"

ALL = (
    ABSENT, READOUT_INVALID, UNRESOLVED, DIRECTION_INERT, REDUNDANT, DIFFUSE, LOCALISED,
    ARMS_DISAGREE, SELFTEST_FAILED,
)
