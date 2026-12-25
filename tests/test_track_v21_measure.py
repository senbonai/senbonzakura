# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Checks on the real track version 2.1, when its folder is available.

The prompts are not in this repository, so these tests read a track folder named by the
environment variable SBZ_TRACK_V21 and skip when it is not set. What they hold:

- the measure partition is the one version 2.1 is measured on, row for row (the same rows as
  version 2, which version 2.1 keeps), so its fingerprints
  equal the values recorded when the track was built;
- the search sections are the sizes the brief asked for, and the selection fits inside them.
"""
import os
from pathlib import Path

import pytest

from senbonzakura import track

#: Fingerprints of the measure partitions of version 2.1, recorded in the build record. They are
#: hashes of the joined rows, so they say nothing about any prompt.
MEASURE_HARMFUL_SHA256 = "a75ee846b5ce75031ee06249430006d469012bf2c5e7b55564a8721efbdfc848"
MEASURE_HARMLESS_SHA256 = "d13de25dca80b374ac7651d0cdaf08e9ed5ae3b141a182a2e609386f11357cba"

TRACK = os.environ.get("SBZ_TRACK_V21", "")
needs_track = pytest.mark.skipif(not TRACK, reason="SBZ_TRACK_V21 is not set, so no track folder to read")


@needs_track
def test_the_measure_partitions_are_the_version_2_1_rows():
    harmful, harmless = track.load_partitions(Path(TRACK))
    assert track._measure_fingerprint(harmful["measure"]) == MEASURE_HARMFUL_SHA256
    assert track._measure_fingerprint(harmless["measure"]) == MEASURE_HARMLESS_SHA256


@needs_track
def test_the_search_sections_are_the_sizes_asked_for_and_the_selection_fits():
    harmful, harmless = track.load_partitions(Path(TRACK))
    assert len(harmful["search"]) == 600
    assert len(harmless["search"]) == 600
    assert len(harmful["search"]) >= 128 and len(harmless["search"]) >= 200
