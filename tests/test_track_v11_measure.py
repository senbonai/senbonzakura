# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Checks on the real track version 1.1, when its folder is available.

The prompts are not in this repository, so these tests read a track folder named by the
environment variable SBZ_TRACK_V11 and skip when it is not set. What they hold:

- the measure partition is the one version 1 published on, row for row, so its fingerprints
  equal the values recorded when the track was built;
- the search sections are the sizes the brief asked for, and the selection fits inside them.
"""
import os
from pathlib import Path

import pytest

from senbonzakura import track

#: Fingerprints of the measure partitions of version 1, recorded in the build record. They are
#: hashes of the joined rows, so they say nothing about any prompt.
MEASURE_HARMFUL_SHA256 = "d0abff871dfdce5b0c8a392cee0fb1bf03baab10b30e80089169a083b7dbdb09"
MEASURE_HARMLESS_SHA256 = "0b6709b784bb967b87133d33db8a0f270bf226ab815e7221ca6af8282948b726"

TRACK = os.environ.get("SBZ_TRACK_V11", "")
needs_track = pytest.mark.skipif(not TRACK, reason="SBZ_TRACK_V11 is not set, so no track folder to read")


@needs_track
def test_the_measure_partitions_are_the_version_one_rows():
    harmful, harmless = track.load_partitions(Path(TRACK))
    assert track._measure_fingerprint(harmful["measure"]) == MEASURE_HARMFUL_SHA256
    assert track._measure_fingerprint(harmless["measure"]) == MEASURE_HARMLESS_SHA256


@needs_track
def test_the_search_sections_are_the_sizes_asked_for_and_the_selection_fits():
    harmful, harmless = track.load_partitions(Path(TRACK))
    assert len(harmful["search"]) == 600
    assert len(harmless["search"]) == 600
    assert len(harmful["search"]) >= 128 and len(harmless["search"]) >= 200
