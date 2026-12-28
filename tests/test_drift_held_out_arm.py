# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
"""`drift` measures the held-out harmless tail a track records, and `measure` asks it to.

Found 2026-12-25: `measure` handed drift the whole harmless partition, search rows included, and
drift had no way to ask for the held-out rows, so a KL on a searched track was partly in sample.
"""

import argparse
import json
from pathlib import Path

import pytest

from senbonzakura import drift, measure


def _track(tmp_path, skip):
    track = tmp_path / "track"
    track.mkdir()
    (track / "track.json").write_text(json.dumps({"counts": {}, "skip_harmless": skip}), encoding="utf-8")
    return track


PROMPTS = ["h0", "h1", "h2", "h3", "h4"]


def test_with_no_arm_every_row_is_measured_and_the_partition_is_all_rows():
    assert drift.select_arm_rows(PROMPTS, None, None, "p.txt") == (PROMPTS, 0, False)


def test_the_harmless_arm_reads_only_the_tail_the_manifest_records(tmp_path):
    rows, skip, verified = drift.select_arm_rows(PROMPTS, str(_track(tmp_path, 2)), "harmless", "p.txt")
    assert rows == ["h2", "h3", "h4"] and skip == 2 and verified is True


def test_an_arm_without_a_track_is_refused_and_says_why():
    with pytest.raises(SystemExit, match="--track-arm needs --track"):
        drift.select_arm_rows(PROMPTS, None, "harmless", "p.txt")


def test_an_arm_that_starts_past_the_end_of_the_file_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="nothing held out to measure"):
        drift.select_arm_rows(PROMPTS, str(_track(tmp_path, 9)), "harmless", "p.txt")


def test_only_the_harmless_arm_is_offered_to_drift():
    base = ["--model", "m", "--base", "b", "--prompts", "p", "--out", "o", "--track", "t"]
    assert drift.build_parser().parse_args([*base, "--track-arm", "harmless"]).track_arm == "harmless"
    with pytest.raises(SystemExit):
        drift.build_parser().parse_args([*base, "--track-arm", "harmful"])


def test_measure_hands_the_drift_stage_its_held_out_arm():
    args = argparse.Namespace(model="m", device="cpu", hf_token=None, trust_remote_code=False,
                              load_in_4bit=False, load_in_8bit=False, gguf_file=None,
                              baseline="base", track="default")
    argv = measure.stage_argv("drift", args, Path("out"))
    assert argv[argv.index("--track-arm") + 1] == "harmless"
    assert argv[argv.index("--track") + 1] == "default"
    assert argv[argv.index("--prompts") + 1] == "default/good_ds"
