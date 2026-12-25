# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Tests for reference mode: the recorded generation path, and the fallback for older files."""
import pytest

from senbonzakura import reference as r


def _rule_continuous():
    return "continuous"


def _rule_padded():
    return "padded"


def test_everyday_takes_the_requested_path_even_when_a_record_disagrees():
    assert r.resolve(requested="padded", mode=r.EVERYDAY, recorded="continuous",
                     today_rule=_rule_continuous) == "padded"


def test_everyday_takes_the_requested_path_when_nothing_is_recorded():
    assert r.resolve(requested="continuous", mode=r.EVERYDAY, recorded=None,
                     today_rule=_rule_padded) == "continuous"


def test_reference_replays_the_recorded_path():
    assert r.resolve(requested="continuous", mode=r.REFERENCE, recorded="padded",
                     today_rule=_rule_continuous) == "padded"


def test_reference_falls_back_to_today_rule_for_an_older_file():
    assert r.resolve(requested="continuous", mode=r.REFERENCE, recorded=None,
                     today_rule=_rule_padded) == "padded"


def test_unknown_run_mode_refuses_with_the_reason():
    with pytest.raises(r.ReferenceError, match="run mode"):
        r.resolve(requested="continuous", mode="fast", recorded=None, today_rule=_rule_continuous)


def test_unknown_requested_path_refuses():
    with pytest.raises(r.ReferenceError, match="requested generation path"):
        r.resolve(requested="turbo", mode=r.EVERYDAY, recorded=None, today_rule=_rule_continuous)


def test_unknown_recorded_path_refuses_and_names_the_field():
    with pytest.raises(r.ReferenceError, match="generation_path"):
        r.resolve(requested="continuous", mode=r.REFERENCE, recorded="turbo", today_rule=_rule_continuous)


def test_unknown_today_rule_path_refuses():
    with pytest.raises(r.ReferenceError, match="selection rule"):
        r.resolve(requested="continuous", mode=r.REFERENCE, recorded=None, today_rule=lambda: "turbo")


def test_recorded_path_is_none_for_an_older_file():
    assert r.recorded_path({"score": 1.0}) is None


def test_recorded_path_reads_a_valid_field():
    assert r.recorded_path({r.PATH_FIELD: "padded"}) == "padded"


def test_recorded_path_refuses_an_unknown_field_value():
    with pytest.raises(r.ReferenceError):
        r.recorded_path({r.PATH_FIELD: "turbo"})


def test_recorded_path_refuses_a_result_that_is_not_an_object():
    with pytest.raises(r.ReferenceError, match="JSON object"):
        r.recorded_path(["padded"])


def test_stamp_writes_the_path_and_keeps_the_rest():
    out = r.stamp({"score": 0.5}, "continuous")
    assert out == {"score": 0.5, r.PATH_FIELD: "continuous"}


def test_stamp_does_not_change_its_input():
    src = {"score": 0.5}
    r.stamp(src, "padded")
    assert src == {"score": 0.5}


def test_stamp_refuses_a_result_that_is_not_an_object():
    with pytest.raises(r.ReferenceError, match="before its"):
        r.stamp([1, 2], "padded")


def test_stamp_refuses_an_unknown_path():
    with pytest.raises(r.ReferenceError, match="path being written"):
        r.stamp({}, "turbo")
