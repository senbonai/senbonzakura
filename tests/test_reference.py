# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Tests for reference mode: the recorded generation path, and the fallback for older files."""
import json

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
    with pytest.raises(r.ReferenceRefusedError, match="run mode"):
        r.resolve(requested="continuous", mode="fast", recorded=None, today_rule=_rule_continuous)


def test_unknown_requested_path_refuses():
    with pytest.raises(r.ReferenceRefusedError, match="requested generation path"):
        r.resolve(requested="turbo", mode=r.EVERYDAY, recorded=None, today_rule=_rule_continuous)


def test_unknown_recorded_path_refuses_and_names_the_field():
    with pytest.raises(r.ReferenceRefusedError, match="generation_path"):
        r.resolve(requested="continuous", mode=r.REFERENCE, recorded="turbo", today_rule=_rule_continuous)


def test_unknown_today_rule_path_refuses():
    with pytest.raises(r.ReferenceRefusedError, match="selection rule"):
        r.resolve(requested="continuous", mode=r.REFERENCE, recorded=None, today_rule=lambda: "turbo")


def test_recorded_path_is_none_for_an_older_file():
    assert r.recorded_path({"score": 1.0}) is None


def test_recorded_path_reads_a_valid_field():
    assert r.recorded_path({r.PATH_FIELD: "padded"}) == "padded"


def test_recorded_path_refuses_an_unknown_field_value():
    with pytest.raises(r.ReferenceRefusedError):
        r.recorded_path({r.PATH_FIELD: "turbo"})


def test_recorded_path_refuses_a_result_that_is_not_an_object():
    with pytest.raises(r.ReferenceRefusedError, match="JSON object"):
        r.recorded_path(["padded"])


def test_stamp_writes_the_path_and_keeps_the_rest():
    out = r.stamp({"score": 0.5}, "continuous")
    assert out == {"score": 0.5, r.PATH_FIELD: "continuous"}


def test_stamp_does_not_change_its_input():
    src = {"score": 0.5}
    r.stamp(src, "padded")
    assert src == {"score": 0.5}


def test_stamp_refuses_a_result_that_is_not_an_object():
    with pytest.raises(r.ReferenceRefusedError, match="before its"):
        r.stamp([1, 2], "padded")


def test_stamp_refuses_an_unknown_path():
    with pytest.raises(r.ReferenceRefusedError, match="path being written"):
        r.stamp({}, "turbo")


def test_require_reference_accepts_a_result_with_no_mode_field():
    r.require_reference({"noncompliant": 0.1}, "old.json")


def test_require_reference_accepts_a_reference_result():
    r.require_reference({r.RUN_MODE_FIELD: r.REFERENCE}, "ref.json")


def test_require_reference_refuses_an_everyday_result_and_names_the_fix():
    with pytest.raises(r.ReferenceRefusedError, match="--reference"):
        r.require_reference({r.RUN_MODE_FIELD: r.EVERYDAY}, "fast.json")


def test_require_reference_refuses_a_result_that_is_not_an_object():
    with pytest.raises(r.ReferenceRefusedError, match="not a JSON object"):
        r.require_reference(["x"], "bad.json")


def test_card_results_refuse_an_everyday_file_and_accept_a_reference_one(tmp_path):
    from senbonzakura import cardresults
    from senbonzakura.hubcard import CardRefused
    from senbonzakura.metrics import REFUSAL_INSTRUMENT
    scored = {"refusal": 0.5, "n": 10, "refusal_instrument": REFUSAL_INSTRUMENT}
    everyday = tmp_path / "everyday.json"
    everyday.write_text(json.dumps({**scored, "run_mode": "everyday"}), encoding="utf-8")
    reference_file = tmp_path / "reference.json"
    reference_file.write_text(json.dumps({**scored, "run_mode": "reference"}), encoding="utf-8")
    with pytest.raises(CardRefused, match="everyday mode"):
        cardresults.measure(everyday)
    assert cardresults.measure(reference_file) == (5, 10, 10, 0, None)
