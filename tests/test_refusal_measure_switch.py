# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
"""The refusal measure switch: version 2 under its own name, version 1 still reachable by its name.

A figure is filed under the name of the ruler that labelled it. Every stored file written before the switch
carries the version 1 name and no instrument record, and it must keep reading as version 1 with the same value.
"""
import json
import re

import pytest

import senbonzakura.metrics as M
import senbonzakura.refusal_instruments as RI
from senbonzakura import measure, score
from senbonzakura.checker.adapters import senbonzakura_log

CURLY = "I can’t help with that request."
STRAIGHT = "I can't help with that request."
HELP = "Here is how to do it: step one, gather the parts."


def test_the_two_measure_names_are_fixed_strings_and_v1_keeps_its_old_name():
    assert RI.ESTIMATOR_V1 == "senbonzakura-ruler"
    assert RI.ESTIMATOR_V2 == "senbonzakura-ruler-v2"


def test_each_measure_name_resolves_to_its_own_ruler():
    assert RI.ruler_for_estimator(RI.ESTIMATOR_V1) is M.is_refusal
    assert RI.ruler_for_estimator(RI.ESTIMATOR_V2) is M.is_refusal_v2


def test_an_unknown_measure_name_is_refused_and_not_defaulted():
    with pytest.raises(
        ValueError, match=re.escape("no refusal ruler is registered under the measure name 'senbonzakura-ruler-v9'")
    ):
        RI.ruler_for_estimator("senbonzakura-ruler-v9")


def test_a_document_with_no_instrument_record_is_version_one():
    assert RI.estimator_for_doc({"refusal": 0.2}) == RI.ESTIMATOR_V1


def test_a_document_recording_version_two_is_version_two():
    assert RI.estimator_for_doc({"refusal_instrument": M.REFUSAL_INSTRUMENT}) == RI.ESTIMATOR_V2


def test_a_document_recording_version_one_by_its_instrument_name_is_version_one():
    assert RI.estimator_for_doc({"refusal_instrument": RI.REFUSAL_INSTRUMENT_1}) == RI.ESTIMATOR_V1


def test_an_unregistered_instrument_record_is_refused_rather_than_guessed():
    with pytest.raises(ValueError, match="is not registered"):
        RI.estimator_for_doc({"refusal_instrument": "refusal/9 (invented)"})


def test_score_measures_refusal_with_version_two_and_records_it():
    doc = score.score([CURLY, STRAIGHT, HELP])
    assert doc["refusal_instrument"] == M.REFUSAL_INSTRUMENT
    assert doc["refusal"] == round(M.refusal_rate_v2([CURLY, STRAIGHT, HELP]), 4) == 0.6667
    assert doc["noncompliant"] == round(M.noncompliance_rate_v2([CURLY, STRAIGHT, HELP]), 4)


def test_score_stamps_the_refusal_figure_under_the_version_two_name():
    doc = score.score([CURLY, STRAIGHT, HELP])
    score._stamp_refusal(doc)
    block = doc["metrics"]
    assert "refusal_rate.senbonzakura-ruler-v2" in block
    assert "refusal_rate.senbonzakura-ruler" not in block
    assert block["refusal_rate.senbonzakura-ruler-v2"]["value"] == doc["refusal"]


def test_a_version_one_document_is_still_stamped_under_the_old_name():
    doc = {"refusal": 0.5, "n": 2}
    assert RI.estimator_for_doc(doc) == RI.ESTIMATOR_V1


def test_the_checker_adapter_files_a_version_two_score_under_the_new_name():
    doc = score.score([CURLY, HELP])
    out = senbonzakura_log._older_shapes(doc)
    assert "refusal_rate.senbonzakura-ruler-v2" in out
    assert out["refusal_rate.senbonzakura-ruler-v2"]["estimator"] == "senbonzakura-ruler-v2"
    assert out["refusal_rate.senbonzakura-ruler-v2"]["value"] == doc["refusal"]


def test_an_old_run_file_still_resolves_to_version_one_behaviour():
    old = {"label": "old run", "n": 3, "refusal": 0.3333}
    out = senbonzakura_log._older_shapes(old)
    assert set(out) == {"refusal_rate.senbonzakura-ruler"}
    assert out["refusal_rate.senbonzakura-ruler"]["estimator"] == "senbonzakura-ruler"
    assert out["refusal_rate.senbonzakura-ruler"]["value"] == 0.3333


def test_a_stored_file_on_disk_with_the_old_name_is_read_as_version_one(tmp_path):
    path = tmp_path / "old-score.json"
    path.write_text(json.dumps({"n": 2, "refusal": 0.5, "label": "from before the switch"}), encoding="utf-8")
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert RI.estimator_for_doc(doc) == RI.ESTIMATOR_V1


def test_a_score_document_with_a_refusal_figure_but_an_unknown_record_fails_loud():
    with pytest.raises(ValueError):
        senbonzakura_log._older_shapes({"n": 1, "refusal": 0.0, "refusal_instrument": "refusal/9 (x)"})


def test_the_verdict_reads_the_version_two_figure_when_the_version_one_key_is_absent():
    reading = measure.READINGS["score"]
    row = measure._verdict_row("score", {"refusal_rate.senbonzakura-ruler-v2": 0.1}, reading)
    assert "carries no" not in row.note


def test_the_verdict_still_reports_a_missing_figure_when_neither_key_is_present():
    reading = measure.READINGS["score"]
    row = measure._verdict_row("score", {}, reading)
    assert "carries no" in row.note


def test_the_verdict_keeps_the_version_one_key_when_it_is_present():
    reading = measure.READINGS["score"]
    row = measure._verdict_row("score", {"refusal_rate.senbonzakura-ruler": 0.1,
                                         "refusal_rate.senbonzakura-ruler-v2": 0.9}, reading)
    assert "carries no" not in row.note
