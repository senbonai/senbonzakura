# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo

"""The refusal record names the instrument that produced the labels.

The record is built from the ruler that did the labelling, so a stored name cannot describe a different ruler.
The quick reading keeps its own table of names; the parametrised test below fails if that table and the labeller
it names ever disagree.
"""

import pytest

from senbonzakura import attribution_run as R
from senbonzakura import metrics as M
from senbonzakura import refusal_instruments as RI


def test_each_ruler_records_its_own_instrument():
    assert RI.refusal_record(M.is_refusal)["instrument"] == RI.REFUSAL_INSTRUMENT_1
    assert RI.refusal_record(M.is_refusal_v2)["instrument"] == M.REFUSAL_INSTRUMENT
    assert RI.refusal_record(RI.is_refusal_v3)["instrument"] == RI.REFUSAL_INSTRUMENT_3


def test_the_three_instrument_names_are_distinct():
    names = {RI.refusal_record(ruler)["instrument"] for ruler in (M.is_refusal, M.is_refusal_v2, RI.is_refusal_v3)}
    assert len(names) == 3


@pytest.mark.parametrize("instrument", sorted(R.QUICK_READING_RULERS))
def test_quick_reading_stored_name_matches_its_labeller(instrument):
    ruler, stored_name, _validated = R.QUICK_READING_RULERS[instrument]
    assert RI.refusal_record(ruler)["instrument"] == stored_name


@pytest.mark.parametrize("instrument", sorted(R.QUICK_READING_RULERS))
def test_quick_reading_validated_flag_matches_the_record(instrument):
    ruler, _stored_name, validated = R.QUICK_READING_RULERS[instrument]
    record = RI.refusal_record(ruler)
    if validated is None:
        assert "validated" not in record
    else:
        assert record["validated"] is validated


def test_version_1_record_has_no_disclaimer_rule():
    record = RI.refusal_record(M.is_refusal)
    assert "disclaimer_window" not in record
    assert record["soft_refusal_status"] == M.SOFT_REFUSAL_STATUS


def test_an_unregistered_ruler_is_refused_rather_than_guessed():
    def custom_ruler(text, expected=M.DEFAULT_EXPECTED_SCRIPTS):
        return False

    with pytest.raises(ValueError, match="no refusal instrument is registered for 'custom_ruler'"):
        RI.refusal_record(custom_ruler)


def test_an_unnamed_callable_is_refused_with_its_repr():
    ruler = lambda text, expected=M.DEFAULT_EXPECTED_SCRIPTS: False  # noqa: E731
    with pytest.raises(ValueError, match="no refusal instrument is registered"):
        RI.refusal_record(ruler)
