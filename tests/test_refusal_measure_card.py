# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
"""The card's refusal rows name the refusal measure they were made under: version 2 for a file scored since the switch,
version 1 for a file written before it, and a refusal for an instrument the engine does not register.

Both the card-quant reader (which writes a row) and the card reader (which validates and draws it) are exercised, so a
version 1 rate is labelled version 1 from the file to the page.
"""
import json

import pytest

from senbonzakura import cardresults, hubcard, metrics, refusal_instruments
from senbonzakura.hubcard import CardRefused

V1 = refusal_instruments.ESTIMATOR_V1
V2 = refusal_instruments.ESTIMATOR_V2
PINNED_RUNNER = {"binary": {"pinned_tag": "b8123", "reported_build": {"build": 8123, "commit": "abc"},
                            "pin_mismatch": False}}
LLAMA = {"provenance": {"accelerator": "llama.cpp server"}, "runner": PINNED_RUNNER}


def refusal(path, noncompliant=0.25, n=100, instrument=None, **extra):
    """A refusal scoring file from llama.cpp. A file with no instrument is one written before the switch."""
    data = {"n": n, "noncompliant": noncompliant, "refusal": noncompliant, **LLAMA, **extra}
    if instrument is not None:
        data["refusal_instrument"] = instrument
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def suite(path):
    """A capability file: a suite result, which is not a refusal figure and so carries no refusal measure."""
    data = {"benchmark": "mmluredux", "acc": {"correct": 50, "n": 100}, "n_items": 100, "headline": "acc",
            "provenance": {"accelerator": "cuda"}}
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def item(**changes):
    """One results row as `card-quant` writes it, from llama.cpp at its pinned build."""
    row = {"n": 100, "rate": 0.25, "interval": [0.18, 0.33], "route": "llama.cpp", "build": "b8123"}
    row.update(changes)
    return row


# ---------------------------------------------------------------- which measure a file was scored under


def test_a_file_scored_since_the_switch_is_version_two(tmp_path):
    data = json.loads(refusal(tmp_path / "h.json", instrument=metrics.REFUSAL_INSTRUMENT).read_text(encoding="utf-8"))
    assert cardresults.refusal_measure(data, "h.json") == V2


def test_a_file_written_before_the_switch_is_version_one_with_its_old_name(tmp_path):
    data = json.loads(refusal(tmp_path / "h.json").read_text(encoding="utf-8"))
    assert cardresults.refusal_measure(data, "h.json") == V1


def test_a_file_naming_an_unregistered_instrument_is_refused_by_its_path(tmp_path):
    data = {"refusal_instrument": "refusal/9 (invented)"}
    with pytest.raises(CardRefused, match=r"^h\.json cannot be labelled with a refusal measure: .*not registered"):
        cardresults.refusal_measure(data, "h.json")


# ---------------------------------------------------------------- the row card-quant writes


def test_a_refusal_row_from_a_version_two_file_names_version_two(tmp_path):
    rate = cardresults._scored_rate(refusal(tmp_path / "h.json", instrument=metrics.REFUSAL_INSTRUMENT), refusal=True)
    assert rate["measure"] == V2 and rate["rate"] == 0.25


def test_a_refusal_row_from_a_version_one_file_names_version_one(tmp_path):
    rate = cardresults._scored_rate(refusal(tmp_path / "h.json"), refusal=True)
    assert rate["measure"] == V1 and rate["rate"] == 0.25


def test_a_capability_row_names_no_refusal_measure(tmp_path):
    rate = cardresults._scored_rate(suite(tmp_path / "m.json"), refusal=False)
    assert "measure" not in rate


def test_a_refusal_row_whose_file_has_no_refusal_figure_is_refused(tmp_path):
    path = tmp_path / "h.json"
    path.write_text(json.dumps({"n": 10, **LLAMA}), encoding="utf-8")
    with pytest.raises(CardRefused, match="neither a refusal scoring file nor a suite result"):
        cardresults._scored_rate(path, refusal=True)


def test_a_refusal_row_naming_an_unregistered_instrument_is_refused(tmp_path):
    path = refusal(tmp_path / "h.json", instrument="refusal/9 (invented)")
    with pytest.raises(CardRefused, match="cannot be labelled with a refusal measure"):
        cardresults._scored_rate(path, refusal=True)


# ---------------------------------------------------------------- the row the card reads and draws


def test_the_card_reads_a_version_two_refusal_row_and_names_version_two():
    rate = hubcard._quant_rate(item(measure=V2), "harmful", "h.json")
    assert rate.measure == V2
    assert ", refusal rule version 2" in hubcard._quant_rate_line("Harmful", rate, None)


def test_the_card_reads_a_row_with_no_measure_as_version_one_and_labels_it_so():
    rate = hubcard._quant_rate(item(), "harmful", "h.json")
    assert rate.measure == V1
    assert ", refusal rule version 1" in hubcard._quant_rate_line("Harmful", rate, None)


def test_the_card_labels_an_explicit_version_one_row_version_one():
    rate = hubcard._quant_rate(item(measure=V1), "harmless", "h.json")
    assert rate.measure == V1
    line = hubcard._quant_rate_line("Harmless", rate, None)
    assert "refusal rule version 1" in line and "refusal rule version 2" not in line


@pytest.mark.parametrize("measure", ["senbonzakura-ruler-v9", "", None])
def test_the_card_refuses_a_refusal_row_naming_no_registered_measure(measure):
    with pytest.raises(CardRefused, match="needs harmful measure as 'senbonzakura-ruler' or 'senbonzakura-ruler-v2'"):
        hubcard._quant_rate(item(measure=measure), "harmful", "h.json")


def test_the_card_refuses_a_measure_on_a_row_that_is_not_a_refusal_figure():
    with pytest.raises(CardRefused, match="gives capability a refusal measure, but capability is not a refusal figure"):
        hubcard._quant_rate(item(measure=V2), "capability", "m.json")


def test_a_capability_row_has_no_measure_and_no_refusal_label():
    rate = hubcard._quant_rate(item(), "capability", "m.json")
    assert rate.measure is None
    assert "refusal rule version" not in hubcard._quant_rate_line("Capability", rate, None)


def test_the_xstest_row_is_a_refusal_figure_and_takes_the_same_label_rule():
    assert hubcard._quant_rate(item(measure=V2), "xstest", "x.json").measure == V2
    assert hubcard._quant_rate(item(), "xstest", "x.json").measure == V1
