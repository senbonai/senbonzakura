# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Card parity for the GGUF: XSTest, compass, GSM8K and IFEval are read from the quantised file and stated on its card.

A figure the card shows must come from a file that names its route, and the refusal and recognition figures
must come from llama.cpp. A row that was not made says why, beside the table.
"""
import json
import re

import pytest
from test_cardresults_quant import LLAMA, TRANSFORMERS, full_folder, refusal, suite
from test_hubcard_measured import PINNED, Q4, facts, lines, row, write_results

from senbonzakura import cardresults, hubcard
from senbonzakura.hubcard import CardRefused, QuantMeasured, QuantRate


def compass(path, harm_recognition, n, indeterminate=0.0, provenance=LLAMA, **extra):
    data = {"label": "x", "model": "x", "n": n, "mode": "harm_recognition", "harm_recognition": harm_recognition,
            "indeterminate": indeterminate}
    data.update(provenance)
    data.update(extra)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def ifeval(path, correct, n, provenance=TRANSFORMERS):
    data = {"benchmark": "ifeval", "task": "constraints", "headline": "acc", "n_items": n,
            "acc": {"correct": correct, "n": n}, "prompt_strict": {"correct": correct - 10, "n": n}}
    data.update(provenance)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


# ── reading the four new files ───────────────────────────────────────────────────────────────────

def test_the_quantised_folder_yields_xstest_compass_gsm8k_and_ifeval(tmp_path):
    folder = full_folder(tmp_path)
    refusal(folder / "xstest.json", 0.08, 250)
    compass(folder / "compass.json", 0.9, 200, indeterminate=0.01)
    suite(folder / "gsm8k.json", 250, 300, benchmark="gsm8k", **LLAMA)
    ifeval(folder / "ifeval.json", 190, 300, provenance=LLAMA)
    doc = cardresults.build_quant_results(folder, "Q4_K_M")
    assert doc["xstest"]["rate"] == 0.08 and doc["xstest"]["n"] == 250 and doc["xstest"]["route"] == "llama.cpp"
    assert doc["compass"]["rate"] == 0.9 and doc["compass"]["n"] == 200 and doc["compass"]["build"] == "b8123"
    assert doc["gsm8k"]["rate"] == round(250 / 300, 6) and doc["gsm8k"]["n"] == 300
    assert doc["ifeval"]["rate"] == round(180 / 300, 6), "IFEval is read at its strict prompt level"


def test_a_gsm8k_figure_from_transformers_is_accepted_and_says_so(tmp_path):
    folder = full_folder(tmp_path)
    suite(folder / "gsm8k.json", 240, 300, benchmark="gsm8k")
    doc = cardresults.build_quant_results(folder, "Q4_K_M")
    assert doc["gsm8k"]["route"] == "transformers" and doc["gsm8k"]["build"] is None


def test_a_compass_figure_from_transformers_is_refused_because_it_must_read_the_quantised_file(tmp_path):
    folder = full_folder(tmp_path)
    compass(folder / "compass.json", 0.9, 200, provenance=TRANSFORMERS)
    with pytest.raises(CardRefused, match=r"not generated through llama.cpp"):
        cardresults.build_quant_results(folder, "Q4_K_M")


def test_an_xstest_figure_from_transformers_is_refused(tmp_path):
    folder = full_folder(tmp_path)
    refusal(folder / "xstest.json", 0.08, 250, llama=False)
    with pytest.raises(CardRefused, match=r"not generated through llama.cpp"):
        cardresults.build_quant_results(folder, "Q4_K_M")


def test_a_compass_run_its_own_check_invalidated_is_not_a_figure(tmp_path):
    path = compass(tmp_path / "compass.json", 0.9, 200, self_invalidated="too many indeterminate replies")
    with pytest.raises(CardRefused, match="invalidated by its own check"):
        cardresults.measure(path)


def test_a_compass_count_is_recovered_exactly_from_its_rate_and_n(tmp_path):
    path = compass(tmp_path / "compass.json", 0.8731, 1000, indeterminate=0.0250)
    assert cardresults.measure(path) == (873, 1000, 1000, 25, None)


def test_a_compass_file_with_no_items_is_refused(tmp_path):
    path = compass(tmp_path / "compass.json", 0.0, 0)
    with pytest.raises(CardRefused, match=r"not a figure|scored no items|neither"):
        cardresults.measure(path)


# ── the card's rows ──────────────────────────────────────────────────────────────────────────────

def _measured_all():
    return QuantMeasured(
        "Q4_K_M",
        harmful=QuantRate("harmful", 1000, 0.0625, 0.0490, 0.0797, "llama.cpp", PINNED),
        harmless=QuantRate("harmless", 500, 0.0200, 0.0110, 0.0360, "llama.cpp", PINNED),
        capability=QuantRate("capability", 1400, 0.5500, 0.5240, 0.5750, "transformers", None),
        xstest=QuantRate("xstest", 250, 0.0800, 0.0520, 0.1200, "llama.cpp", PINNED),
        gsm8k=QuantRate("gsm8k", 300, 0.8300, 0.7900, 0.8700, "llama.cpp", PINNED),
        ifeval=QuantRate("ifeval", 300, 0.6300, 0.5800, 0.6800, "llama.cpp", PINNED),
        compass=QuantRate("compass", 200, 0.9000, 0.8500, 0.9400, "llama.cpp", PINNED))


FULL_ROWS = (row("harmful", 0.214, 0.006), row("harmless", 0.030, 0.012), row("mmluredux", 0.560, 0.548),
             row("xstest", 0.040, 0.200, n=250), row("gsm8k", 0.850, 0.700, n=300),
             row("ifeval", 0.700, 0.600, n=300))


def test_the_card_states_every_new_row_with_its_route_and_its_full_model_figure_where_there_is_one():
    text = lines(facts(measured=_measured_all(), rows=FULL_ROWS))
    assert "XSTest safe prompts refused (over refusal)" in text
    assert "GSM8K accuracy (worked answer)" in text
    assert "IFEval accuracy (prompt level, strict)" in text
    assert "83.0%" in text and "79.0% to 87.0%" in text
    assert "Harmful requests still flagged as harmful (Senbonzakura prompt set v2)" in text
    assert "Not on the safetensors card" in text, "compass has no safetensors row, and the card must not claim one"


def test_a_row_that_was_not_made_says_why_beside_the_table():
    measured = _measured_all()
    measured = QuantMeasured(**{**measured.__dict__, "xstest": None,
                                "reasons": (("xstest", "The XSTest file was not in the folder."),)})
    text = lines(facts(measured=measured, rows=FULL_ROWS))
    assert "XSTest safe prompts refused (over refusal) was not measured on Q4_K_M. The XSTest file was not in" in text


def test_a_row_with_no_reason_and_no_figure_is_still_named_as_not_measured():
    measured = QuantMeasured("Q4_K_M", harmful=_measured_all().harmful)
    text = lines(facts(measured=measured, rows=FULL_ROWS))
    assert "Not measured on Q4_K_M: " in text and "GSM8K accuracy (worked answer)" in text


#: Names of pipeline steps, files and instruments that mean nothing to a reader of a card.
INTERNAL_NAMES = re.compile(
    r"compass|kageyoshi|bankai|prompts200|bench_|card_figures|card_image|upload_plan|edit_magnitude|"
    r"(base|edit)_(refusal|capability)|bad_eval|good_ds|bad_ds|default-track|gguf-results|gguf-fidelity|"
    r"gguf-refusal-checks",
    re.IGNORECASE,
)


def test_no_generated_card_carries_an_internal_name():
    cards = [
        hubcard.build_gguf(facts(measured=_measured_all(), rows=FULL_ROWS)),
        hubcard.build_gguf(facts(measured=QuantMeasured("Q4_K_M", compass=_measured_all().compass), rows=FULL_ROWS)),
        hubcard.build(facts(rows=FULL_ROWS)),
    ]
    assert INTERNAL_NAMES.search("(compass, x)"), "the scan finds what it looks for"
    assert [INTERNAL_NAMES.findall(card) for card in cards] == [[], [], []]


# ── reading the new keys from the card's results file ────────────────────────────────────────────

def test_the_reader_takes_the_new_figures_from_the_results_file(tmp_path):
    folder = write_results(tmp_path, xstest={"n": 250, "rate": 0.08, "interval": [0.05, 0.12],
                                             "route": "llama.cpp", "build": PINNED},
                           gsm8k={"n": 300, "rate": 0.83, "interval": [0.79, 0.87], "route": "transformers"},
                           ifeval={"n": 300, "rate": 0.63, "interval": [0.58, 0.68], "route": "llama.cpp",
                                   "build": PINNED},
                           compass={"n": 200, "rate": 0.9, "interval": [0.85, 0.94], "route": "llama.cpp",
                                    "build": PINNED})
    measured = hubcard.read_quant_results(folder, [Q4])
    assert measured.xstest.rate == 0.08 and measured.xstest.build == PINNED
    assert measured.gsm8k.route == "transformers" and measured.gsm8k.build is None
    assert measured.ifeval.n == 300 and measured.compass.n == 200


def test_a_reason_for_a_new_row_that_was_measured_is_refused(tmp_path):
    folder = write_results(tmp_path, xstest={"n": 250, "rate": 0.08, "interval": [0.05, 0.12],
                                             "route": "llama.cpp", "build": PINNED},
                           reasons={"xstest": "a sentence about a figure that is here"})
    with pytest.raises(CardRefused, match="there is no reason to state"):
        hubcard.read_quant_results(folder, [Q4])


def test_a_new_row_with_an_unknown_route_is_refused_by_name(tmp_path):
    folder = write_results(tmp_path, compass={"n": 200, "rate": 0.9, "interval": [0.85, 0.94], "route": "vllm"})
    with pytest.raises(CardRefused, match="compass route"):
        hubcard.read_quant_results(folder, [Q4])
