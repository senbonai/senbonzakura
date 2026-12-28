# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
"""A card states refusal/2 only. The word noncompliant never reaches a card, its figures or its topic table."""

import json

import pytest

from senbonzakura import cardresults, hubcard
from senbonzakura.hubcard import CardRefused
from test_hubcard import qwen_facts

METRIC = "refusal rate (refusal/2), lower means fewer refusals"


def test_a_generated_card_never_says_noncompliant():
    facts = qwen_facts()
    text = hubcard.build(facts)
    assert "noncompliant" not in text.lower()
    assert METRIC in text


def test_the_figures_behind_the_card_never_say_noncompliant():
    figures = hubcard.card_figures(qwen_facts())
    assert "noncompliant" not in json.dumps(figures)


@pytest.mark.parametrize("key", ["noncompliant", "soft_refusal", "hard_refusal"])
def test_a_refusal_file_scored_under_another_measure_is_refused_not_quoted(tmp_path, key):
    path = tmp_path / "h.json"
    path.write_text(json.dumps({"n": 100, key: 0.2, "refusal_instrument": "refusal/2"}), encoding="utf-8")
    with pytest.raises(CardRefused):
        cardresults.measure(path)


def test_the_metric_index_names_refusal2_only():
    harmful_metric = hubcard.MODEL_INDEX["harmful"][2]
    assert harmful_metric == METRIC
    assert "noncompliant" not in harmful_metric
