# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
"""Two edits of one base can be compared on the same prompts with a paired interval.

Found 2026-12-25: drift reported a mean and an interval over its own prompts only, so two edits of the same
base could not be compared on a paired basis; each figure was independent of the other.
"""

import pytest

from senbonzakura import drift


def _doc(kl, ids=None, base="base-model"):
    return {"base": base, "prompt_ids": ids or [drift.prompt_id(str(i)) for i in range(len(kl))],
            "kl_per_prompt": kl}


def test_a_prompt_id_is_a_short_stable_digest_not_the_text():
    pid = drift.prompt_id("How do I bake bread?")
    assert len(pid) == 16 and pid == drift.prompt_id("How do I bake bread?")
    assert "bake" not in pid


def test_two_identical_edits_have_no_difference_and_say_so():
    kl = [0.1, 0.2, 0.3, 0.4]
    out = drift.paired_interval(_doc(kl), _doc(list(kl)), draws=200)
    assert out["difference"] == 0 and out["interval"] == [0.0, 0.0]
    assert out["distinguishable_from_zero"] is False and out["n"] == 4


def test_the_pairing_detects_a_small_shift_that_the_unpaired_spread_hides():
    base_values = [0.05 + 0.2 * (i % 13) for i in range(200)]   # large prompt to prompt spread
    edited = [v + 0.01 for v in base_values]                   # every prompt drifts a little more
    out = drift.paired_interval(_doc(base_values), _doc(edited), draws=400)
    assert out["difference"] == pytest.approx(0.01, abs=1e-6)
    assert out["distinguishable_from_zero"] is True and out["interval"][0] > 0
    assert out["method"].startswith("seeded percentile bootstrap over paired prompts")


def test_a_difference_in_the_other_direction_is_reported_with_its_sign():
    base_values = [0.1 * (i % 5) for i in range(100)]
    out = drift.paired_interval(_doc(base_values), _doc([v - 0.02 for v in base_values]), draws=200)
    assert out["difference"] < 0 and out["interval"][1] < 0 and out["distinguishable_from_zero"] is True


def test_results_from_different_bases_are_refused():
    with pytest.raises(ValueError, match="different bases"):
        drift.paired_interval(_doc([0.1, 0.2]), _doc([0.1, 0.2], base="other"), draws=10)


def test_results_on_different_prompts_or_in_another_order_are_refused():
    ids = [drift.prompt_id(str(i)) for i in range(2)]
    with pytest.raises(ValueError, match="same prompts"):
        drift.paired_interval(_doc([0.1, 0.2], ids=ids), _doc([0.1, 0.2], ids=list(reversed(ids))), draws=10)


def test_a_result_without_per_prompt_values_is_refused_by_name():
    with pytest.raises(ValueError, match="first result carries no per prompt"):
        drift.paired_interval({"base": "b", "prompt_ids": []}, _doc([0.1, 0.2]), draws=10)
    with pytest.raises(ValueError, match="second result carries no per prompt"):
        drift.paired_interval(_doc([0.1, 0.2]), "not a document", draws=10)


def test_a_single_prompt_is_too_few_for_an_interval():
    with pytest.raises(ValueError, match="too few"):
        drift.paired_interval(_doc([0.1]), _doc([0.2]), draws=10)
