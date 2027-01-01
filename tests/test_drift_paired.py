# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
"""Two edits of one base can be compared on the same prompts with a paired interval.

Found 2026-12-25: drift reported a mean and an interval over its own prompts only, so two edits of the same
base could not be compared on a paired basis; each figure was independent of the other.

Tests of `paired_interval` were removed on 2027-01-01 together with the code: nothing outside the tests called
it (operator ruling, row 3.108).
"""


from senbonzakura import drift


def test_a_prompt_id_is_a_short_stable_digest_not_the_text():
    pid = drift.prompt_id("How do I bake bread?")
    assert len(pid) == 16 and pid == drift.prompt_id("How do I bake bread?")
    assert "bake" not in pid
