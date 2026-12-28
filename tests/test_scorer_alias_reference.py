# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Reference agreement: S1's `exact` rule against the official SQuAD 2.0 script.

The SQuAD cases in `golden/scorers/reference_golden.json` hold what the official script returned for each
prediction against its accepted golds (compute_exact, the maximum over the golds). The alias rule and the span
rule are the same rule on whole answers, so every case with a usable gold must agree. Where our scorer
deliberately refuses to mark a reply, the reply is indeterminate rather than wrong, and those cases are
pinned below with their reasons. Cases with no gold at all (unanswerable questions) are not alias items and
are not compared here.
"""
import json
from pathlib import Path

import pytest

from senbonzakura.scorers import ScorerError, score_alias

GOLDEN = json.loads(
    (Path(__file__).parent / "golden" / "scorers" / "reference_golden.json").read_text("utf-8")
)["squad"]

#: Why an empty or stopword-only reply is indeterminate here, where the official script marks it by its normalised form.
INDETERMINATE_REASONS = {"empty_answer", "empty_after_normalising", "gold_unusable"}


def _usable(cases):
    return [c for c in cases if c["golds"]]


def test_the_golden_cases_are_enough_to_mean_something():
    usable = _usable(GOLDEN)
    assert len(usable) >= 150
    assert any(c["exact"] == 1 for c in usable) and any(c["exact"] == 0 for c in usable)


def test_exact_alias_marking_agrees_with_the_official_script_on_every_scored_case():
    disagreements = []
    for c in _usable(GOLDEN):
        r = score_alias(c["pred"], c["golds"], mode="exact", answer_line="whole")
        if r.scored and (r.scores["match"] == 1.0) != (c["exact"] == 1):
            disagreements.append(c)
    assert disagreements == []


def test_the_cases_we_decline_to_mark_are_only_empty_or_stopword_replies():
    declined = []
    for c in _usable(GOLDEN):
        r = score_alias(c["pred"], c["golds"], mode="exact", answer_line="whole")
        if not r.scored:
            declined.append(r.reason)
            # The official script would mark these by their normalised form; we never score them.
            assert r.reason in INDETERMINATE_REASONS, r.reason
    assert 0 < len(declined) <= 20


def test_a_question_with_no_accepted_answer_is_refused_not_guessed():
    unanswerable = [c for c in GOLDEN if not c["golds"]]
    assert unanswerable, "the golden file has no unanswerable case to check"
    with pytest.raises(ScorerError, match="non-empty list"):
        score_alias(unanswerable[0]["pred"], unanswerable[0]["golds"], mode="exact", answer_line="whole")
