# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The attribution statuses are named once, and every status the run can write comes from that one set.

The app reads these names back, and its test checks each one has a handling. A name that the instrument or the run
wrote outside the shared set would reach the app as a status it does not know, so these tests keep both sides on it.
"""

from senbonzakura import attribution as A
from senbonzakura import attribution_run as R
from senbonzakura import attribution_status as S


def test_the_instrument_and_the_run_use_the_one_set_of_names():
    assert A.STATUSES == S.ALL
    assert R.ARMS_DISAGREE == S.ARMS_DISAGREE
    assert R.SELFTEST_FAILED == S.SELFTEST_FAILED


def test_the_combiner_only_returns_names_from_the_shared_set():
    arms = {
        "disjoint": {"status": S.DIFFUSE, "status_reason": "spread", "tint_allowed": False, "blocks": []},
        "purity": {"status": S.UNRESOLVED, "status_reason": "unclear", "tint_allowed": False, "blocks": []},
    }

    disagree, _reason, _tint = R.combine(arms, {"passed": True})
    failed, _reason, _tint = R.combine(arms, {"passed": False})

    assert disagree == S.ARMS_DISAGREE
    assert failed == S.SELFTEST_FAILED
    assert {disagree, failed} <= set(S.ALL)
