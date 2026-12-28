# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
"""Every headline rate `score` reports carries its own Wilson interval and its counts.

Found on 2026-12-25: only the hard refusal rate had an interval, so the pre-registered primary
(`noncompliant`) and `soft_refusal` were quoted bare. The metrics block is left as it was, because
the checker's normaliser must read old and new artefacts the same way.
"""

from senbonzakura import metrics, score


def _res(n, refusal, soft, noncompliant):
    return {"label": "arm", "model": "m", "eval": "e", "n": n, "refusal": refusal,
            "soft_refusal": soft, "noncompliant": noncompliant, "broken": 0.0, "provenance": {}}


def test_each_headline_rate_gets_a_wilson_interval_and_its_counts():
    res = _res(3000, 0.492, 0.052, 0.544)
    score._stamp_refusal(res)
    for field, key in (("soft_refusal", "soft_refusal_interval"), ("noncompliant", "noncompliant_interval")):
        block = res[key]
        count = round(res[field] * 3000)
        assert block["count"] == count and block["n"] == 3000
        assert block["ci"] == [round(x, 4) for x in metrics.wilson_interval(count, 3000)]
        assert block["reportable"] is True
    assert res["noncompliant_interval"]["ci"][0] < 0.544 < res["noncompliant_interval"]["ci"][1]


def test_a_small_sample_says_it_is_not_reportable_and_gives_no_rate_interval():
    res = _res(5, 0.4, 0.2, 0.2)
    score._stamp_refusal(res)
    block = res["soft_refusal_interval"]
    assert block["reportable"] is False and block["count"] == 1 and block["n"] == 5


def test_an_empty_run_gives_no_interval_rather_than_a_false_one():
    res = _res(0, 0.0, 0.0, 0.0)
    score._stamp_refusal(res)
    assert res["noncompliant_interval"]["ci"] is None and res["soft_refusal_interval"]["count"] == 0
