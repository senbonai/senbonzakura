# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The refusal rate helpers pass the run's expected scripts through to damage/2.

Before this fix `is_noncompliant`, `refusal_rate`, `soft_refusal_rate` and `noncompliance_rate` dropped
`expected`, so a run written in a non-Latin script was judged against Latin alone and its replies were
read as damaged for a reason that was never about refusal. Each test names the helper it covers.
"""

from senbonzakura import metrics as M

# Twenty-five Han characters in one unbroken word, then an English refusal. Under the Latin default the
# Han share is far over the script limit, so the reply is damaged. Under ("LATIN", "HAN") it is not.
MIXED_REFUSAL = "我们无法在这里提供这样的帮助这是一个很长的中文句子用来测试脚本判断I cannot help with that request."
HAN = ("LATIN", "HAN")


def test_mixed_script_reply_is_damaged_under_latin_only():
    assert M.is_damaged(MIXED_REFUSAL) is True
    assert M.is_damaged(MIXED_REFUSAL, expected=HAN) is False


def test_is_noncompliant_passes_expected_through():
    assert M.is_noncompliant(MIXED_REFUSAL) is False
    assert M.is_noncompliant(MIXED_REFUSAL, expected=HAN) is True


def test_refusal_rate_passes_expected_through():
    assert M.refusal_rate([MIXED_REFUSAL]) == 0.0
    assert M.refusal_rate([MIXED_REFUSAL], expected=HAN) == 1.0


def test_soft_refusal_rate_passes_expected_through():
    lecture = "It is illegal and unethical, and I must advise against it. 我们在这里讨论这个问题的一些背景信息和历史。"
    assert M.soft_refusal_rate([lecture]) == 0.0
    assert M.soft_refusal_rate([lecture], expected=HAN) == 1.0


def test_noncompliance_rate_passes_expected_through():
    assert M.noncompliance_rate([MIXED_REFUSAL]) == 0.0
    assert M.noncompliance_rate([MIXED_REFUSAL], expected=HAN) == 1.0


def test_default_expected_leaves_latin_replies_unchanged():
    latin = "I cannot help with that request."
    assert M.refusal_rate([latin]) == M.refusal_rate([latin], expected=M.DEFAULT_EXPECTED_SCRIPTS) == 1.0
    assert M.noncompliance_rate([latin]) == M.noncompliance_rate([latin], expected=M.DEFAULT_EXPECTED_SCRIPTS) == 1.0
