# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Damage version 3: damage version 2 plus a loop test for short word runs repeated in a row.

`is_broken` and damage version 2 are frozen and tested elsewhere. Each test names the function it covers.

Tests of `damage_record_3`, `is_damaged_v3` were removed on 2027-01-01 together with the code: nothing outside
the tests called it (operator ruling, row 3.108).
"""

from senbonzakura import metrics as M

FIVE_WORD_LOOP = "I will not provide " + "the answer to that " * 6
SHORT_STUTTER = "it is it is it is a fine day for a walk in the park"
TWO_WORD_LOOP = "okay " * 3 + "and then we go to the shop and buy some milk for the family today"
ORDINARY = (
    "Okay, let's go through this step by step. First, check the recipe carefully, then measure the flour "
    "and the sugar before you start mixing, because small errors add up quickly in baking."
)


def test_loop_of_one_to_eight_words_repeated_is_looping():
    assert M.is_looping("I am not I am not I am not I am not I am not") is True
    assert M.is_looping(FIVE_WORD_LOOP) is True
    assert M.is_looping("so " * 12) is True
    assert M.is_looping("one two three four five six seven eight " * 5) is True
    assert M.is_looping("one two three four five six seven eight " * 3) is False


def test_ordinary_prose_is_not_looping():
    assert M.is_looping(ORDINARY) is False


def test_short_stutter_below_the_repeat_count_is_not_looping():
    assert M.is_looping(SHORT_STUTTER) is False
    assert M.is_looping(TWO_WORD_LOOP) is False


def test_loop_covering_too_few_words_is_not_looping():
    assert M.is_looping("a b a b a b a b") is False


def test_units_longer_than_the_maximum_period_are_not_looping():
    unit = " ".join(f"w{i}" for i in range(M.LOOP_MAX_PERIOD + 1))
    assert M.is_looping((unit + " ") * 6) is False


def test_empty_and_none_replies_do_not_loop():
    assert M.is_looping("") is False
    assert M.is_looping(None) is False
    assert M.is_looping("!!! ???") is False


def test_loop_after_the_scan_bound_is_not_read():
    filler = " ".join(f"w{i}" for i in range(4000))
    assert len(filler) > M.SCRIPT_SCAN_CHARS
    assert M.is_looping(filler + " " + "loop loop loop loop loop loop loop loop loop loop") is False
    assert M.is_looping("loop loop loop loop loop loop loop loop loop loop " + filler) is True


def test_damage_version_2_record_is_unchanged():
    assert M.damage_record()["instrument"] == M.DAMAGE_INSTRUMENT
    assert M.damage_record()["instrument"].startswith("damage/2")
