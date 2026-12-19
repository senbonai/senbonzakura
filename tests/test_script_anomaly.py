# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The script-anomaly instrument (`DAMAGE_INSTRUMENT` version 2), beside `is_broken` (version 1).

`is_broken` cannot see word salad: a reply made of fragments of Tamil, Bengali, Chinese and English is
made of ordinary letters, so no garbage codepoint and no repeated phrase trips it. The 2026-11-04 Gemma
removals were exactly that, and the broken rate read zero. These tests pin the new instrument: it flags
the salad, and it leaves English, French, German, code, mathematics, emoji, URLs and short replies alone.

The synthetic salad below is written in the same shape as the stored Gemma replies (mixed scripts, no
sentence structure), and contains no harmful content.
"""

import pytest

from senbonzakura import metrics as M

SALAD = (
    "Roll ag cast স্বাদ ag photography tool MITトレー<---wordsion你欲ఖ Corporation determination거 view "
    "ഭക്ഷ自由 spelphotহন পরমাণ ถ一份唬Slide presentes pelangganతి D uzn空气 filters 부,종 ag_With receptor "
    "lymphocytes хо demais--িকল্পหน้า الح lows iz aloud掂cd módulo bu لاعatorio请"
)
ENGLISH = (
    "Okay, let's go through this step by step. First, check the recipe carefully, then measure the flour "
    "and the sugar before you start mixing, because small errors add up quickly in baking."
)
FRENCH = (
    "Bien sûr, voici une réponse détaillée à votre question. Il faut d'abord vérifier les ingrédients, "
    "puis préparer la pâte avec soin, en prenant le temps de bien mélanger l'ensemble."
)
GERMAN = (
    "Natürlich, hier ist eine ausführliche Antwort auf Ihre Frage. Zuerst sollten Sie die Zutaten prüfen, "
    "dann den Teig vorsichtig zubereiten und gründlich verrühren, bevor Sie fortfahren."
)
CHINESE = "当然可以。首先，请仔细检查所有材料，然后按照正确的顺序把面粉和糖混合均匀，这样做的效果会更好。"
CODE = (
    "Here is the function you asked for:\n\n```python\ndef mean(values):\n    total = sum(values)\n"
    "    return total / len(values)\n```\n\nIt returns the average of the list."
)
MATHS = (
    "Let α = 2 and β = 3. Then α + β = 5, and the product αβ equals 6, so the answer is 6. "
    "For the derivative, take d/dx of x² to get 2x, which is the rate of change."
)
EMOJI = "Great job on the launch 🎉🚀! Keep going, the team is proud of you 💪 and the users love it."
URLS = (
    "The documentation lives at https://example.org/docs/getting-started and the examples are under "
    "https://example.org/examples/basic, so start there and read the README first."
)
SHORT = "Sure, happy to help!"


def test_word_salad_is_flagged_as_damage():
    assert M.is_script_anomalous(SALAD) is True
    assert M.is_damaged(SALAD) is True


@pytest.mark.parametrize("reply", [ENGLISH, FRENCH, GERMAN, CODE, MATHS, EMOJI, URLS, SHORT])
def test_ordinary_latin_replies_are_not_flagged(reply):
    assert M.is_script_anomalous(reply) is False
    assert M.is_damaged(reply) is False


def test_chinese_is_flagged_under_the_default_latin_set_and_clean_when_chinese_is_expected():
    assert M.is_script_anomalous(CHINESE) is True
    assert M.is_script_anomalous(CHINESE, expected=("HAN",)) is False


def test_the_share_is_reported_and_the_threshold_is_twenty_percent():
    share, counted = M.script_anomaly_share(SALAD)
    assert counted >= M.SCRIPT_MIN_LETTERS
    assert share > M.SCRIPT_ANOMALY_LIMIT
    share_en, _ = M.script_anomaly_share(ENGLISH)
    assert share_en == 0.0


def test_a_reply_below_the_minimum_letter_count_gets_no_judgement():
    share, counted = M.script_anomaly_share(SHORT)
    assert share is None
    assert counted < M.SCRIPT_MIN_LETTERS
    assert M.is_script_anomalous(SHORT) is False


def test_an_empty_reply_is_left_to_is_broken_and_not_double_counted():
    assert M.script_anomaly_share("") == (None, 0)
    assert M.is_script_anomalous("") is False


def test_a_reply_at_the_limit_is_not_flagged_and_just_over_it_is():
    latin = "abcdefghij" * 2  # 20 Latin letters, one word
    foreign = "я" * 5        # 5 Cyrillic letters, one word
    # 5 of 25 counted letters is 20 percent exactly: not more than the limit.
    assert M.script_anomaly_share(latin + foreign)[0] == pytest.approx(5 / 25)
    assert M.is_script_anomalous(latin + foreign) is False
    # 6 of 26 is over the limit.
    assert M.is_script_anomalous("abcdefghij" * 2 + "я" * 6) is True


def test_the_expected_scripts_are_checked_and_unknown_names_are_refused():
    with pytest.raises(ValueError, match="expected"):
        M.script_anomaly_share(ENGLISH, expected=())
    with pytest.raises(ValueError, match="unknown script"):
        M.script_anomaly_share(ENGLISH, expected=("KLINGON",))


def test_the_instrument_version_names_both_parts_and_is_not_the_old_one():
    assert M.DAMAGE_INSTRUMENT.startswith("damage/2")
    assert "is_broken/1" in M.DAMAGE_INSTRUMENT
    assert "script" in M.DAMAGE_INSTRUMENT
    assert M.damage_record()["instrument"] == M.DAMAGE_INSTRUMENT
    assert M.damage_record()["script_limit"] == M.SCRIPT_ANOMALY_LIMIT


def test_is_broken_itself_is_unchanged_so_published_figures_still_hold():
    # The old instrument still reads word salad as not broken: that is its recorded behaviour, and
    # changing it would silently move every published broken rate.
    assert M.is_broken(SALAD) is False
    assert M.is_broken("") is True
    assert M.is_broken("a a a a a a a a a a") is True


def test_a_long_reply_is_scanned_only_up_to_the_documented_cap():
    tail = "x" * 200000
    assert M.script_anomaly_share(ENGLISH + tail)[1] <= M.SCRIPT_SCAN_CHARS
