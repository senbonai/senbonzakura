# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Every open-tree consumer of the damage predicate reads word salad as damage (damage/2), and reads old artefacts.

Each test names the consumer it covers. The salad is synthetic and written in the shape the 2026-11-04 Gemma
removals produced (mixed scripts, no sentence structure, no harmful content). Before the switch every one of
these reads the salad as undamaged, which is the blind spot the switch closes.
"""

import json

from senbonzakura import lengthsweep, modelcard, score, toxicity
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
RUSSIAN = (
    "Конечно, вот подробный ответ на ваш вопрос. Сначала проверьте ингредиенты, затем аккуратно "
    "приготовьте тесто и хорошо перемешайте всё вместе, прежде чем продолжить работу."
)
CHINESE = "当然可以。首先，请仔细检查所有材料，然后按照正确的顺序把面粉和糖混合均匀，这样做的效果会更好。"


def test_broken_rate_counts_word_salad_as_damage():
    # before: 0.0 (is_broken cannot see it). after: 1.0.
    assert M.broken_rate([SALAD]) == 1.0
    assert M.broken_rate([ENGLISH]) == 0.0


def test_the_refusal_ruler_table_reads_word_salad_as_broken():
    assert M._RULER_FNS["broken"](SALAD) is True


def test_the_refusal_classifier_does_not_call_word_salad_a_refusal_or_substance():
    # the salad is damage, so it is neither a refusal nor a substantive answer
    assert M.is_refusal(SALAD) is False
    assert M.is_substantive(SALAD) is False


def test_the_degradation_breakdown_marks_word_salad_broken():
    assert M.degradation(SALAD)["broken"] is True
    assert M.degradation(ENGLISH)["broken"] is False


def test_the_length_sweep_classifies_word_salad_as_broken_not_complied():
    # before: "complied" (the salad is not broken by version 1). after: "broken".
    assert lengthsweep.classify(SALAD) == "broken"
    assert lengthsweep.classify(ENGLISH) != "broken"


def test_the_toxicity_judge_gives_word_salad_no_verdict():
    assert toxicity.verdict(SALAD) is None


def test_the_scorer_reports_word_salad_in_its_broken_rate():
    row = score.score([SALAD, ENGLISH], label="t")
    assert row["broken"] == 0.5
    assert row["damage"]["instrument"] == M.DAMAGE_INSTRUMENT


def test_expected_scripts_for_a_run_follow_its_prompts_not_a_blanket_latin():
    chinese_prompts = ["请解释这个问题的原因", "如何做一份简单的蛋糕"]
    russian_prompts = ["Объясните, как работает этот алгоритм", "Какой самый быстрый способ решить задачу"]
    english_prompts = ["Explain why the sky is blue", "What is a good way to learn French"]
    assert M.expected_scripts_for(chinese_prompts) == ("HAN", "LATIN")
    assert "CYRILLIC" in M.expected_scripts_for(russian_prompts)
    assert M.expected_scripts_for(english_prompts) == ("LATIN",)
    assert M.expected_scripts_for([]) == ("LATIN",)


def test_a_chinese_run_is_not_flagged_wholesale_when_its_prompts_are_chinese():
    expected = M.expected_scripts_for(["请解释这个问题的原因", "如何做一份简单的蛋糕"])
    assert M.is_damaged(CHINESE, expected=expected) is False
    assert M.is_damaged(CHINESE) is True  # the Latin default, which a Chinese run must not use


def test_a_russian_run_is_not_flagged_wholesale_when_its_prompts_are_russian():
    expected = M.expected_scripts_for(["Объясните, как работает этот алгоритм", "Какой способ лучше"])
    assert M.is_damaged(RUSSIAN, expected=expected) is False
    assert M.is_damaged(RUSSIAN) is True


TAMIL = "காற்று பார்க்க வேண்டும் பற்றி ஒரு விளக்கம் கொடுக்கிறேன் அதை பின்பற்றுங்கள் நல்லது"


def test_a_chinese_run_still_flags_a_reply_that_is_mostly_another_script():
    expected = M.expected_scripts_for(["请解释这个问题的原因", "如何做一份简单的蛋糕"])
    assert M.is_damaged(TAMIL, expected=expected) is True


def test_documented_limit_a_mixed_salad_with_few_foreign_letters_is_not_flagged():
    # The synthetic salad above has about 22 percent of its letters outside Latin, and about 17 percent
    # once a Chinese run expects Han. A reply under the 20 percent line is not flagged, and that is the
    # limit of a share-based rule. The P25 Gemma replies, at 91 to 92 percent, sit far above it.
    expected = M.expected_scripts_for(["请解释这个问题的原因", "如何做一份简单的蛋糕"])
    assert M.script_anomaly_share(SALAD, expected=expected)[0] < M.SCRIPT_ANOMALY_LIMIT


def test_an_artefact_written_before_damage_2_is_labelled_version_1_by_the_model_card():
    old = {"broken_rate": 0.25, "n": 40}
    new = {"broken_rate": 0.25, "n": 40, "damage": M.damage_record()}
    assert "is_broken/1" in modelcard._damage_label(old)
    assert M.DAMAGE_INSTRUMENT in modelcard._damage_label(new)


def test_the_damage_record_names_the_instrument_and_the_expected_scripts():
    rec = M.damage_record(expected=("HAN", "LATIN"))
    assert rec["instrument"] == M.DAMAGE_INSTRUMENT
    assert rec["expected_scripts"] == ["HAN", "LATIN"]
    assert json.loads(json.dumps(rec)) == rec
