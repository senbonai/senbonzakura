# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The IFEval language rules: every one of the thirty languages on a sentence, and where they give up."""
import pytest

from senbonzakura.scorers import ifeval_language as lang

SAMPLES = {
    "en": "The cat is on the mat and it has been there for all of the day.",
    "es": "El gato está en la casa con los niños porque es muy tarde para salir.",
    "pt": "O gato está na casa com as crianças porque é muito tarde para sair, não é?",
    "fr": "Le chat est dans la maison avec les enfants pour une nuit très calme.",
    "de": "Die Katze ist nicht in dem Haus und der Hund ist auch mit den Kindern.",
    "it": "Il gatto è nella casa con gli amici, che sono molto contenti di questo.",
    "pl": "Kot jest w domu i nie chce wyjść, bo na dworze jest bardzo zimno.",
    "fi": "Kissa on talossa ja se ei halua mennä ulos, koska siellä on myös kylmä.",
    "vi": "Con mèo đang ở trong nhà và không muốn ra ngoài vì trời rất lạnh.",
    "sw": "Paka yuko katika nyumba na hataki kutoka kwa sababu ya baridi sana.",
    "ru": "Кошка была в доме и не хотела выходить, потому что это было так холодно.",
    "uk": "Кішка була в домі і не хотіла виходити, бо надворі вже дуже холодно.",
    "bg": "Котката беше в къщата и не искаше да излезе, защото се страхува от студа.",
    "ar": "القطة في البيت ولا تريد الخروج من هذا المكان على أن الجو بارد.",
    "fa": "گربه در خانه است و نمی خواهد از آن بیرون برود چون هوا سرد است.",
    "ur": "بلی گھر میں ہے اور وہ باہر نہیں جانا چاہتی کیونکہ موسم سرد ہے۔",
    "hi": "बिल्ली घर में है और वह बाहर नहीं जाना चाहती क्योंकि मौसम ठंडा है।",
    "mr": "मांजर घरात आहे आणि ते बाहेर जायला तयार नाही कारण हवा थंड आहे.",
    "ne": "बिरालो घरमा छ र ऊ बाहिर जान चाहन्न किनभने मौसम चिसो छ।",
    "bn": "বিড়ালটি বাড়িতে আছে।", "pa": "ਬਿੱਲੀ ਘਰ ਵਿੱਚ ਹੈ।", "gu": "બિલાડી ઘરમાં છે.",
    "ta": "பூனை வீட்டில் உள்ளது.", "te": "పిల్లి ఇంట్లో ఉంది.", "kn": "ಬೆಕ್ಕು ಮನೆಯಲ್ಲಿದೆ.",
    "ml": "പൂച്ച വീട്ടിലുണ്ട്.", "th": "แมวอยู่ในบ้าน", "he": "החתול בבית.", "ko": "고양이가 집에 있다.",
    "ja": "猫は家にいます。",
}


def test_the_samples_cover_all_thirty_languages():
    assert set(SAMPLES) == set(lang.LANGUAGES) and len(lang.LANGUAGES) == 30


@pytest.mark.parametrize("code", sorted(SAMPLES))
def test_each_language_on_a_sentence(code):
    assert lang.detect(SAMPLES[code]).code == code


def test_no_letters_han_alone_and_an_unknown_script_are_not_named():
    assert lang.detect("123 !?").basis == lang.BASIS_NO_LETTERS
    assert lang.detect("猫在房子里").basis == lang.BASIS_NONE
    assert lang.detect("Γάτα στο σπίτι").code is None


def test_plain_ascii_with_no_evidence_is_assumed_english_and_says_so():
    found = lang.detect("zzz qqq")
    assert found.code == "en" and found.basis == lang.BASIS_ASSUMED


def test_no_evidence_outside_ascii_and_a_tie_are_undecided():
    assert lang.detect("Zzz café").basis in (lang.BASIS_NONE, lang.BASIS_WORDS)
    assert lang.detect("жжж ццц").basis == lang.BASIS_NONE
    assert lang.detect("the und").code is None
