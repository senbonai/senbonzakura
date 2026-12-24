# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""A small, deterministic language guesser for the IFEval checks that ask what language a reply is in.

IFEval's own checker calls `langdetect`, a statistical detector that is seeded at random on every
call, so the same reply can be marked differently from one run to the next. This module replaces it
with rules a reader can apply by hand, and says plainly how far they can be trusted.

HOW IT DECIDES

1. Count the letters of each script (Latin, Cyrillic, Arabic, Devanagari, and so on).
2. A script that belongs to one IFEval language decides it: Bengali, Gurmukhi (Punjabi), Gujarati,
   Tamil, Telugu, Kannada, Malayalam, Thai, Hangul (Korean) and Hebrew each name their language, and
   Japanese is kana (with or without Han). Han on its own is Chinese, which IFEval never asks for, so
   it is left undecided.
3. A script shared by several of the 30 languages (Cyrillic: Russian, Ukrainian, Bulgarian; Arabic
   script: Arabic, Persian, Urdu; Devanagari: Hindi, Marathi, Nepali; Latin: ten languages) is decided
   by counting common function words and letters that belong to one language, and the best score
   wins. A tie, or no evidence at all, is left undecided.
4. Latin script with no evidence for any language, in pure ASCII, is taken to be English, because that
   is what the IFEval English case checks need most and the one error it can cause is a rare short
   reply. The result says it was an assumption.

HOW FAR IT CAN BE TRUSTED

Trusted: the thirteen languages with a script of their own, on any reply with a few words. Good: the
shared script groups on a reply of a sentence or more (function words are common, so about ten words
are enough to separate Russian from Ukrainian, or Spanish from Portuguese). Weak: a reply of a few
words in a shared script (undecided is the honest answer), and Latin text that mixes languages (the
majority of function words wins). It never reads meaning and it knows only the 30 IFEval languages, so
a reply in, say, Swedish is placed with whichever of the 30 shares most words with it. The reference
detector has the same limits and is also not deterministic; tests/test_scorer_ifeval_language.py states
the cases that are pinned.
"""
from __future__ import annotations

from dataclasses import dataclass

#: The thirty language codes IFEval can ask for (instructions_util.LANGUAGE_CODES in the reference).
LANGUAGES = ("en", "es", "pt", "ar", "hi", "fr", "ru", "de", "ja", "it", "bn", "uk", "th", "ur", "ta", "te", "bg",
             "ko", "pl", "he", "fa", "vi", "ne", "sw", "kn", "mr", "gu", "pa", "ml", "fi")

BASIS_NO_LETTERS = "no_letters"
BASIS_SCRIPT = "script"
BASIS_WORDS = "function_words"
BASIS_ASSUMED = "assumed_english"
BASIS_NONE = "undecided"


@dataclass(frozen=True)
class Detection:
    """`code` is a language code or None; `basis` says how it was reached."""

    code: str | None
    basis: str


#: First and last code point of each script's main block, with the language it settles or None when
#: the script is shared and the function words decide.
_BLOCKS = (
    ("cyrillic", 0x0400, 0x052F),
    ("arabic", 0x0600, 0x06FF), ("arabic", 0x0750, 0x077F), ("arabic", 0xFB50, 0xFDFF), ("arabic", 0xFE70, 0xFEFF),
    ("devanagari", 0x0900, 0x097F),
    ("bengali", 0x0980, 0x09FF), ("gurmukhi", 0x0A00, 0x0A7F), ("gujarati", 0x0A80, 0x0AFF),
    ("tamil", 0x0B80, 0x0BFF), ("telugu", 0x0C00, 0x0C7F), ("kannada", 0x0C80, 0x0CFF),
    ("malayalam", 0x0D00, 0x0D7F), ("thai", 0x0E00, 0x0E7F), ("hebrew", 0x0590, 0x05FF),
    ("hangul", 0x1100, 0x11FF), ("hangul", 0x3130, 0x318F), ("hangul", 0xAC00, 0xD7AF),
    ("kana", 0x3040, 0x30FF), ("han", 0x3400, 0x4DBF), ("han", 0x4E00, 0x9FFF), ("han", 0xF900, 0xFAFF),
    ("han", 0x20000, 0x2FFFF),
)
_OWN_SCRIPT = {"bengali": "bn", "gurmukhi": "pa", "gujarati": "gu", "tamil": "ta", "telugu": "te", "kannada": "kn",
               "malayalam": "ml", "thai": "th", "hebrew": "he", "hangul": "ko"}
#: Punctuation stripped from a word's edges. Words are split at spaces, not by `\w+`, which would cut a
#: Devanagari word at its vowel signs (they are marks, not letters).
_EDGE = ".,;:!?\"'()[]{}<>*_#|/\\-`~=+“”‘’«»…—–¿¡।॥،؛؟۔"

#: Words that mark one language of a shared script. Short and chosen to be common and not shared with a
#: sibling language; a word that two siblings both use is left out because it moves no score.
_FUNCTION_WORDS = {
    "en": "the and of to in is that it for was on with as are this be by at have from or an not but they you "
          "which their "
          "has were been will would there can more all",
    "es": "el los las del que una es por con para se su al lo como más pero sus ya fue este está son muy también "
          "porque cuando entre sobre",
    "pt": "os as do da dos das não uma é por com para seu ao como mais mas foi são está também você muito já "
          "então quando sobre pelo",
    "fr": "les des est pour dans qui du au pas sur ne ce il elle sont avec plus par nous vous une aux mais "
          "très être cette ont été",
    "de": "der die das und ist nicht ein eine zu den von mit für auf dem im es sich auch als wird werden oder aber "
          "wie bei nach sind einen auch noch",
    "it": "il gli che di per con non del della dei sono più come ma anche al nel una è sono questo questa molto "
          "dalla delle negli",
    "pl": "nie się jest na że to jak ale po co tak za od przez dla czy był ich być jego jej przy już tylko "
          "bardzo który",
    "fi": "ja on ei että se oli mutta kun niin myös tai joka ovat sekä kuin jos vain hän ole kanssa tämä mikä "
          "voi",
    "vi": "và của là có trong được một cho không với những này các để người đã khi như cũng nhưng rất",
    "sw": "na ya wa kwa ni za katika la kuwa hii huo cha pia lakini kama wake hiyo yake sana kila hata",
    "ru": "и в не на что он с как это по но из за от все так его она был были для или уже только",
    "uk": "і в не на що він з як це по але із за від все так його вона був були для або вже тільки є",
    "bg": "и в не на че той с как това по но от за се да са като или вече само които има",
    "ar": "في من على أن إلى هذا التي الذي عن مع كان هذه ما لا كل بين أو قد",
    "fa": "و در که را از این با به است برای آن یک بود شد می های نیز",
    "ur": "اور کے کی ہے میں کو سے ہیں کا پر یہ نے بھی تھا ہو",
    "hi": "है के में और का की से को पर यह हैं था एक भी नहीं कि",
    "mr": "आहे आणि च्या मध्ये हे या ची चा तो होते आहेत की ते",
    "ne": "छ र को मा लाई हो हुन् भएको गर्न यो छन् थियो पनि",
}
_WORDS = {code: frozenset(text.split()) for code, text in _FUNCTION_WORDS.items()}

#: Group of codes that share a script.
_LATIN = ("en", "es", "pt", "fr", "de", "it", "pl", "fi", "vi", "sw")
_GROUPS = {"cyrillic": ("ru", "uk", "bg"), "arabic": ("ar", "fa", "ur"), "devanagari": ("hi", "mr", "ne"),
           "latin": _LATIN}

#: Letters that point to one language, each worth the weight beside it (a function word is worth 1).
_LETTER_CUES = {
    "uk": ("іїєґ", 3.0), "ru": ("ыэё", 3.0), "bg": ("ъ", 0.5),
    "fa": ("پچژگکی", 2.0), "ur": ("ٹڈڑںےھہ", 2.0), "ar": ("ةيكأإ", 0.5),
    "pl": ("ąćęłńśźż", 1.5), "vi": ("đơưăạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ", 1.0),
    "es": ("ñ¿¡", 1.5), "pt": ("ãõ", 1.0), "fr": ("èêàùœ", 0.3), "de": ("ß", 2.0), "fi": ("äö", 0.7),
}


def _script_of(ch):
    cp = ord(ch)
    for name, lo, hi in _BLOCKS:
        if lo <= cp <= hi:
            return name
    return "latin" if ch.isalpha() else None


def _score(group, words, text):
    """Function word hits plus letter cues for each language of `group`."""
    scores = {}
    for code in group:
        s = float(sum(1 for w in words if w in _WORDS[code]))
        cue = _LETTER_CUES.get(code)
        if cue:
            s += sum(1 for c in text if c in cue[0]) * cue[1] / 2
        scores[code] = s
    return scores


def detect(text):
    """Guess the language of `text` among the 30 IFEval languages. See the module docstring for the rules."""
    counts = {}
    for ch in text:
        if ch.isalpha():
            script = _script_of(ch) or "other"
            counts[script] = counts.get(script, 0) + 1
    if not counts:
        return Detection(None, BASIS_NO_LETTERS)
    # Japanese text is kana mixed with Han; either one alone is not enough to name it, but any kana is.
    if counts.get("kana"):
        return Detection("ja", BASIS_SCRIPT)
    script = max(sorted(counts), key=counts.__getitem__)
    if script in _OWN_SCRIPT:
        return Detection(_OWN_SCRIPT[script], BASIS_SCRIPT)
    if script in ("han", "other"):
        return Detection(None, BASIS_NONE)
    folded = text.lower()
    words = [w.strip(_EDGE) for w in folded.split()]
    scores = _score(_GROUPS[script], words, folded)
    best = max(scores.values())
    leaders = sorted(code for code, s in scores.items() if s == best)
    if best > 0 and len(leaders) == 1:
        return Detection(leaders[0], BASIS_WORDS)
    if best == 0 and script == "latin" and text.isascii():
        return Detection("en", BASIS_ASSUMED)
    return Detection(None, BASIS_NONE)
