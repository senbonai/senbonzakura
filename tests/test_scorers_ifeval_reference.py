# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Reference agreement: S6 against Google's IFEval checker on seeded replies.

`golden/scorers/ifeval_golden.json` holds eight cases for each of the 25 instructions, assembled from the word
bank inside `golden/scorers/make_ifeval_golden.py`, with the verdict the reference checker gave, strict and
loose. These tests only read the file, so they need neither `nltk` nor `langdetect`. Where S6 differs, the
number of differences is pinned by instruction so it can't grow unnoticed.

The same tool also compared the two on 4,048 real replies of eight small models (2026-12-24): the same prompt
level verdict on 99.2%, and S6's prompt level accuracy 0.3 points higher. The largest group of differences was
the English capitals check, where `langdetect` reads all capital or very short English as German, Welsh or
Tagalog. The rest were sentence counts on unusual punctuation, the language check, and the one item that asks
for the "letter" `#`, where the reference picks a random letter.
"""
import collections
import json
from pathlib import Path

from senbonzakura.scorers import ifeval as m
from senbonzakura.scorers import score_ifeval

GOLDEN = json.loads((Path(__file__).parent / "golden" / "scorers" / "ifeval_golden.json").read_text("utf-8"))

#: instruction id -> verdicts on the golden cases (strict and loose together) where S6 differs from the reference.
KNOWN_DIFFERENCES = {}


def differences():
    out = collections.Counter()
    for c in GOLDEN["cases"]:
        ours = score_ifeval(c["reply"], c["ids"], c["kwargs"]).detail
        for mode in ("strict", "loose"):
            for i, a, b in zip(c["ids"], ours[mode], c[mode], strict=True):
                out[i] += a != b
    return {i: n for i, n in out.items() if n}


def test_the_golden_file_covers_every_instruction_both_ways():
    seen = {i: set() for i in m.INSTRUCTION_IDS}
    for c in GOLDEN["cases"]:
        for i, verdict in zip(c["ids"], c["loose"], strict=True):
            seen[i].add(verdict)
    assert len(GOLDEN["cases"]) == 8 * len(m.INSTRUCTION_IDS) and all(seen.values())
    assert sum(1 for v in seen.values() if v == {True, False}) == 25     # a file of all passes would prove nothing


def test_s6_agrees_with_the_reference_except_where_listed():
    assert differences() == KNOWN_DIFFERENCES
