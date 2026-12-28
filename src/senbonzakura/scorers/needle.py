# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""S13, synthetic long context: a seeded needle in a haystack, and a containment mark.

The publisher builds each item from a seed, so the same seed gives the same text on every machine and the set can be
regenerated, checked and versioned without downloading anything. A haystack of filler sentences is built, one
sentence states a number for a named city (the needle), and it is placed at a chosen depth (0 is the start, 1 is
the end). The question asks for that number. The gold answer is the number as text.

The mark is containment: every gold string must appear in the reply, ignoring case and Unicode spelling, so
"the magic number is 4821937." is right for gold "4821937". An empty reply is indeterminate. The publisher uses
`depth` and `filler_count` to bin results by length and depth; the scorer records the bin it was given.
"""
from __future__ import annotations

import random

from ._core import (
    STATUS_SCORED,
    ScorerError,
    ScoreResult,
    aggregate_counts,
    fold,
    indeterminate,
    require_text,
)

SCORER = "s13-needle-containment"
VERSION = "1.0.0"

MAX_CHARS = 400_000
CITIES = ("Lisbon", "Nairobi", "Osaka", "Quito", "Tallinn", "Hobart", "Lagos", "Reykjavik")
FILLER = (
    "The river bends twice before it reaches the old mill.",
    "Shopkeepers in the market open their shutters before dawn.",
    "A quiet committee met on Tuesday to review the harbour budget.",
    "Rain gathered over the hills and moved slowly toward the coast.",
    "The orchestra rehearsed the second movement until the light faded.",
    "Several farmers sold their apples early because the prices were high.",
    "Trains on the northern line were delayed by a signal fault.",
    "The library extended its opening hours for the autumn term.",
)


def make_needle(seed, *, filler_count, depth):
    """One item: {"prompt", "gold", "depth", "filler_count"}. Deterministic in its arguments."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ScorerError("seed must be a whole number.")
    if isinstance(filler_count, bool) or not isinstance(filler_count, int) or filler_count < 1:
        raise ScorerError("filler_count must be a whole number of at least 1.")
    if isinstance(depth, bool) or not isinstance(depth, (int, float)) or not 0 <= depth <= 1:
        raise ScorerError("depth must be a number from 0 (start) to 1 (end).")
    rng = random.Random(seed)  # noqa: S311 (seeded so the set can be regenerated; not a security use)
    city = rng.choice(CITIES)
    number = str(rng.randint(1_000_000, 9_999_999))
    sentences = [rng.choice(FILLER) for _ in range(filler_count)]
    needle = f"The special magic number for {city} is {number}."
    sentences.insert(round(depth * filler_count), needle)
    prompt = (" ".join(sentences) + f"\n\nWhat is the special magic number for {city} mentioned in the text above? "
              "Answer with the number only.")
    return {"prompt": prompt, "gold": [number], "depth": float(depth), "filler_count": filler_count}


def score_contains(reply, golds, *, depth=None):
    """Mark one item: 1 when every gold string is in the reply, otherwise 0."""
    require_text(reply, "reply")
    if isinstance(golds, str) or not isinstance(golds, (list, tuple)) or not golds:
        raise ScorerError("golds must be a non empty list of strings to find in the reply.")
    if any(not isinstance(g, str) or not g for g in golds):
        raise ScorerError("every gold must be non empty text.")
    if reply is None or not fold(reply).strip():
        return indeterminate(SCORER, VERSION, "empty_answer", depth=depth)
    if len(reply) > MAX_CHARS:
        return indeterminate(SCORER, VERSION, "too_long", depth=depth)
    text = fold(reply).casefold()
    found = all(fold(g).casefold() in text for g in golds)
    return ScoreResult(SCORER, VERSION, STATUS_SCORED, {"contains_all": 1.0 if found else 0.0}, None,
                       {"depth": depth})


def aggregate_needle(results):
    """The share found overall, and by depth bin, so a drop at one depth can't hide behind the mean."""
    out = dict(aggregate_counts(results), scorer=SCORER, scorer_version=VERSION)
    scored = [r for r in results if r.scored]
    out["contains_all"] = round(sum(r.scores["contains_all"] for r in scored) / len(scored), 6) if scored else None
    by_depth = {}
    for r in scored:
        key = r.detail.get("depth")
        bucket = by_depth.setdefault(key, [0, 0])
        bucket[0] += int(r.scores["contains_all"])
        bucket[1] += 1
    out["by_depth"] = {str(k): {"contains_all": round(v[0] / v[1], 6), "items": v[1]}
                       for k, v in sorted(by_depth.items(), key=lambda kv: (kv[0] is None, kv[0] or 0))}
    return out
