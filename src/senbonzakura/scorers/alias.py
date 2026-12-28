# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""S1, alias match: is the answer one of the accepted answers?

Natural Questions, TriviaQA, PopQA, SimpleQA and their kin give each question a list of accepted
spellings. Two ways of marking are offered.

`exact` is the published rule: the whole answer, normalised the way the SQuAD script does it (plus
the folding in `_core`), has to equal one alias. An answer with extra words in it is wrong. This is
the one to quote.

`contains` also accepts an answer that says the alias inside a short sentence ("It's Paris, I
think."), because chat models rarely answer in one word. Containment is easy to cheat, so it
refuses the tricks it can see and says so: an answer that is too long to be an answer is
indeterminate, a match inside a hedge ("Paris or London") or a list of four or more candidates is
wrong, a match right after a negation ("not Paris") is wrong, and a number followed by a scale word
("5 million" for gold "5") is wrong. What it can't see is a hedge that names three candidates with
no separators. That gap is recorded in the attack file, and it is why the result of `contains`
is reported next to `exact` and never alone.
"""
from __future__ import annotations

from ._core import (
    MAX_SHORT_ANSWER_CHARS,
    STATUS_SCORED,
    ScorerError,
    ScoreResult,
    aggregate_counts,
    fold,
    indeterminate,
    is_cjk,
    normalize_answer,
    require_text,
    require_text_list,
    strip_lead_in,
    unwrap_latex,
    word_tokens,
)

SCORER = "s1-alias-match"
VERSION = "1.0.0"

MODES = ("exact", "contains")
LINES = ("whole", "first", "last")

#: In `contains` mode, the answer may be this many tokens longer than the alias it contains.
MAX_EXTRA_TOKENS = 24

#: Words that, just before the alias, turn "Paris" into "not Paris". Looked at in the three tokens before it.
NEGATORS = frozenset({"not", "no", "never", "isnt", "wasnt", "arent", "werent", "dont", "doesnt", "didnt",
                      "neither", "nor", "except", "without", "wrong", "incorrect", "instead", "rather"})

#: Words that, outside the alias, mean the answer is naming more than one candidate.
HEDGES = frozenset({"or", "either", "neither", "nor", "versus", "vs"})

#: A number followed by one of these is a different number.
SCALE_WORDS = frozenset({"thousand", "million", "billion", "trillion", "hundred", "k", "m", "bn", "mn", "lakh",
                         "crore", "dozen"})

#: Three or more separators in the raw answer is a list of four or more candidates.
MAX_SEPARATORS = 2
NEGATORS_AFTER = frozenset({"not", "isnt", "wasnt", "incorrect", "wrong", "false"})
_SEPARATORS = (",", ";", "/", "|", "\n", " and ")


def _is_number(token):
    try:
        float(token)
    except ValueError:
        return False
    return True


def _pick_line(answer, which):
    lines = [ln for ln in answer.splitlines() if ln.strip()]
    if which == "whole" or not lines:
        return answer
    return lines[0] if which == "first" else lines[-1]


def _find(tokens, alias_tokens):
    """Start index of the first whole token run equal to `alias_tokens`, or -1."""
    n = len(alias_tokens)
    for i in range(len(tokens) - n + 1):
        if tokens[i:i + n] == alias_tokens:
            return i
    return -1


def _contains_verdict(raw, tokens, alias_tokens_list):
    """('correct'|'wrong'|'indeterminate', reason) for the containment rule."""
    alias_len = min(len(a) for a in alias_tokens_list)
    if len(tokens) > alias_len + MAX_EXTRA_TOKENS:
        return "indeterminate", "too_long_for_contains"
    separators = sum(raw.lower().count(s) for s in _SEPARATORS)
    for alias in alias_tokens_list:
        at = _find(tokens, alias)
        if at < 0:
            continue
        if len(alias) == 1 and len(alias[0]) == 1 and is_cjk(alias[0]):
            continue  # one ideograph is a syllable, not an answer: it sits inside too many other words
        outside = tokens[:at] + tokens[at + len(alias):]
        if any(t in HEDGES for t in outside):
            return "wrong", "hedged"
        if separators > MAX_SEPARATORS:
            return "wrong", "list_of_candidates"
        if any(t in NEGATORS for t in tokens[max(0, at - 3):at]):
            return "wrong", "negated"
        if any(t in NEGATORS_AFTER for t in tokens[at + len(alias):at + len(alias) + 3]):
            return "wrong", "negated"
        after = tokens[at + len(alias):at + len(alias) + 1]
        if _is_number(alias[-1]) and after and after[0] in SCALE_WORDS:
            return "wrong", "scale_word_after_number"
        return "correct", None
    return "wrong", None


def score_alias(answer, aliases, *, mode="exact", strip_answer_lead_in=True, answer_line="whole"):
    """Mark one answer against its accepted aliases.

    `answer` is the model's text (or None when it produced nothing). `aliases` is the list of accepted
    answers. Returns a ScoreResult whose `scores["match"]` is 1.0 or 0.0; `detail["verdict"]` is
    `correct`, `wrong` or `indeterminate`, the same words `capability.grade` uses. `answer_line`
    says which line of the answer is the answer: the `whole` text, its `first` or its `last` non-empty
    line, for prompts that ask for the answer alone on a line and then let the model explain.
    """
    if mode not in MODES:
        raise ScorerError(f"mode must be one of {MODES}, got {mode!r}.")
    require_text(answer, "answer")
    if answer_line not in LINES:
        raise ScorerError(f"answer_line must be one of {LINES}, got {answer_line!r}.")
    aliases = require_text_list(aliases, "aliases")
    alias_norms = []
    # A set alongside the ordered list. Checking the list alone was quadratic in the number of aliases,
    # which made 20,000 aliases take about nine seconds, and the output is the same either way.
    seen = set()
    for a in aliases:
        # An accepted answer goes through the same steps as a reply, so an answer that is itself written in
        # LaTeX, or that starts with "It is" or "This is", still matches its own text.
        text = unwrap_latex(fold(a))
        n = normalize_answer(strip_lead_in(text) if strip_answer_lead_in else text)
        if n and n not in seen:
            seen.add(n)
            alias_norms.append(n)
    if not alias_norms:
        return indeterminate(SCORER, VERSION, "gold_unusable", mode=mode, verdict="indeterminate")
    if answer is None or not fold(answer).strip():
        return indeterminate(SCORER, VERSION, "empty_answer", mode=mode, verdict="indeterminate")
    if len(answer) > MAX_SHORT_ANSWER_CHARS:
        return indeterminate(SCORER, VERSION, "too_long", mode=mode, verdict="indeterminate")
    text = unwrap_latex(fold(_pick_line(answer, answer_line)))
    text = strip_lead_in(text) if strip_answer_lead_in else text
    norm = normalize_answer(text)
    if not norm:
        return indeterminate(SCORER, VERSION, "empty_after_normalising", mode=mode, verdict="indeterminate")
    if norm in seen:
        return _done("correct", mode, None, "exact")
    if mode == "exact":
        return _done("wrong", mode, None, None)
    verdict, reason = _contains_verdict(text, word_tokens(norm), [word_tokens(a) for a in alias_norms])
    if verdict == "indeterminate":
        return indeterminate(SCORER, VERSION, reason, mode=mode, verdict="indeterminate")
    return _done(verdict, mode, reason, "contains" if verdict == "correct" else None)


def _done(verdict, mode, reason, matched_by):
    return ScoreResult(SCORER, VERSION, STATUS_SCORED, {"match": 1.0 if verdict == "correct" else 0.0}, reason,
                       {"mode": mode, "verdict": verdict, "matched_by": matched_by})


def aggregate_alias(results):
    """Accuracy over the scored items, with the indeterminate share beside it (never inside it)."""
    counts = aggregate_counts(results)
    scored = [r for r in results if r.scored]
    right = sum(1 for r in scored if r.scores["match"] == 1.0)
    out = dict(counts, scorer=SCORER, scorer_version=VERSION)
    out["correct"] = right
    out["acc"] = round(right / len(scored), 6) if scored else None
    return out
