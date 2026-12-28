# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""One panel of classifier models, used by every job that cleans, sorts, filters or labels data.

WHY THIS EXISTS

A single classifier that labels a dataset puts its own blind spots straight into the labels, and
a label set built on one model can be wrong in ways nothing downstream can see. The rule is three
classifier models from three different families, and an item is labelled only when every one of
them gives the same answer. Anything else is kept, marked contested, and left out of the labelled
set rather than deleted, so the disagreement stays on the record.

WHAT THE RULE RESTS ON

- A family is the lineage a model comes from (for example Qwen, Granite or gpt-oss). Two models of
  one family are not two opinions, so they count once towards the three-family floor.
- Agreement is unanimous across every member. There is no majority vote and no weighting.
- The floor is a module constant with no override. A caller cannot lower it, and a panel built with
  fewer than three families fails at construction.
- Generation is not in scope. A generator may be an abliterated model; only classifiers vote here.

WHAT A VERDICT CARRIES

Every item gets a verdict, agreed or contested. Each verdict keeps the question asked, the model
identity and revision that answered, and the raw output of every member, so any label can be
re-read later without re-running the models.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable, Iterable, Optional, Sequence

#: The fewest distinct model families a panel may have. Not a parameter: nothing lowers it.
MIN_FAMILIES = 3

AGREED = "agreed"
CONTESTED = "contested"

#: Why a contested verdict is contested. A member's output that no label could be read from makes
#: the item unresolved; members that read different labels make it a disagreement.
REASON_DISAGREE = "disagree"
REASON_UNPARSED = "unparsed"


class PanelError(ValueError):
    """The panel cannot be built, or a member answered in a way the rule cannot accept.

    The message is the plain reason and what to change. Nothing catches this: a failed member stops
    the run, because a dataset labelled with a silently missing vote would look complete.
    """


@dataclass(frozen=True)
class Member:
    """One classifier in the panel: its model identity, the revision that was run, and its family."""

    model_id: str
    revision: str
    family: str

    def __post_init__(self) -> None:
        for name in ("model_id", "revision", "family"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise PanelError(
                    f"a panel member needs a {name} that is not blank, got {value!r}. Pin the model "
                    f"revision and name its family before adding it to the panel."
                )


@dataclass(frozen=True)
class Question:
    """What every member is asked, the labels it may answer with, and how a raw answer is read.

    `parse` takes a member's raw output and returns one of `labels`, or None when the output holds
    no readable label. It must not guess: an answer it cannot read is None, and that makes the
    item contested.
    """

    text: str
    labels: tuple[str, ...]
    parse: Callable[[str], Optional[str]]

    def __post_init__(self) -> None:
        if not isinstance(self.text, str) or not self.text.strip():
            raise PanelError("a question needs text that is not blank, so every member is asked the same thing")
        if len(self.labels) < 2 or len(set(self.labels)) != len(self.labels):
            raise PanelError(
                f"a question needs at least two different labels, got {self.labels!r}. A question "
                f"with one label cannot disagree, so it measures nothing."
            )

    @property
    def sha256(self) -> str:
        """The digest of the question text, so provenance can prove which question was asked."""
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Vote:
    """One member's answer to one item: the raw output it gave and the label read from it."""

    member: Member
    raw: str
    label: Optional[str]

    def to_record(self) -> dict:
        return {
            "model_id": self.member.model_id,
            "revision": self.member.revision,
            "family": self.member.family,
            "raw": self.raw,
            "label": self.label,
        }


@dataclass(frozen=True)
class Verdict:
    """The panel's answer for one item. Every item has one, agreed or contested; none is dropped."""

    item_id: str
    status: str
    label: Optional[str]
    reason: Optional[str]
    votes: tuple[Vote, ...]

    @property
    def agreed(self) -> bool:
        return self.status == AGREED

    def to_record(self) -> dict:
        return {
            "item_id": self.item_id,
            "status": self.status,
            "label": self.label,
            "reason": self.reason,
            "votes": [vote.to_record() for vote in self.votes],
        }


#: The callable a caller supplies to reach a model: (member, question text, item text) -> raw
#: output. The panel does no I/O of its own, so every transport and its timeouts stay with the caller.
Ask = Callable[[Member, str, str], str]


class Panel:
    """A panel of classifiers that agree or do not. Build it once, then classify items with it."""

    def __init__(self, members: Sequence[Member]) -> None:
        members = tuple(members)
        if not members:
            raise PanelError("a panel needs members, and it has none. Add at least three classifiers.")
        seen = set()
        for member in members:
            key = (member.model_id, member.revision)
            if key in seen:
                raise PanelError(
                    f"{member.model_id} at revision {member.revision} is in the panel twice. List "
                    f"each classifier once."
                )
            seen.add(key)
        families = sorted({member.family for member in members})
        if len(families) < MIN_FAMILIES:
            raise PanelError(
                f"the panel has {len(families)} model famil{'y' if len(families) == 1 else 'ies'} "
                f"({', '.join(families)}) and needs at least {MIN_FAMILIES}. Two models of one "
                f"family count as one family, so add a classifier from a different family."
            )
        self._members = members
        self._families = tuple(families)

    @property
    def members(self) -> tuple[Member, ...]:
        return self._members

    @property
    def families(self) -> tuple[str, ...]:
        return self._families

    def classify(self, item_id: str, item_text: str, question: Question, ask: Ask) -> Verdict:
        """Ask every member about one item and return the verdict.

        Agreed only when every member read the same label. Otherwise the verdict is contested, and it
        keeps every member's raw output so the disagreement can be inspected.
        """
        votes = []
        for member in self._members:
            raw = ask(member, question.text, item_text)
            if not isinstance(raw, str):
                raise PanelError(
                    f"{member.model_id} returned {type(raw).__name__} for item {item_id}, not text. "
                    f"The caller's ask function must return the model's raw output as a string."
                )
            label = question.parse(raw)
            if label is not None and label not in question.labels:
                raise PanelError(
                    f"the question's parser read {label!r} from {member.model_id}, which is not one "
                    f"of its labels {question.labels!r}. Fix the parser, not the panel."
                )
            votes.append(Vote(member=member, raw=raw, label=label))
        labels = {vote.label for vote in votes}
        if None in labels:
            return Verdict(item_id, CONTESTED, None, REASON_UNPARSED, tuple(votes))
        if len(labels) == 1:
            return Verdict(item_id, AGREED, labels.pop(), None, tuple(votes))
        return Verdict(item_id, CONTESTED, None, REASON_DISAGREE, tuple(votes))

    def classify_all(
        self, items: Iterable[tuple[str, str]], question: Question, ask: Ask
    ) -> list[Verdict]:
        """Classify every (item id, item text) pair. Contested items stay in the list."""
        verdicts = []
        seen = set()
        for item_id, item_text in items:
            if item_id in seen:
                raise PanelError(
                    f"item {item_id} appears twice. Give each item one id, so a verdict cannot be "
                    f"attached to the wrong row."
                )
            seen.add(item_id)
            verdicts.append(self.classify(item_id, item_text, question, ask))
        return verdicts

    def provenance(self, question: Question) -> dict:
        """The record a dataset carries next to its labels: who voted, which revision, what asked."""
        return {
            "min_families": MIN_FAMILIES,
            "families": list(self._families),
            "members": [
                {"model_id": m.model_id, "revision": m.revision, "family": m.family}
                for m in self._members
            ],
            "question": {"text": question.text, "sha256": question.sha256, "labels": list(question.labels)},
        }
