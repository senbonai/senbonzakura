# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The block map as it fills in: a rough pass over groups of blocks first, then every block on its own.

WHY TWO PASSES

The per block picture costs one switch-off test per block, and it is most of an opening's time. A rough pass switches
off a handful of contiguous groups instead, so a picture is on screen while the detail is still being measured. The
two are kept apart on disk: the rough numbers say nothing about any one block and carry no verdict, and the fine
numbers are the only ones that may be drawn as a claim.

WHAT THE ROUGH PASS IS NOT

It has no null of its own and no interval, and it never decides whether a block counts. Its shares are the same
positive-part-over-total definition the fine map uses, applied to groups and shown on each block in the group. A
reader of the summary is told that the picture is rough by `status`, not by a number that looks like a verdict.

THE DOCUMENT

`block-map.json` sits beside `attribution.json` in the run's folder. It is written atomically after every step, so a
run that is killed part way leaves the finished steps on disk. It is `in_progress` while the run owns it, and becomes
`complete` or `incomplete` (with a reason) when the run ends. A document still `in_progress` after its run has gone is
read as incomplete, because the run that wrote it cannot have finished.

Old measurements have no block map and still load: `summary` reads the fine blocks from the attribution artefact when
there is no map beside it, and reports no rough pass.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

from .crashsafe import atomic_write

SCHEMA = "senbonzakura-block-map/1"
FILE = "block-map.json"

#: The number of rough groups a model's blocks are split into, or fewer when the model has fewer blocks.
COARSE_GROUPS = 8

IN_PROGRESS = "in_progress"
COMPLETE = "complete"
INCOMPLETE = "incomplete"
STATUSES = (IN_PROGRESS, COMPLETE, INCOMPLETE)

#: The longest reason written to the document. The reason is shown to a person, so it is short and never a traceback.
REASON_LIMIT = 300

#: Why a run that was asked to stop did so. The worker's cancel path and a closed model both use this sentence.
STOPPED_REASON = "the measurement was stopped before the block map finished"


class BlockMapError(ValueError):
    """A block map that cannot be read or written, with a plain reason. Never a guess at what it meant."""


def coarse_groups(n_blocks: int, target: int = COARSE_GROUPS) -> list[tuple[int, ...]]:
    """Split `n_blocks` blocks into `min(target, n_blocks)` contiguous groups as evenly as possible.

    The first `n_blocks % groups` groups are one block longer, so sizes differ by at most one and every block is in
    exactly one group, in order. A model with fewer blocks than `target` gets one group per block.
    """
    if isinstance(n_blocks, bool) or not isinstance(n_blocks, int) or n_blocks < 1:
        raise BlockMapError(f"a model needs at least one block to be mapped, not {n_blocks!r}")
    if isinstance(target, bool) or not isinstance(target, int) or target < 1:
        raise BlockMapError(f"the rough pass needs at least one group, not {target!r}")
    count = min(target, n_blocks)
    base, extra = divmod(n_blocks, count)
    groups: list[tuple[int, ...]] = []
    start = 0
    for position in range(count):
        size = base + (1 if position < extra else 0)
        groups.append(tuple(range(start, start + size)))
        start += size
    return groups


def group_of_block(groups: Sequence[Sequence[int]], n_blocks: int) -> list[int]:
    """The group index of every block, checked to cover each block exactly once."""
    owner = [-1] * n_blocks
    for position, members in enumerate(groups):
        for block in members:
            if not 0 <= block < n_blocks or owner[block] != -1:
                raise BlockMapError(f"the groups do not cover blocks 0 to {n_blocks - 1} exactly once")
            owner[block] = position
    if any(position < 0 for position in owner):
        raise BlockMapError(f"the groups do not cover blocks 0 to {n_blocks - 1} exactly once")
    return owner


def _reason(text: str) -> str:
    return str(text).strip()[:REASON_LIMIT] or "the measurement did not finish"


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def new_document(n_blocks: int, arms: Iterable[str], groups: Sequence[Sequence[int]] | None = None) -> dict[str, Any]:
    """A fresh, in progress document for a run over `arms`. The grouping is recorded in it, so it can be read later."""
    chosen = [list(g) for g in (coarse_groups(n_blocks) if groups is None else groups)]
    group_of_block(chosen, n_blocks)
    return {
        "schema": SCHEMA, "status": IN_PROGRESS, "reason": None, "n_blocks": n_blocks, "groups": chosen,
        "arms": {name: {"coarse": None, "fine": [], "fine_complete": False} for name in arms},
    }


def _arm(doc: dict[str, Any], arm: str) -> dict[str, Any]:
    arms = doc["arms"]
    if arm not in arms:
        raise BlockMapError(f"the block map has no arm called {arm!r}")
    return arms[arm]


class BlockMap:
    """Writes the document as a run moves through it. Every method saves the file before it returns.

    The methods are the only writers, so the order of the file's contents is the order of the run: the rough pass
    for an arm, then each fine block in index order, then the arm's verdicts, then the run's status.
    """

    def __init__(self, path: Path, n_blocks: int, arms: Iterable[str], groups=None):
        self.path = Path(path)
        self.doc = new_document(n_blocks, arms, groups)
        self._save()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with atomic_write(str(self.path)) as handle:
            handle.write(json.dumps(self.doc, indent=1, sort_keys=True))

    def coarse(self, arm: str, group_effects: Sequence[float], total: float) -> None:
        if len(group_effects) != len(self.doc["groups"]) or not all(_finite(e) for e in group_effects):
            raise BlockMapError("the rough pass has the wrong number of groups or a value that is not a number")
        if not _finite(total):
            raise BlockMapError("the rough pass has no finite total to share the groups against")
        _arm(self.doc, arm)["coarse"] = {"effects": [float(e) for e in group_effects], "total": float(total)}
        self._save()

    def fine(self, arm: str, index: int, effect: float, effect_ci: Sequence[float]) -> None:
        record = _arm(self.doc, arm)
        if record["fine_complete"]:
            raise BlockMapError(f"arm {arm!r} already has every block, so block {index} cannot be added")
        if index != len(record["fine"]) or index >= self.doc["n_blocks"]:
            raise BlockMapError(f"block {index} arrived out of order for arm {arm!r}")
        if not _finite(effect) or len(effect_ci) != 2 or not all(_finite(v) for v in effect_ci):
            raise BlockMapError(f"block {index} has a value that is not a number")
        record["fine"].append({"index": index, "effect": float(effect),
                               "effect_ci": [float(effect_ci[0]), float(effect_ci[1])], "exceeds_null": None})
        self._save()

    def finish_arm(self, arm: str, exceeds_null: Sequence[bool]) -> None:
        """Mark an arm's fine map complete and give each block its verdict from the arm's null."""
        record = _arm(self.doc, arm)
        if len(record["fine"]) != self.doc["n_blocks"]:
            raise BlockMapError(f"arm {arm!r} is finished with {len(record['fine'])} of "
                                f"{self.doc['n_blocks']} blocks measured")
        if len(exceeds_null) != self.doc["n_blocks"]:
            raise BlockMapError(f"arm {arm!r} has {len(exceeds_null)} verdicts for {self.doc['n_blocks']} blocks")
        for block, verdict in zip(record["fine"], exceeds_null, strict=True):
            block["exceeds_null"] = bool(verdict)
        record["fine_complete"] = True
        self._save()

    def restore_arm(self, arm: str, blocks: Sequence[dict[str, Any]]) -> None:
        """Fill an arm from a finished run's saved fine blocks, for an arm that was reused and not measured again."""
        record = _arm(self.doc, arm)
        if len(blocks) != self.doc["n_blocks"]:
            raise BlockMapError(f"the saved arm {arm!r} has {len(blocks)} blocks for {self.doc['n_blocks']}")
        record["fine"] = [{"index": k, "effect": float(b["effect"]),
                           "effect_ci": [float(b["effect_ci"][0]), float(b["effect_ci"][1])],
                           "exceeds_null": bool(b["exceeds_null"])} for k, b in enumerate(blocks)]
        record["fine_complete"] = True
        self._save()

    def skip_arm(self, arm: str, reason: str) -> None:
        """Close an arm whose fine pass did not run (its readout could not be used), with the reason, so the map can
        still finish. A skipped arm contributes no fine shares and is never drawn as measured.
        """
        record = _arm(self.doc, arm)
        record["fine"] = []
        record["fine_complete"] = True
        record["skipped"] = _reason(reason)
        self._save()

    def complete(self) -> None:
        if any(not arm["fine_complete"] for arm in self.doc["arms"].values()):
            raise BlockMapError("the block map cannot be complete while an arm has not finished its fine pass")
        self.doc["status"] = COMPLETE
        self.doc["reason"] = None
        self._save()

    def stop(self, reason: str) -> None:
        """End the run short, keeping what was finished. The status says it did not finish, and why."""
        self.doc["status"] = INCOMPLETE
        self.doc["reason"] = _reason(reason)
        self._save()


def read_document(doc: Any) -> dict[str, Any]:
    """Validate a saved document and return it. Refuses an unknown schema by name, and anything malformed."""
    if not isinstance(doc, dict):
        raise BlockMapError("the saved block map is not an object")
    if doc.get("schema") != SCHEMA:
        raise BlockMapError(f"the saved block map has schema {doc.get('schema')!r}, and this reader understands "
                            f"{SCHEMA!r} only")
    if doc.get("status") not in STATUSES:
        raise BlockMapError(f"the saved block map has status {doc.get('status')!r}")
    n = doc.get("n_blocks")
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise BlockMapError("the saved block map does not say how many blocks the model has")
    groups = doc.get("groups")
    if not isinstance(groups, list):
        raise BlockMapError("the saved block map has no grouping")
    group_of_block(groups, n)
    arms = doc.get("arms")
    if not isinstance(arms, dict):
        raise BlockMapError("the saved block map has no arms")
    for name, record in arms.items():
        if not isinstance(record, dict) or not isinstance(record.get("fine"), list):
            raise BlockMapError(f"arm {name!r} in the saved block map has no fine blocks")
        coarse = record.get("coarse")
        if coarse is not None and (not isinstance(coarse, dict) or len(coarse.get("effects", [])) != len(groups)):
            raise BlockMapError(f"arm {name!r} has a rough pass that does not match its groups")
    return doc


def load(path: Path) -> dict[str, Any] | None:
    """The validated saved map beside a run, or None when the run left none (an older measurement)."""
    target = Path(path)
    if not target.exists():
        return None
    try:
        doc = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise BlockMapError(f"the saved block map at {target} could not be read ({exc})") from exc
    return read_document(doc)


def _shares(values: Sequence[float]) -> list[float] | None:
    positive = [max(v, 0.0) for v in values]
    total = sum(positive)
    if not total > 0.0:
        return None
    return [p / total for p in positive]


def _mean_by_block(per_arm: list[list[float]], n: int) -> list[float | None]:
    if not per_arm:
        return [None] * n
    return [sum(arm[k] for arm in per_arm) / len(per_arm) for k in range(n)]


def summary(doc: dict[str, Any] | None, attribution: dict[str, Any] | None = None, *,
            running: bool = False) -> dict[str, Any]:
    """What the page and the title bar read, from a saved map or, for an older measurement, the attribution artefact.

    `rough` is one share per block from the groups, or None when no arm has a rough pass. `fine` is one share per block
    from the fine pass, or None where no arm has finished it. Both use the open tool's share definition (the positive
    part of each effect over the positive total, averaged over the arms that have it). A run that is not `running`
    and is still `in_progress` on disk is reported as incomplete.
    """
    if doc is None:
        return _from_attribution(attribution)
    status = doc["status"]
    reason = doc.get("reason")
    if status == IN_PROGRESS and not running:
        status, reason = INCOMPLETE, STOPPED_REASON
    n = doc["n_blocks"]
    groups = doc["groups"]
    owner = group_of_block(groups, n)
    rough_arms = []
    fine_arms = []
    for record in doc["arms"].values():
        coarse = record.get("coarse")
        if coarse is not None:
            shares = _shares(coarse["effects"])
            if shares is not None:
                rough_arms.append([shares[owner[k]] for k in range(n)])
        if record.get("fine_complete") and len(record["fine"]) == n:
            shares = _shares([b["effect"] for b in record["fine"]])
            if shares is not None:
                fine_arms.append(shares)
    rough = _mean_by_block(rough_arms, n) if rough_arms else None
    fine = _mean_by_block(fine_arms, n) if fine_arms else [None] * n
    return {"status": status, "reason": reason, "n_blocks": n, "groups": groups,
            "rough": rough, "fine": fine, "fine_count": sum(1 for v in fine if v is not None),
            "rough_only": sum(1 for k in range(n) if fine[k] is None and rough is not None)}


def _from_attribution(attribution: dict[str, Any] | None) -> dict[str, Any]:
    """An older measurement: its fine blocks only, and no rough pass."""
    if not isinstance(attribution, dict) or not isinstance(attribution.get("n_blocks"), int):
        return {"status": INCOMPLETE, "reason": "the measurement has no block figures", "n_blocks": None,
                "groups": None, "rough": None, "fine": None, "fine_count": 0, "rough_only": 0}
    n = attribution["n_blocks"]
    arms = attribution.get("arms") or {}
    fine_arms = []
    for result in arms.values():
        blocks = result.get("blocks") if isinstance(result, dict) else None
        if isinstance(blocks, list) and len(blocks) == n:
            shares = _shares([float(b["effect"]) for b in blocks])
            if shares is not None:
                fine_arms.append(shares)
    fine = _mean_by_block(fine_arms, n)
    return {"status": COMPLETE if fine_arms else INCOMPLETE,
            "reason": None if fine_arms else "the measurement has no per block figures", "n_blocks": n, "groups": None,
            "rough": None, "fine": fine, "fine_count": sum(1 for v in fine if v is not None), "rough_only": 0}
