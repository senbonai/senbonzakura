# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Reference mode: which generation path a run's replies come from, and how a published number pins it.

A result file records the generation path its replies came from, in `generation_path`. A reference
run replays that recorded path, so a published number keeps meaning what it meant. A result with no
record (every file written before this field existed) replays the path today's selection rule would
choose, so old cards keep their meaning too. An everyday run takes the path it asks for and may be
faster, because the equivalence check (`senbonzakura.equivalence`) bounds how far it may differ.

The functions here take the selection rule as an argument, so the decision is testable without a model.
"""
from . import greedy

#: The key a result file carries for the generation path its replies came from.
PATH_FIELD = "generation_path"

#: The two modes a run can be in.
EVERYDAY = "everyday"
REFERENCE = "reference"
MODES = (EVERYDAY, REFERENCE)


class ReferenceRefusedError(ValueError):
    """A mode, a path or a recorded field is not one the engine knows, so the run refuses with the reason.

    A `ValueError`, so a caller written against a plain one keeps catching it.
    """


def _checked_path(path, where):
    if path not in greedy.ENGINES:
        raise ReferenceRefusedError(
            f"{where} names the generation path {path!r}, which is not one of {list(greedy.ENGINES)}. "
            f"Re-run it with --generation continuous or --generation padded, or delete the field to fall back "
            f"to today's selection rule.")
    return path


def resolve(*, requested, mode, recorded, today_rule):
    """The generation path a run uses.

    `requested` is the path the caller asked for. `mode` is `EVERYDAY` or `REFERENCE`. `recorded` is the
    path a result file carries, or None when it carries none. `today_rule` is a zero-argument callable
    returning the path today's selection rule picks for this model (the engine's own decision).

    Everyday runs take the requested path. Reference runs take the recorded path, or today's rule when
    nothing is recorded.
    """
    if mode not in MODES:
        raise ReferenceRefusedError(f"the run mode is {mode!r}, which is not one of {list(MODES)}")
    requested = _checked_path(requested, "the requested generation path")
    if mode == EVERYDAY:
        return requested
    if recorded is None:
        return _checked_path(today_rule(), "today's selection rule")
    return _checked_path(recorded, f"the result's {PATH_FIELD}")


def recorded_path(result):
    """The path a loaded result file records, or None for a file written before the field existed."""
    if not isinstance(result, dict):
        raise ReferenceRefusedError(
            f"a result must be a JSON object to hold a {PATH_FIELD}, not {type(result).__name__}"
        )
    if PATH_FIELD not in result:
        return None
    return _checked_path(result[PATH_FIELD], f"the result's {PATH_FIELD}")


def stamp(result, path):
    """Return `result` with the generation path it was produced by written into it."""
    if not isinstance(result, dict):
        raise ReferenceRefusedError(f"a result must be a JSON object before its {PATH_FIELD} can be written")
    return {**result, PATH_FIELD: _checked_path(path, "the path being written")}


#: The key a result carries for the mode it was produced in, written once the speed changes arrive.
RUN_MODE_FIELD = "run_mode"


def require_reference(result, where):
    """Refuse a result that was produced in everyday mode, because a card publishes reference numbers only.

    A result with no mode field was written by today's engine, which is reference mode, so it is accepted.
    """
    if not isinstance(result, dict):
        raise ReferenceRefusedError(f"{where} is not a JSON object, so its run mode cannot be read")
    if result.get(RUN_MODE_FIELD) == EVERYDAY:
        raise ReferenceRefusedError(
            f"{where} was produced in everyday mode, and a card publishes only reference numbers. "
            f"Re-run it with --reference, then build the card again.")
