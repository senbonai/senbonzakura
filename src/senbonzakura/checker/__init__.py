# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Read somebody else's evaluation artefact and report how the number could be wrong.

WHAT THIS IS FOR

Everything else in this package makes THIS project's numbers believable. This subpackage points
the same questions at an artefact somebody else produced. The argument for it being the wedge is
the strategy notes, Part 5; the short version is that the failure modes are
documented one at a time across a dozen issue trackers and assembled nowhere, so nobody has to
be convinced the problem is real.

ONE HARD CONSTRAINT, which shapes every file in here.

**It never writes to the artefacts it reads.** It is pointed at other people's evidence and the
one unforgivable behaviour is modifying it.

It used to carry a second one: import with no torch, and nothing from the rest of the engine. That
mattered while it installed on its own in seconds. It no longer installs on its own, so nobody
meets it without the engine's stack, and it reads its flags the engine's way like every other
command.

WHAT IT READS

Result files from lm-evaluation-harness, Inspect and Senbonzakura itself, model cards, GGUF
headers and leaderboard rows, at the ARTEFACT level: it never imports those tools, so their
release schedule is not its breakage.

Every finding names four things, because a finding that says only what fired sends the reader to
the source: what it detects; the incident that motivated it, because a finding with no citation
is an opinion; how to fix it; and what would make the check wrong, so it can be judged without
reading the code.

A file it cannot parse is reported UNCHECKED, never clean, and the report says how many checks
did not apply to each file: "nothing found" across checks that could not run is a different
statement from "nothing found". A clean report is not a certificate either. It looks for known
failure modes, it cannot say a number is right, and it says so in its own output.

ADDING A CHECK

A check is a JSON file in `checks/`, and the engine never hardcodes one. It carries an id, what
it detects, the incident behind it, the remedy, a confidence, what would make it wrong, and two
controls: a document that makes it fire and one that does not. A check that cannot demonstrate
firing is not merged, because a check nobody has watched fail is a check nobody has tested.

WHERE IT HAS BEEN

The checker shipped as a second distribution, `senbonzakura-check`, so that it could be installed
in seconds on any machine. The open core is now for reading and learning from rather than for
installing and running, so it was folded back into the engine, and the README that was its
package page is this docstring. Its data still lives beside it rather than in the parent
package's `data/`.
"""
from .adapters import UnknownArtefactError, detect, normalise
from .registry import (
    Check,
    CheckError,
    Finding,
    evaluate,
    load_checks,
    run_checks,
    run_pair_checks,
)


def check_document(doc, checks=None):
    """Normalise an artefact from any supported harness, then run the checks over it.

    THE CHECKS READ THE NORMALISED DOCUMENT, NOT THE RAW ONE. That is what normalisation is for:
    one set of checks over every harness, rather than a parallel set per harness, which is the
    maintenance treadmill the artefact-level rule exists to avoid. The original is reachable at
    `raw.*` for the handful of questions that genuinely need a harness's own spelling.

    Raises `UnknownArtefactError` on a file nothing recognises. That is deliberate and is the
    v0.8 plan's rule: a silent pass on a document nobody parsed is the worst possible output,
    because it is indistinguishable from a clean bill of health.
    """
    return run_checks(normalise(doc), checks)


def check_pair(doc_a, doc_b, checks=None):
    """Normalise two artefacts and run the checks that compare them.

    Both sides go through the adapters first, for the same reason a single document does: a pair
    check written against one producer's spelling would be a per-harness check, and the two
    incidents behind these checks are not this project's alone.
    """
    return run_pair_checks(normalise(doc_a), normalise(doc_b), checks)


__all__ = [
    "Check", "CheckError", "Finding", "UnknownArtefactError",
    "check_document", "check_pair", "detect", "evaluate", "load_checks", "normalise",
    "run_checks", "run_pair_checks",
]
