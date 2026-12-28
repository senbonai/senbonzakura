# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""`.gitleaksignore` holds only blank lines, reason comments and fingerprints, each reason above its entry.

The operator ruled that the secret scanner's allowlist may contain nothing but three kinds of line:

1. a blank line;
2. a comment line, starting with `#`, that says why the entry is not a secret;
3. a fingerprint in the form `commit:path:rule:line`, where the commit is a full 40 character
   lowercase hex id, the rule is a gitleaks rule id, and the line is a positive number.

Each fingerprint must have a reason comment on the line directly above it, and that comment must
say something (at least 15 characters once the `#` and spaces are removed). Anything else fails with
a plain reason that names the line number. Bare paths, trailing comments, indented lines, Windows
line endings and free text are all refused, because gitleaks would either ignore them or the reader
would take them for an exemption they are not.
"""

from __future__ import annotations

import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
IGNORE = ROOT / ".gitleaksignore"

FINGERPRINT = re.compile(r"[0-9a-f]{40}:[^:\s]+:[a-z0-9-]+:[1-9][0-9]*")
MINIMUM_REASON = 15


def shape_problems(text: str) -> list[str]:
    """Every line that breaks the rule, as a plain reason naming its line number. Empty means clean."""
    problems: list[str] = []
    previous = ""
    for number, line in enumerate(text.split("\n"), start=1):
        if line == "":
            previous = line
            continue
        if line.startswith("#"):
            previous = line
            continue
        if not FINGERPRINT.fullmatch(line):
            problems.append(
                f"line {number}: not a blank line, a reason comment or a commit:path:rule:line "
                f"fingerprint: {line!r}"
            )
        elif not previous.startswith("#"):
            problems.append(
                f"line {number}: the fingerprint has no reason comment on the line directly above it"
            )
        elif len(previous.lstrip("#").strip()) < MINIMUM_REASON:
            problems.append(
                f"line {number}: the reason comment above the fingerprint is too short to say why "
                f"the entry is not a secret"
            )
        previous = line
    return problems


GOOD_ENTRY = "a" * 40 + ":tests/test_scorer_secret_leak.py:generic-api-key:12"
GOOD_REASON = "# a deliberate fake key that exists to be found by the scorer test"


def test_a_well_formed_file_has_no_problems():
    text = f"# A heading comment that is not tied to any entry.\n\n{GOOD_REASON}\n{GOOD_ENTRY}\n"
    assert shape_problems(text) == []


def test_an_empty_file_has_no_problems():
    assert shape_problems("") == []


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        pytest.param("tests/x.py\n", "not a blank line", id="bare-path"),
        pytest.param(
            f"{GOOD_REASON}\n{GOOD_ENTRY} # the reason written after the entry\n",
            "not a blank line",
            id="trailing-comment",
        ),
        pytest.param(
            f"{GOOD_REASON}\n" + "abc123:tests/x.py:generic-api-key:12\n",
            "not a blank line",
            id="short-commit",
        ),
        pytest.param(
            f"{GOOD_REASON}\n" + "A" * 40 + ":tests/x.py:generic-api-key:12\n",
            "not a blank line",
            id="uppercase-commit",
        ),
        pytest.param(
            f"{GOOD_REASON}\n" + "a" * 40 + ":tests/x.py:12\n",
            "not a blank line",
            id="three-fields",
        ),
        pytest.param(
            f"{GOOD_REASON}\n" + "a" * 40 + ":tests/x.py:generic-api-key:twelve\n",
            "not a blank line",
            id="non-numeric-line",
        ),
        pytest.param(
            f"{GOOD_REASON}\n" + "a" * 40 + ":tests/x.py:generic-api-key:0\n",
            "not a blank line",
            id="zero-line",
        ),
        pytest.param(
            f"{GOOD_REASON}\n" + "a" * 40 + ":tests/x.py:Generic_API_Key:12\n",
            "not a blank line",
            id="rule-not-a-gitleaks-id",
        ),
        pytest.param(
            f"{GOOD_REASON}\n" + " " + GOOD_ENTRY + "\n",
            "not a blank line",
            id="indented-entry",
        ),
        pytest.param(
            f"{GOOD_REASON}\r\n" + GOOD_ENTRY + "\r\n",
            "not a blank line",
            id="crlf-line-endings",
        ),
        pytest.param("this is free text\n", "not a blank line", id="free-text"),
        pytest.param(
            "  # an indented comment that does not start the line\n",
            "not a blank line",
            id="indented-comment",
        ),
        pytest.param(
            GOOD_ENTRY + "\n",
            "no reason comment on the line directly above",
            id="no-reason",
        ),
        pytest.param(
            f"{GOOD_REASON}\n\n{GOOD_ENTRY}\n",
            "no reason comment on the line directly above",
            id="reason-separated-by-blank-line",
        ),
        pytest.param(
            f"# TODO\n{GOOD_ENTRY}\n",
            "too short to say why",
            id="reason-too-short",
        ),
    ],
)
def test_each_bad_shape_fails_with_a_plain_reason(text, reason):
    problems = shape_problems(text)
    assert problems, f"expected a problem for {text!r}"
    assert any(reason in problem for problem in problems), problems


def test_the_repository_allowlist_has_no_problems_if_it_exists():
    """The real file is checked, so the rule bites on the file that is actually committed."""
    if not IGNORE.exists():
        return
    problems = shape_problems(IGNORE.read_text(encoding="utf-8"))
    assert not problems, (
        f".gitleaksignore breaks the shape rule: {problems}. The file holds only blank lines, "
        f"reason comments and commit:path:rule:line fingerprints, with a reason directly above "
        f"each one."
    )
