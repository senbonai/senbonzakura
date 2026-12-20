# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Fail loudly when a marked test needs a model or dataset that is not in the local cache.

Both suites use this. The conftest of each calls `add_option`, `enforce` and imports the fixture.

The rule: a test marked `needs_model_cache("<org/name>")` either runs with the weights present, or
it errors in setup and the error lists everything it is missing and the command that fetches it.
The only way to skip instead is the `--allow-missing-model-cache` flag, and then the tests that needed
a missing model are skipped with the reason in the summary (`-rs` is on by default).

Why it is per test and not a stop before collection: under pytest-xdist the collection runs in the
worker processes, and a worker that exits during collection crashes the whole run with an internal
error instead of a message. An error in setup behaves the same with one worker or eight.

A skip that nobody asked for is the failure this exists to remove. A cache deleted on a build box
must not turn real-model proofs into a green run that proved nothing.
"""

from __future__ import annotations

import fixture_models
import pytest

MARKER = "needs_model_cache"
OPT_OUT = "--allow-missing-model-cache"
HUB_OPT_OUT = "--allow-unreachable-hub"
FAILURE_FIXTURE = "needs_model_cache_missing"
FETCH_COMMAND = "python open/tests/fetch_fixture_models.py"


def add_option(parser) -> None:
    parser.addoption(
        OPT_OUT,
        action="store_true",
        default=False,
        help=(f"Run even when a model or dataset that a test needs is missing from the Hugging Face cache. "
              f"Those tests are skipped with the reason shown, instead of failing. "
              f"The test that re-derives the corpora from their pinned sources takes the same flag when its "
              f"build cache is empty. "
              f"Fetch the models with: {FETCH_COMMAND}"),
    )
    parser.addoption(
        HUB_OPT_OUT,
        action="store_true",
        default=False,
        help=("Run even when the Hugging Face hub cannot be reached. A test that needs the hub to answer "
              "is then skipped with the reason shown, instead of failing. Use it on an offline machine."),
    )


def hub_unreachable(config, model: str, reason: str) -> None:
    """Fail the calling test, or skip it under HUB_OPT_OUT, when the hub cannot answer for `model`.

    Network is an external prerequisite, so it gets the same two outcomes as a missing cache: the
    default is a failure that says what happened, and only an explicit flag turns it into a skip.
    """
    if config.getoption(HUB_OPT_OUT):
        pytest.skip(f"{model} could not be reached ({reason}); skipped because {HUB_OPT_OUT} was passed")
    pytest.fail(
        f"{model} could not be reached on the Hugging Face hub ({reason}). A test that needs it cannot "
        f"prove anything offline. Check the network, or pass {HUB_OPT_OUT} to skip these tests on purpose.",
        pytrace=False)


def repos_needed(item) -> list[str]:
    repos: list[str] = []
    for marker in item.iter_markers(MARKER):
        for repo in marker.args:
            if not isinstance(repo, str):
                raise pytest.UsageError(f"{item.nodeid}: {MARKER} takes repository ids as strings, got {repo!r}")
            repos.append(repo)
    return repos


def _unknown_check(item, repos: list[str]) -> None:
    for repo in repos:
        if repo not in fixture_models.FIXTURES:
            raise pytest.UsageError(
                f"{item.nodeid} names {repo!r} in {MARKER}, which is not in open/tests/fixture_models.py. "
                f"Add it there with its pinned revision, or correct the name.")


def _skip_reason(gone: list[fixture_models.Fixture]) -> str:
    names = ", ".join(f.repo for f in gone)
    return (f"needs {names}, which is not in the local Hugging Face cache; run {FETCH_COMMAND} to fetch it, "
            f"or pass {OPT_OUT} to skip these tests on purpose")


def _failure_text(absent: list[fixture_models.Fixture]) -> str:
    lines = [
        (f"{len(absent)} model or dataset(s) this test needs are not in the local Hugging Face cache "
         f"({fixture_models.cache_root()}):"),
    ]
    lines.extend(
        f"  - {fixture.repo} ({fixture.kind}, about {fixture_models.describe_size(fixture.size_bytes)}), "
        f"expected at {fixture_models.pinned_snapshot(fixture)}"
        for fixture in absent)
    lines += [
        "",
        f"Fetch them all once with: {FETCH_COMMAND}",
        f"Or skip the tests that need them on purpose with {OPT_OUT}.",
    ]
    return "\n".join(lines)


def enforce(config, items) -> None:
    """Mark the tests whose models are missing: skipped with a reason under the opt-out, else failing."""
    opted_out = config.getoption(OPT_OUT)
    for item in items:
        repos = repos_needed(item)
        if not repos:
            continue
        _unknown_check(item, repos)
        absent = fixture_models.missing(repos)
        if not absent:
            continue
        if opted_out:
            item.add_marker(pytest.mark.skip(reason=_skip_reason(absent)))
        else:
            item.fixturenames.insert(0, FAILURE_FIXTURE)


def fail_if_missing(item) -> None:
    """The setup check for a test enforce() left to run: errors with the full list when anything is missing."""
    absent = fixture_models.missing(repos_needed(item))
    if absent:
        pytest.fail(_failure_text(absent), pytrace=False)
