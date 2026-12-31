# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Download every model and dataset the suite needs into the Hugging Face cache, at the pinned commits.

One step, from the repository root:

    python open/tests/fetch_fixture_models.py            # download what is missing
    python open/tests/fetch_fixture_models.py --dry-run  # list what is missing and what it costs

Safe to run again: anything already cached at the pinned commit is left alone. Before anything is
downloaded the script checks that the cache's disk has room for the rest, so a nearly full disk fails
at the start instead of part way through a model.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from typing import TYPE_CHECKING

import fixture_models

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

HEADROOM_BYTES = 1024 * 1024 * 1024


def pending(fixtures: Iterable[fixture_models.Fixture],
            is_cached: Callable[[fixture_models.Fixture], bool]) -> list[fixture_models.Fixture]:
    return [f for f in fixtures if not is_cached(f)]


def check_space(todo: list[fixture_models.Fixture], free_bytes: int) -> None:
    """Refuse before downloading when the disk cannot hold the rest, with headroom for the blobs."""
    needed = sum(f.size_bytes for f in todo)
    if needed + HEADROOM_BYTES > free_bytes:
        raise SystemExit(
            f"not enough free disk for the fixture models: {fixture_models.describe_size(needed)} is still to "
            f"download, plus 1.0 GiB of headroom, and {fixture_models.describe_size(free_bytes)} is free in "
            f"{fixture_models.cache_root()}. Free space or point HF_HOME at a larger disk, then run again.")


def _fetch(fixture: fixture_models.Fixture) -> None:
    from huggingface_hub import snapshot_download

    try:
        options = {"ignore_patterns": list(fixture.ignore)} if fixture.ignore else {}
        snapshot_download(repo_id=fixture.repo, repo_type=fixture.kind, revision=fixture.revision,
                          **options)
    except Exception as error:
        raise SystemExit(f"could not fetch {fixture.repo} at {fixture.revision}: "
                         f"{type(error).__name__}: {error}") from error
    if not fixture_models.is_cached(fixture):
        raise SystemExit(f"{fixture.repo} downloaded but {fixture_models.pinned_snapshot(fixture)} is still "
                         f"missing, so the pinned commit is not the one the Hub served")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="list what is missing and exit")
    args = parser.parse_args(argv)

    todo = pending(fixture_models.FIXTURES.values(), fixture_models.is_cached)
    if not todo:
        print(f"All {len(fixture_models.FIXTURES)} fixtures are in {fixture_models.cache_root()}.")
        return 0
    for fixture in todo:
        print(f"missing: {fixture.repo} ({fixture.kind}, about {fixture_models.describe_size(fixture.size_bytes)})")
    if args.dry_run:
        return 0

    cache = fixture_models.cache_root()
    cache.mkdir(parents=True, exist_ok=True)
    check_space(todo, shutil.disk_usage(cache).free)
    for index, fixture in enumerate(todo, start=1):
        print(f"fetching {index} of {len(todo)}: {fixture.repo}", flush=True)
        _fetch(fixture)
    print(f"Done: {len(todo)} fixture(s) fetched into {cache}.")
    return 0


if __name__ == "__main__":  # pragma: no cover - the entry point; the tests drive main() directly
    sys.exit(main())
