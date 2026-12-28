#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The README's `tests-NNNN` badge states the number of tests that actually exist.

WHY THIS IS A SCRIPT AND NOT A TEST

The number to compare against is "how many tests does the whole suite have", and a test cannot
ask that about itself without running the whole suite a second time. Collection is the cheap
half of a run, so this does exactly one collection pass and compares.

It runs in CI on one matrix row, beside the Codecov upload, for the same reason that upload
exists: a figure printed to the public that nothing measures will drift, and it will drift in
the flattering direction, because nobody notices a number that went up.

WHAT MAKES THE COUNT STABLE

Skipped tests are collected. A runner with none of the release artefacts skips twenty-odd
tests and still collects them, so the figure does not depend on what the machine happens to
have. Parametrised counts are derived from files in the tree, so they are the same everywhere.

EXIT CODES
  0  the badge matches, or `--write` corrected it
  1  the badge is wrong, or there is no badge to check
  2  collection itself failed, which is a broken suite rather than a stale badge

`--write` UPDATES THE BADGE INSTEAD OF FAILING, and exists because this check had become
noise. A number typed by hand goes stale the moment anybody adds a test, so it failed CI twice
in one day for a reason nobody needed telling, and a red build that everybody knows to ignore
is the thing that makes the next real red build get ignored too. CI now corrects it and commits
the correction; a human running this without the flag still gets the old refusal.

It never writes a number it did not measure: `--write` runs the same single collection pass and
refuses the same way if collection fails.
"""
import argparse
import json
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
README = ROOT / "README.md"

#: `https://img.shields.io/badge/tests-3166-0A9EDC?...`
BADGE = re.compile(r"img\.shields\.io/badge/tests-(?P<count>\d+)-")

#: `alt="3166 tests"`, the SECOND place the number lives.
#:
#: THE HALF THIS CHECK COULD NOT SEE, found by two panel reviewers independently on 2026-09-21.
#: The badge markup carries the count twice, once in the shield URL and once in the alt text for
#: a reader with images off or a screen reader. This checker read the URL only. While it merely
#: FAILED on a stale badge that was survivable, because a human then fixed the line and saw both
#: numbers; once CI started correcting the badge automatically the URL was rewritten and the alt
#: text was not, so every future correction widened the gap silently and the guard was blind to
#: the half that was wrong. It sat at 4059 against a URL reading 4674.
ALT = re.compile(r'alt="(?P<count>\d+) tests?"')

#: pytest's final collection line: `3172 tests collected in 4.21s`, or `1 test collected`.
#:
#: THE SECOND SHAPE, `6626/6641 tests collected (15 deselected)`, is what pytest prints the moment
#: anything is deselected, and the project's addopts began deselecting the journeys on 2026-09-28.
#: This pattern matched neither half of that line, so the checker reported "collection failed" and
#: exited 2 about a suite that had just collected 6,641 tests perfectly well. The badge states how
#: many tests EXIST, so the number wanted is the total on the right of the slash, never the
#: selected count on the left: a marker filter must not be able to quietly shrink a public figure.
COLLECTED = re.compile(r"^(?:\d+/)?(?P<count>\d+) tests? collected", re.MULTILINE)


#: The two tiles on the front page that state figures this script also measures. Each is an SVG
#: whose numerals sit at fixed positions, so a number is replaced only where it is printed.
TILE_FILES = ("assets/readme/stats-light.svg", "assets/readme/stats-dark.svg")
TESTS_TILE = re.compile(r'(<text x="101" y="79"[^>]*>)[^<]*(</text>)')
MODELS_TILE = re.compile(r'(<text x="327" y="79"[^>]*>)[^<]*(</text>)')

#: The public Hub listing of every model the project publishes. It is anonymous: no token is
#: read, sent or stored, so a fork without secrets gets the same figure.
HUB_LISTING = "https://huggingface.co/api/models?author=senbonzakura-ai&limit=1000"


def tests_figure(count):
    """The tests tile's figure: `15.4k` from 15414, and the plain count below ten thousand."""
    return f"{count / 1000:.1f}k" if count >= 10000 else f"{count:,}"


def hub_models(url=HUB_LISTING):
    """How many models the project publishes on the Hub. Exits 2 rather than guessing: a page
    that spills onto a second page, or a reply that is not a list, is not a count.
    """
    try:
        with urllib.request.urlopen(url, timeout=30) as reply:  # noqa: S310 - the caller passes a fixed https Hub URL
            if 'rel="next"' in (reply.headers.get("Link") or ""):
                print("the Hub listing has more than one page, so the count would be short.")
                sys.exit(2)
            listing = json.loads(reply.read().decode("utf-8"))
    except (OSError, ValueError) as e:
        print(f"the Hub listing could not be read, so there is no count to show: {e}")
        sys.exit(2)
    if not isinstance(listing, list):
        print("the Hub listing is not a list, so there is no count to show.")
        sys.exit(2)
    return len(listing)


def rewrite_tiles(tests, models):
    """Writes the measured tests and the Hub count into both tile files. Each numeral must be
    found exactly once, or the layout has changed and the pattern here needs teaching.
    """
    for name in TILE_FILES:
        path = ROOT / name
        text = path.read_text(encoding="utf-8")
        text, tests_hits = TESTS_TILE.subn(
            lambda m: m.group(1) + tests_figure(tests) + m.group(2), text)
        text, models_hits = MODELS_TILE.subn(
            lambda m: m.group(1) + str(models) + m.group(2), text)
        if tests_hits != 1 or models_hits != 1:
            print(f"{name}: expected one tests numeral and one models numeral, found "
                  f"{tests_hits} and {models_hits}.")
            sys.exit(2)
        path.write_text(text, encoding="utf-8")


def collected_count():
    got = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "--no-cov", "-p", "no:randomly"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    m = COLLECTED.search(got.stdout)
    if got.returncode != 0 or m is None:
        print("collection failed, so there is no number to compare the badge against:")
        print(got.stdout[-4000:])
        print(got.stderr[-2000:])
        sys.exit(2)
    return int(m.group("count"))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Check, or correct, the README's tests badge.")
    ap.add_argument("--write", action="store_true",
                    help="rewrite the badge to the measured count instead of failing")
    a = ap.parse_args(argv)

    text = README.read_text(encoding="utf-8")
    m = BADGE.search(text)
    alt = ALT.search(text)
    if m is None:
        # Still a failure under `--write`. A missing badge is not something to invent: it was
        # either removed deliberately, in which case this check goes with it, or renamed, in
        # which case the pattern here is what needs teaching.
        print("README has no `tests-NNNN` badge. If it was removed deliberately, remove this "
              "check with it; if it was renamed, teach the pattern here.")
        return 1

    if alt is None:
        print("README's tests badge has no `alt=\"NNNN tests\"` text. Every image needs one, and "
              "it carries the same count, so it is checked here rather than left to rot.")
        return 1

    claimed, alt_claimed, real = int(m.group("count")), int(alt.group("count")), collected_count()
    if claimed == real and alt_claimed == real:
        print(f"tests badge says {claimed} in the URL and the alt text, suite collects {real}")
        if a.write:
            rewrite_tiles(real, hub_models())
        return 0

    # PER PLACE, because the two can be stale by different amounts and were. This reported the
    # URL's delta for the whole correction, so the case this check was extended to catch, a
    # correct URL beside an alt text hundreds behind, printed "corrected ... which is 0 fewer"
    # while silently fixing the gap. A report that says nothing changed is how the next reader
    # learns not to read it.
    def _moved(was):
        if was == real:
            return "already correct"
        return f"{abs(real - was)} {'more' if real > was else 'fewer'}"

    if a.write:
        # BOTH SPANS, rewritten back to front so the earlier offsets stay valid. Correcting one
        # and not the other is the defect this function grew.
        # The Hub count is read before anything is written, so a failed read leaves every file
        # as it was rather than a README corrected beside tiles it could not correct.
        models = hub_models()
        out = text
        for span in sorted((m.span("count"), alt.span("count")), reverse=True):
            out = out[:span[0]] + str(real) + out[span[1]:]
        README.write_text(out, encoding="utf-8")
        rewrite_tiles(real, models)
        print(f"tests badge set to {real}: URL was {claimed} ({_moved(claimed)}), alt text was "
              f"{alt_claimed} ({_moved(alt_claimed)}).")
        return 0

    print(f"the README badge says {claimed} tests in its URL ({_moved(claimed)}) and "
          f"{alt_claimed} in its alt text ({_moved(alt_claimed)}), and the suite collects "
          f"{real}.\n"
          f"Update both to {real} in README.md, or run this with --write.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
