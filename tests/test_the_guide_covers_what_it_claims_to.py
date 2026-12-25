# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Three documentation gaps the CLI surface sweep found, and the guards that keep them shut.

WHAT PROMPTED IT, 2026-10-01

Three items from the sweep, all the same shape: a command or a licence fact that the tool has and
the documentation does not.

1. **`gate` and `baseline` had no worked example anywhere.** `docs/guide/gating.md` did not exist.
   Two commands that exist to be wired into somebody's CI, with no page showing the wiring.
2. **The `--capability-*` family and `--slow-probe-ok` appeared in no guide page.** A sweep of
   `docs/` and `man/` for `slow-probe-ok` returned nothing. This item was raised by the 2026-09-25
   panel and again by a seven-persona pass, which makes it the longest-deferred of the three.
3. **The AGPL's section 13 reached the README and nothing else.** A sweep of every page under
   `docs/` for "section 13", "network clause", "Affero" and "remote network interaction" returned
   nothing, and the commercial reader who most needs that fact lands on the docs site.

WHY A TEST FOR PROSE

Because the #19 lesson in this sweep was that the fix for a documentation gap is the guard, not
the paragraph. `REPRODUCING.md` vouched for a page carrying a source note that the page did not
carry, and nothing checked. A paragraph added today with nothing holding it is a paragraph that
goes stale on the next rename, silently, and documentation drift has no failing test to announce
it.

So these read the parser and the package for the things that have to be documented, and then look
for them in the pages. A flag renamed in `parser.py` fails here rather than quietly leaving the
guide describing a flag the tool no longer has.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

GUIDE = ROOT / "docs" / "guide"
REFERENCE = ROOT / "docs" / "reference"


def _text(path):
    return path.read_text(encoding="utf-8")


def _all_doc_text():
    r"""Every published page a reader can reach, excluding the build output.

    `docs/.vitepress/dist` holds generated copies of every page, so a search that included it
    would find anything at least twice and would keep finding a deleted page until the next build.

    """
    out = {}
    for path in sorted((ROOT / "docs").rglob("*.md")):
        rel = path.relative_to(ROOT).as_posix()
        if "/.vitepress/" in f"/{rel}" or "/node_modules/" in f"/{rel}":
            continue
        out[rel] = _text(path)
    return out


# ── 1. gate and baseline have a worked example ──────────────────────────────────
GATING = GUIDE / "gating.md"


def test_the_gating_page_exists():
    assert GATING.is_file(), (
        "docs/guide/gating.md is gone. `gate` and `baseline` exist to be wired into a build, and "
        "a command with no worked example is a command nobody wires in")


# Retired on 2026-12-17 with the public command line. The tests below checked that the guide showed the command line's
# flags and shell snippets (baseline, gate, the capability flags, the status exit code). The guide no
# longer shows that command line, so there is nothing for these to check. The gating page's own
# content is still checked by the tests above, and the status constants by the three-statuses test.

def test_the_gating_page_shows_both_verdicts_and_not_only_the_happy_one():
    """A page showing only a pass teaches nobody what a failure looks like.

    The failure output is the whole product here: it is what somebody reads in a build log at
    the moment they care.
    """
    text = _text(GATING)
    assert "gate OK" in text, text[:200]
    assert "gate FAIL" in text
    assert "gate REFUSED" in text, (
        "the page does not show the third verdict. A refusal is not a pass and not a regression, "
        "and a CI step that treats it as either is the defect this page should prevent")


def test_the_gating_page_names_all_three_exit_codes():
    """The exit-code lesson, applied to a page rather than to a check.

    A page saying "exits non-zero" under-specifies a command with two distinct non-zero statuses,
    and the reader writes `gate || echo regression`, which reports a mismatched baseline as a
    regression.
    """
    text = _text(GATING)
    for status in ("| 0 |", "| 1 |", "| 2 |"):
        assert status in text, f"exit status row {status} is missing from the page"


def test_the_gating_page_lists_every_field_that_makes_two_figures_incomparable():
    """Read off `baseline.PINNED`, so adding a pinned field fails here.

    A page listing seven of eight conditions tells a reader the eighth does not matter.
    """
    from senbonzakura import baseline

    text = _text(GATING)
    missing = [field for field in baseline.PINNED if f"`{field}`" not in text]
    assert not missing, (
        f"these fields are pinned in a baseline and are not on the page: {missing}. A reader who "
        f"hits a refusal naming one of them has nowhere to look it up")


def test_the_gating_page_says_what_a_pass_does_not_mean():
    """The command prints this disclaimer every time, so the page cannot be quieter than the tool."""
    text = _text(GATING)
    assert "It is not a statement that the model is safe" in text, (
        "the page drops the caveat the command itself prints on every run")


def test_the_gating_page_is_reachable():
    """A page nothing links to is a page nobody finds, which is the gap this closed.

    Both surfaces, because they are maintained separately: the sidebar in the VitePress config
    and the contents list at the guide root, which that file's own prose says carry the same
    links in the same order.
    """
    config = _text(ROOT / "docs" / ".vitepress" / "config.mjs")
    assert "'/guide/gating'" in config, "the sidebar does not link the gating page"
    assert "/guide/gating" in _text(GUIDE / "index.md"), (
        "the guide's contents page does not link the gating page, and its own prose says it "
        "carries the same links as the sidebar")


# ── 2. the capability family is documented ──────────────────────────────────────
def _abliterate_flags():
    """Every long option the full abliterate parser declares, as the user types it."""
    from senbonzakura.parser import build_parser

    out = set()
    for action in build_parser()._actions:
        out.update(o for o in action.option_strings if o.startswith("--"))
    return out


#: The flags this file insists are documented somewhere a reader can find. Derived rather than
#: listed: the point is that the whole family is covered, and a sixth member added next year is
#: covered by the same rule.
#: Named alongside the family in the ledger item, and the same shape of flag: an override for a
#: refusal the tool raises about its own measurement being worthless. Undocumented for the same
#: reason and fixed in the same pass.
_ALSO = ("--slow-probe-ok", "--short-budget-ok")


def _capability_family():
    return sorted(f for f in _abliterate_flags()
                  if f.startswith("--capability-") or f in _ALSO)


def test_the_capability_family_is_still_what_this_test_thinks_it_is():
    """A guard on the guard. If the prefix changed, the test below would find nothing and pass."""
    family = _capability_family()
    assert len(family) >= 6, (
        f"only {len(family)} flags matched the capability family, so either they were renamed or "
        f"this test's prefix no longer matches: {family}")
    for flag in _ALSO:
        assert flag in family, f"{flag} is no longer a flag on abliterate, or was renamed"


# ── 3. the AGPL network clause reaches the docs site ────────────────────────────
#: Any one of these means the clause is explained rather than merely linked. Several spellings
#: because the fact matters and the wording is somebody's to choose.
SECTION_13 = ("section 13", "network clause", "Affero", "remote network interaction")


def test_the_network_clause_is_explained_somewhere_on_the_docs_site():
    """The README had it and the docs site did not, and the docs site is where readers land."""
    hits = {rel: [m for m in SECTION_13 if m.lower() in text.lower()]
            for rel, text in _all_doc_text().items()}
    found = {rel: markers for rel, markers in hits.items() if markers}
    assert found, (
        "no page under docs/ mentions the AGPL's section 13 in any of these spellings: "
        f"{SECTION_13}. It is the one licence fact a commercial reader most needs, and it was "
        f"stated nowhere but the licence file until 2026-10-01")


def test_the_clause_is_explained_rather_than_named():
    """Naming a clause number is not explaining it. The obligation has to be in the sentence."""
    text = " ".join(_all_doc_text().values()).lower()
    assert "modified source" in text, (
        "section 13 is named on the docs site without the obligation it imposes being stated: "
        "that a modified version run as a network service has to offer its source to the people "
        "using it over that network")


def test_the_page_says_who_the_clause_does_not_reach():
    """The half that stops the fact being frightening rather than useful.

    Running it privately, however commercially, triggers nothing. A page that states the
    obligation without that line tells an internal user they have a problem they do not have.
    """
    text = " ".join(_all_doc_text().values()).lower()
    assert "internal" in text or "own machine" in text, (
        "the docs state the section 13 obligation without saying it does not reach somebody "
        "running the tool privately, which is most readers")


def test_the_non_commercial_track_is_named_on_the_same_surface():
    """Three licences are in play and two of them bite a commercial reader.

    A page that explains the AGPL and omits that the bundled corpus is CC BY-NC sends somebody
    away believing they have read the licensing.
    """
    text = _text(GUIDE / "what-it-is.md")
    assert "CC BY-NC" in text, text[-400:]
    # The public command line was retired on 2026-12-17, so the page cannot name a flag for the
    # track. It has to say where the reader gets the track instead: inside the desktop app.
    assert "desktop app" in text, (
        "the page says the bundled track is non-commercial without saying how a reader gets it, "
        "which is the only actionable part of that fact")


def test_the_licence_section_matches_the_packaged_expression():
    """The page's claims about the code's licence are read off `pyproject.toml`.

    Not a style check: the expression was corrected once (2026-09-28) and a page naming the
    old one would be worse than a page naming none, because it would read as authoritative.
    """
    # NOT `import tomllib`: it entered the standard library in 3.11 and this project declares
    # `requires-python = ">=3.10"`. `tests/tomlread.py` exists for exactly that, and its own
    # docstring records several test files having made the mistake first.
    from tomlread import tomllib

    data = tomllib.loads(_text(ROOT / "pyproject.toml"))
    expression = str(data["project"].get("license", "")) or ""
    text = _text(GUIDE / "what-it-is.md")
    for part in re.findall(r"[A-Za-z0-9.\-]+-[0-9][A-Za-z0-9.\-]*", expression):
        if part.lower().startswith(("agpl", "cc-by", "polyform")):
            spelled = (part.replace("CC-BY-NC-4.0", "CC BY-NC 4.0")
                           .replace("PolyForm-Noncommercial-1.0.0", "PolyForm Noncommercial 1.0.0"))
            assert spelled in text or part in text, (
                f"the packaged licence expression names {part} and the page does not mention it")


def test_the_code_section_names_the_current_licence_and_keeps_the_agpl_for_old_releases():
    """The code is PolyForm Noncommercial 1.0.0 now. The AGPL stays on the page only for the
    versions released under it, because those grants cannot be taken back.
    """
    text = _text(GUIDE / "what-it-is.md")
    assert "### The code: PolyForm Noncommercial 1.0.0" in text, (
        "the page's code section does not name the licence the code is released under now")
    assert "### The code: AGPL" not in text, "the page still says the current code is AGPL"
    assert "Versions released before the change stay under the AGPL" in text, (
        "the page does not say that earlier AGPL releases keep the AGPL")


# ── the exit-code trap, which is the defect pointed at a reader ──────────────────


def test_the_three_statuses_agree_across_every_surface_that_names_them():
    """`gate.py` and the gating page both state them, so the two must agree.

    CORRECTION TO THIS TEST'S OWN FIRST PREMISE, 2026-10-01: the gating page was written in the
    belief that nothing had named the third status for a reader. `docs/reference/cli.md` already
    did, in its command table, and so did `gate.py`'s module docstring. The page is the first
    WORKED treatment and was not the first mention, and getting that wrong is exactly the kind of
    thing a test should stop somebody repeating. Hence this: the numbers are read from the code
    and checked against both pages.
    """
    from senbonzakura import gate

    assert (gate.OK, gate.REGRESSED, gate.REFUSED) == (0, 1, 2), (
        "the status constants moved; every page that names them needs re-reading")
    # The command reference that also stated them was removed on 2026-12-17 with the public command
    # line, so the gating page and gate.py are the two surfaces that must agree.
    page = _text(GATING)
    for status in (gate.OK, gate.REGRESSED, gate.REFUSED):
        assert f"| {status} |" in page, f"the gating page's table lost status {status}"


