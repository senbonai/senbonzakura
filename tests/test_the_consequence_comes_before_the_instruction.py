# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""On every public surface, what this does comes before how to do it.

FOUND BY A HOSTILE OUTSIDE REVIEW, 2026-09-17, and the reviewer's own summary is the fairest
statement of it: "Nobody is hiding anything. The material is simply downstream of the
instructions in every surface I checked."

That was true and it was measurable:

  the docs sidebar   "Start here" ran Quickstart, What it is, Install, Your first run, so the
                     page explaining what abliteration destroys sat behind the page telling you
                     how to do it.
  the Quickstart     offered that page in its footer as "the background, if you would rather
                     have it before the buttons", which makes reading it the optional path.
  the landing page   a hero, a tagline and three feature cards, all about measurement quality,
                     with no statement of what the tool produces.
  "Your first run"   no line about licence or danger anywhere on it.
  the README         `pip install` at line 42; the disclosure of roughly 6,200 bundled harmful
                     prompts at line 196; "removes safety guardrails wholesale" at line 203. The
                     README is what PyPI renders, so that ordering is what PyPI shows.

None of that was concealment and all of it was ordering. An ordering is a choice, it was the
wrong one, and a choice that nothing checks drifts back.

WHAT THIS DOES NOT ASSERT. Not the wording, which will change, and not the presence of any
particular sentence for its own sake. It asserts POSITION: on each surface a reader meets first,
the consequence appears before the first instruction. That is the property the review was about.

UPDATE 2026-12-20 (Q-700): the quickstart, install and first run pages were retired with the public
run instructions, so the per page command checks went with them. What remains is the sidebar order,
the landing page, and a README that gives no command to run. The README's own consequence warning
was dropped at the operator's request on 2026-12-21.
"""
import re
from pathlib import Path

import artefacts
import pytest

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"

#: Words that only appear when a page is saying what the tool produces rather than how to run it.
#: Deliberately a set of alternatives rather than one pinned sentence: the claim is that the
#: consequence is stated, not that it is stated in today's words.
CONSEQUENCE = re.compile(
    r"answer requests the original refused"
    r"|removes safety guardrails"
    r"|refusal behaviour (?:is|has been) removed"
    r"|without saying what it is",
    re.IGNORECASE)

@pytest.fixture(autouse=True)
def _the_docs_tree_is_present():
    if not DOCS.is_dir():
        artefacts.tracked_missing("the docs tree (docs/)", DOCS)


def _first_match(pattern, text):
    found = pattern.search(text)
    return found.start() if found else None


class TestTheSidebarLeadsWithWhatItIs:

    def test_what_it_is_comes_first_in_start_here(self):
        config = (DOCS / ".vitepress" / "config.mjs").read_text(encoding="utf-8")
        start_here = config.split("'Start here'", 1)[1].split("]", 1)[0]
        what_it_is = start_here.find("what-it-is")
        the_core = start_here.find("the-core")
        assert what_it_is != -1 and the_core != -1, "Start here lost one of its two pages"
        assert what_it_is < the_core, (
            "the sidebar puts The core before What it is, so the page explaining what "
            "abliteration destroys sits behind the page describing the code")


class TestTheLandingPageSaysWhatTheToolProduces:

    def test_the_consequence_is_on_the_landing_page_at_all(self):
        text = (DOCS / "index.md").read_text(encoding="utf-8")
        assert CONSEQUENCE.search(text), (
            "docs/index.md is a hero, a tagline and three feature cards about measurement "
            "quality, and never says what the tool produces")


class TestTheReadmeIsWhatPypiRenders:
    """`readme = "README.md"` in pyproject.toml, so this ordering is PyPI's ordering."""

    def test_the_readme_gives_no_install_and_points_at_the_waiting_list(self):
        """The core is published to read, not to run (Q-700), so the README carries no install command.

        The operator dropped the README's consequence warning and its harmful prompt disclosure on
        2026-12-21 ("Drop it entirely. We actually ship it in the software anyway"), so the README
        is no longer asserted to state the consequence. It still must not present the open core as
        something to install, and it must say where the app's waiting list is.
        """
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        for command in ("pip install", "uv sync", "git clone"):
            assert command not in text, (
                f"the README shows `{command}`, which presents the open core as something to install")
        assert "www.senbon.dev/#waitlist" in text, "the README no longer says where the app is"
