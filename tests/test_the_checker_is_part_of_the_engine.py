# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The checker is part of the engine, and nothing of the distribution it was is left half there.

WHAT CHANGED

The checker shipped as a second distribution, `senbonzakura-check`, so that it could install in
seconds with no torch. The open core is now for reading and learning from rather than for
installing and running, so the checker was folded into the engine as `senbonzakura.checker`. This
file used to be `test_second_distribution.py` and asserted the split: an empty dependency list,
the pin between the two distributions, two version files kept in step, two disjoint import
packages and a licence copy each. Those described a distribution that no longer exists, so they
are replaced by what is true now and must stay true.

THE BOUNDARY THAT WENT WITH IT

This file also walked the checker's imports, and refused anything from the rest of the engine or
the deep-learning stack, so `check` could run without torch. That mattered while the checker
installed on its own. It no longer does, so nobody meets it without the engine's stack, and it
reads its flags through the engine's strict parser like every other command.
"""
from pathlib import Path

import pytest
from tomlread import tomllib

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "senbonzakura"
CHECKER = PACKAGE / "checker"


@pytest.fixture(scope="module")
def main_cfg():
    with (ROOT / "pyproject.toml").open("rb") as f:
        return tomllib.load(f)


# ── there is one distribution, and the old one is not half there ────────────────────────────

def test_the_second_distribution_is_gone_from_the_tree():
    """No `checker/` folder, so nothing can build `senbonzakura-check` from this tree by accident."""
    assert not (ROOT / "checker").exists(), (
        "checker/ is back. The checker is `src/senbonzakura/checker/`; a second copy beside it "
        "is a second thing to keep in step")


def test_the_engine_no_longer_declares_the_checker(main_cfg):
    """The engine used to depend on `senbonzakura-check` by name. It ships the checker itself now,
    so a leftover requirement would make pip fetch the old published checker beside the new one.
    """
    project = main_cfg["project"]
    declared = list(project["dependencies"])
    for reqs in project.get("optional-dependencies", {}).values():
        declared += reqs
    stale = [d for d in declared if d.split(">")[0].split("=")[0].split("<")[0].strip()
             == "senbonzakura-check"]
    assert not stale, f"the engine still declares the retired checker distribution: {stale}"
    sources = main_cfg.get("tool", {}).get("uv", {}).get("sources", {})
    assert "senbonzakura-check" not in sources, (
        "uv still has a source for the retired checker distribution")


def test_the_checker_lives_inside_the_engine():
    """The reverse of what the split asserted: one package, so one directory owns the checker."""
    import senbonzakura
    from senbonzakura import checker

    big = Path(senbonzakura.__file__).resolve().parent
    small = Path(checker.__file__).resolve().parent
    assert small.parent == big, f"the checker is at {small}, not inside the engine at {big}"


# ── one version, read rather than copied ─────────────────────────────────────────────────────

def test_the_checker_reports_the_engines_version(capsys):
    """One distribution out of one commit has one version, and the checker reports it.

    The checker had a `_version.py` of its own while it shipped separately, kept in step by this
    file. It reads the engine's now, so there is nothing left to drift.
    """
    from senbonzakura._version import __version__
    from senbonzakura.checker.cli import build_parser

    assert not (CHECKER / "_version.py").exists(), (
        "the checker has a version file of its own again, which is a second number to keep in step")
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--version"])
    assert capsys.readouterr().out.strip() == f"senbonzakura {__version__}"


def test_the_engine_declares_no_console_script(main_cfg):
    """There is no typeable command, so the one distribution declares none.

    This asserted it of both distributions while there were two. The module routes are covered
    elsewhere.
    """
    assert "scripts" not in main_cfg["project"], "the engine declares a console script again"


# ── the checks and the notice travel with the package ────────────────────────────────────────

def test_the_checks_and_the_notice_are_package_data(main_cfg):
    """A wheel without the checks loads zero of them and reports every artefact clean, and the
    NOTICE is the checker's answer to what third-party code it carries.
    """
    globs = main_cfg["tool"]["setuptools"]["package-data"]["senbonzakura"]
    assert "checker/checks/*.json" in globs
    assert "checker/NOTICE" in globs


def test_the_checker_ships_a_notice_saying_it_carries_no_third_party_code():
    """The question an auditor asks of AGPL-derived work is what third-party code is in it and
    whether section 5(a) applies. For the checker the answer is "none", and that answer was moved
    with it when the distribution was folded in rather than dropped.

    THE OPTION THAT WAS REJECTED, recorded because it is the intuitive one: shipping
    THIRD-PARTY-NOTICES.md beside the checker verbatim. That file describes
    `src/senbonzakura/metrics.py`, which the checker does not contain, so repeating it there would
    tell a reader something untrue about the checker.
    """
    notice = CHECKER / "NOTICE"
    assert notice.is_file() and not notice.is_symlink(), (
        "a symlink does not reliably survive an sdist")
    text = notice.read_text(encoding="utf-8")
    assert "THIRD-PARTY CODE IN THIS SUBPACKAGE: NONE." in text
    assert "heretic" in text.lower(), "it has to name what it is disclaiming"
    assert "THIRD-PARTY-NOTICES.md" in text, "it has to point at the notices that do apply"


# ── the expression has to cover what the artefact carries ─────────────────────────────────────────

#: Data files that ship inside the wheel under terms the code's own licence does not cover, and the
#: SPDX identifier each one needs the declared expression to contain.
#:
#: WHAT PROMPTED IT, 2026-09-28. `pyproject.toml` declared `AGPL-3.0-or-later` alone while the
#: wheel carried the evaluation track, which is CC BY-NC 4.0 and is what `--track default` reads. A
#: compliance scanner reads the expression and nothing else, so it cleared the package for commercial
#: use; the only statements to the contrary were prose in the README and the notices, and a line
#: printed at load. Prose is not what a compliance pipeline reads.
#:
#: KEYED ON THE PATH INSIDE THE WHEEL, not inside the source tree, and the difference is the whole
#: correctness of this table. `src/senbonzakura/data/*` is gitignored on purpose: both `.bin` files
#: are generated by the release build, so they are present on a developer machine that has built
#: them and absent on every fresh clone. A table keyed on the source path therefore asks the git
#: tree a question only the distribution can answer, which is how the first version of this check
#: passed here and failed on all seven CI jobs.
#: EMPTY since the evaluation track moved into the desktop app: no wheel of the open engine carries data
#: under terms of its own any more. The declared expression still names CC-BY-NC-4.0, which is the
#: stricter reading and costs nobody anything; narrowing it is a licensing decision for the owner.
DATA_UNDER_ITS_OWN_TERMS: dict[str, str] = {}


def _declared_expression():
    from pathlib import Path as _Path

    from tomlread import tomllib

    root = _Path(__file__).resolve().parents[1]
    return tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["license"]


def test_every_bundled_file_with_its_own_terms_is_named_in_the_expression():
    expression = _declared_expression()
    missing = {path: spdx for path, spdx in DATA_UNDER_ITS_OWN_TERMS.items()
               if spdx not in expression}
    assert not missing, (
        f"the declared licence expression is {expression!r} and does not name the terms of files "
        f"this wheel ships: {missing}.\n"
        "  PEP 639's expression describes the DISTRIBUTION, not only its code, and a scanner reads "
        "it instead of the prose. Either name the terms, or stop shipping the file (see Q-41).")


def test_the_files_that_need_covering_are_still_shipped():
    """Otherwise the table decays into a list of paths nobody ships and the check covers nothing.

    Asked of `check_wheel.RELEASE_DATA`, which is the one place that asserts what a RELEASE wheel
    actually carries, against the built artefact rather than against a glob. Binding to it keeps
    one answer to "what ships" instead of adding a second, and it resolves on a fresh clone where
    the generated blob does not exist.

    When the harmless side of the track is rebuilt from a permissive source and stops shipping,
    its entry leaves `RELEASE_DATA`, this test fails, and the answer then is to take the entry out
    here too and return the expression to `PolyForm-Noncommercial-1.0.0`.
    """
    import importlib.util
    from pathlib import Path as _Path

    root = _Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "check_wheel", root / "tools" / "ci" / "check_wheel.py")
    check_wheel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check_wheel)

    shipped = check_wheel.RELEASE_DATA["senbonzakura"]
    absent = [p for p in DATA_UNDER_ITS_OWN_TERMS if p not in shipped]
    assert not absent, (
        f"these are listed as shipping under their own terms and are no longer among the files a "
        f"release wheel is required to carry: {absent}. If the file is gone, take it out of this "
        "table and narrow the expression in pyproject.toml.")


def test_the_expression_still_declares_the_code_licence():
    """The compound form must not have replaced the project's own licence with the data's.

    Updated on 2026-12-16: the code licence is now
    PolyForm Noncommercial 1.0.0. Earlier published versions stay AGPL-3.0-or-later.
    """
    assert "PolyForm-Noncommercial-1.0.0" in _declared_expression()
