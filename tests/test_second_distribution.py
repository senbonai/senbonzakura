# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The checker is a separate distribution, and the separation is a property rather than a plan.

The checker is its own distribution. Planning notes score this project against the six properties shared
by tools that took a domain in under two years and calls "adoption cost near zero" the largest
single gap: installing senbonzakura means torch and a GPU, where every fast comparator installs
in seconds and touches nothing. `senbonzakura-check` is that distribution.

THE FAILURE THIS FILE EXISTS TO PREVENT

Nothing goes wrong on any developer machine when somebody adds `from senbonzakura import
something` to a module under `senbonzakura_check/`. The suite passes, the command works, and the
torch-free property is silently gone until a user on a laptop discovers that `pip install
senbonzakura-check` now wants a gigabyte. That is the same shape as every defect this project
has had to withdraw a number over: correct-looking, and only wrong somewhere nobody was looking.

So the direction of the dependency is asserted, the metadata is asserted, and the version
agreement between the two distributions is asserted, because all three are invisible.

WHAT IS NOT ASSERTED HERE, and is owed: resolving the checker's dependencies in a clean
environment and confirming torch is absent from the resolution. That needs a network and a
build, so it lives in CI rather than in the suite, and an open item records it until it does.
"""
import ast
import subprocess
import sys
from pathlib import Path

import pytest
from tomlread import tomllib

#: Imports the checker and prints every `senbonzakura*` module that ended up in `sys.modules`.
#: A separate constant so the string is not implicitly concatenated inside an argument list,
#: where a missing comma silently becomes a different command.
PROBE = (
    "import senbonzakura_check as c; "
    "assert c.load_checks(); "
    "print(sorted(m for m in __import__('sys').modules if m.startswith('senbonzakura')))"
)

ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / "checker"


def _pyproject(path):
    with path.open("rb") as f:
        return tomllib.load(f)


@pytest.fixture(scope="module")
def checker_cfg():
    return _pyproject(CHECKER / "pyproject.toml")


@pytest.fixture(scope="module")
def main_cfg():
    return _pyproject(ROOT / "pyproject.toml")


# ── the dependency list, which is the product ────────────────────────────────────────────────

def test_the_checker_declares_no_dependencies_at_all(checker_cfg):
    """NOT "small". EMPTY.

    Every fast comparator in the roadmap's table installs in seconds and touches nothing, and
    this is the distribution that has to do the same. Adding anything here is a decision rather
    than a convenience, and it costs the one property this distribution exists to hold.
    """
    assert checker_cfg["project"]["dependencies"] == [], (
        "the torch-free distribution has grown a dependency; if a check genuinely needs one, "
        "the check does not ship (v0.8 plan, loophole 1)")


def test_the_checker_declares_no_optional_dependencies_either(checker_cfg):
    """An extra is a dependency somebody will install, and `pip install senbonzakura-check[all]`
    quietly becoming the documented invocation would lose the property by the back door.
    """
    assert not checker_cfg["project"].get("optional-dependencies")


def test_the_big_distribution_depends_on_the_small_one(main_cfg):
    """Which is what makes `senbonzakura check` work from a full install.

    It is also the only direction allowed. Reversing it would mean the checker pulling the
    abliterator, which is the whole thing being avoided.
    """
    deps = main_cfg["project"]["dependencies"]
    assert any(d.split(">")[0].split("=")[0].strip() == "senbonzakura-check" for d in deps), (
        "the abliterator no longer depends on the checker, so `senbonzakura check` would be a "
        "command that imports something nobody installed")


# ── the floor on that dependency, which has to rise with the release line ────────────────────
#
# WHAT THIS COSTS WHEN IT IS WRONG, measured on 2026-10-12. The 0.5.0 release commit went red on
# ten CI jobs, from one stale character: the pin still said `<0.5` while both distributions had
# moved to 0.5.0. The two shapes it took are worth naming, because only one of them looks like a
# failure.
#
#   The install jobs died loudly, with `ResolutionImpossible`, pip refusing to hold the in-tree
#   checker 0.5.0 and a `senbonzakura` that forbids it at the same time.
#
#   The test jobs did something worse. pip saw an installed 0.5.0 the constraint disallowed and
#   SILENTLY DOWNGRADED it to PyPI's 0.4.1, so nine thousand tests then ran against last
#   release's checker and 68 failed on features the working tree has. Nothing in that output says
#   "wrong version"; it reads as a code defect, and it cost the first hour of the diagnosis.
#
# `tools/ci/check_wheel.py` does enforce this, against a built wheel, in the publish workflow,
# which is AFTER the tag. A check that only fires once the release is cut cannot stop the release
# being cut wrong, so the floor is asserted here as well, where a commit meets it.

def test_the_floor_on_the_checker_is_this_release_line(main_cfg):
    """The floor is the current version, not a number somebody left behind two releases ago.

    Asserted against `_version.py` rather than a literal, so it cannot go stale the way the thing
    it guards went stale.
    """
    from senbonzakura._version import __version__

    pin = next(d for d in main_cfg["project"]["dependencies"]
               if d.split(">")[0].split("=")[0].strip() == "senbonzakura-check")
    assert f">={__version__}" in pin, (
        f"this project is {__version__} and its checker floor is {pin!r}. A floor below the "
        f"current line lets pip resolve the dependency to the PREVIOUS release, which it does "
        f"silently, by downgrading an in-tree install that was already correct.")


def test_the_ceiling_on_the_checker_is_the_next_minor(main_cfg):
    """A floor alone would admit a future major, and the two distributions share a version line."""
    from senbonzakura._version import __version__

    major, minor = (int(p) for p in __version__.split(".")[:2])
    pin = next(d for d in main_cfg["project"]["dependencies"]
               if d.split(">")[0].split("=")[0].strip() == "senbonzakura-check")
    assert f"<{major}.{minor + 1}" in pin, (
        f"this project is {__version__}, so the checker ceiling should be <{major}.{minor + 1}; "
        f"the pin reads {pin!r}")


def test_both_distributions_declare_the_same_version():
    """The premise the two tests above rest on, asserted rather than assumed.

    If the checker were allowed to drift to its own number, a floor equal to this project's
    version would be a floor at a version the checker never publishes, and the pin would be
    unsatisfiable from the index rather than merely stale.
    """
    from senbonzakura.checker._version import __version__ as checker_version

    from senbonzakura._version import __version__ as main_version

    assert main_version == checker_version, (
        f"senbonzakura is {main_version} and senbonzakura-check is {checker_version}; they share "
        "a version line on purpose, and the pin between them is written from this one")


# ── the direction of the imports, which is invisible and therefore gated ─────────────────────

def _imports_of(pkg):
    out = []
    for py in sorted(pkg.rglob("*.py")):
        for node in ast.walk(ast.parse(py.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                out += [(py, node.lineno, a.name) for a in node.names]
            # A relative import cannot reach out of the package, so level 0 only.
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                out.append((py, node.lineno, node.module or ""))
    return out


def test_nothing_in_the_checker_imports_the_abliterator():
    """THE ONE RULE THE SPLIT DEPENDS ON, and it fails silently if left to discipline.

    An upward import works perfectly in this repository, where both packages are installed, and
    breaks only for somebody who installed `senbonzakura-check` alone: exactly the person the
    distribution exists for, and the one person who never appears in our CI.
    """
    pkg = CHECKER / "src" / "senbonzakura_check"
    offenders = [f"{p.relative_to(ROOT)}:{line} imports {name}"
                 for p, line, name in _imports_of(pkg)
                 if name == "senbonzakura" or name.startswith("senbonzakura.")]
    assert not offenders, (
        "the checker imports the abliterator, which puts torch back into the torch-free "
        "distribution for anyone who installed it alone:\n  " + "\n  ".join(offenders))


def test_nothing_in_the_checker_imports_anything_heavy():
    """The stdlib-only claim, at the import graph. The runtime version of this claim is in
    `test_torch_free.py`, which runs the command with the stack made unimportable.
    """
    heavy = {"torch", "transformers", "accelerate", "optuna", "datasets",
             "bitsandbytes", "sentencepiece", "gguf", "numpy", "pyarrow", "pandas", "scipy"}
    pkg = CHECKER / "src" / "senbonzakura_check"
    offenders = [f"{p.relative_to(ROOT)}:{line} imports {name}"
                 for p, line, name in _imports_of(pkg)
                 if name.split(".")[0] in heavy]
    assert not offenders, "\n  ".join(["the checker reaches the deep-learning stack:", *offenders])


def test_the_checker_imports_cleanly_in_a_subprocess_of_its_own():
    """Imported on its own rather than after the test suite has already pulled the world in.

    In-process assertions about an import graph are read off the source; this actually does the
    import with nothing else arranged, which is the closest the suite gets to a fresh install.
    """
    got = subprocess.run(
        [sys.executable, "-c", PROBE],
        capture_output=True, text=True, check=False, timeout=120)
    assert got.returncode == 0, got.stderr
    assert "'senbonzakura'" not in got.stdout, (
        f"importing the checker dragged in the abliterator: {got.stdout}")


# ── the two versions, which must agree ───────────────────────────────────────────────────────

def test_both_distributions_report_the_same_version():
    """TWO DISTRIBUTIONS OUT OF ONE COMMIT REPORTING DIFFERENT VERSIONS makes a bug report
    untraceable to a build, which is the defect the single-source version rule was written for.

    They are separate files rather than one imported from the other, because reading it across
    the boundary would be an upward import for the sake of one string. So the agreement is kept
    by this test instead.
    """
    from senbonzakura.checker._version import __version__ as small

    from senbonzakura._version import __version__ as big

    assert big == small, (
        f"senbonzakura is {big} and senbonzakura-check is {small}. Bump both, or a bug report "
        f"against one cannot be traced to the commit that built the other.")


def test_neither_distribution_declares_a_console_script(checker_cfg, main_cfg):
    """There is no typeable command, so neither distribution declares one.

    This used to assert that the two distributions' script names did not collide. The names are
    gone, so the check is now that neither table exists. The module routes are covered elsewhere.
    """
    assert "scripts" not in main_cfg["project"], "the abliterator declares a console script again"
    assert "scripts" not in checker_cfg["project"], "the checker declares a console script again"


def test_the_two_distributions_own_disjoint_import_packages(checker_cfg):
    """The reason the code moved out of `senbonzakura/` at all.

    Two distributions installing files into one import package is a conflict: pip permits it,
    uninstalling either breaks the other, and neither owns the directory.
    """
    import senbonzakura_check

    import senbonzakura

    big = Path(senbonzakura.__file__).resolve().parent
    small = Path(senbonzakura_check.__file__).resolve().parent
    assert big != small
    assert not str(small).startswith(str(big) + "/"), (
        "the checker's files live inside the abliterator's package, so the two distributions "
        "would fight over the same directory")


# ── the licence travels with it ──────────────────────────────────────────────────────────────

def test_the_checker_ships_its_own_licence(checker_cfg):
    """The licence has to travel with the work, and "the other distribution has it" is not a copy
    the recipient of this one received.

    Updated on 2026-12-16: the checker is part of the core
    and is licensed under PolyForm Noncommercial 1.0.0, so its declared licence and its LICENSE
    file follow the core's.
    """
    assert checker_cfg["project"]["license"] == "PolyForm-Noncommercial-1.0.0"
    assert "LICENSE" in checker_cfg["project"]["license-files"]
    licence = CHECKER / "LICENSE"
    assert licence.is_file() and not licence.is_symlink(), (
        "the checker's LICENSE must be a real file: a symlink does not reliably survive an sdist")
    assert licence.read_text(encoding="utf-8") == (ROOT / "LICENSE").read_text(encoding="utf-8")


def test_the_checker_ships_a_notice_saying_it_carries_no_third_party_code(checker_cfg):
    """The question an auditor asks of an AGPL distribution is what
    third-party code is in it and whether section 5(a) applies. For this one the answer is
    "none", and that answer was previously only reachable by reading the other distribution's
    notices and noticing which files they name.

    THE OPTION THAT WAS REJECTED, recorded because it is the intuitive one: shipping
    THIRD-PARTY-NOTICES.md verbatim. That file states "Senbonzakura is a modified work based in
    part on Heretic" and describes `src/senbonzakura/metrics.py`, which this distribution does
    not contain. Reproducing it here would tell a reader something untrue about what they
    installed, and 0.3.0 was yanked for a notices problem in the other direction, so neither
    direction is free.
    """
    notice = CHECKER / "NOTICE"
    assert notice.is_file() and not notice.is_symlink(), (
        "a symlink does not reliably survive an sdist, which is the same reason LICENSE is a "
        "real file here")
    assert "NOTICE" in checker_cfg["project"]["license-files"], (
        "the NOTICE must be in `license-files` or it never reaches `dist-info/licenses/`, "
        "which is the only copy the person who installed this package has")
    text = notice.read_text(encoding="utf-8")
    assert "THIRD-PARTY CODE IN THIS DISTRIBUTION: NONE." in text
    assert "heretic" in text.lower(), "it has to name what it is disclaiming"


def test_the_notice_stays_true_because_nothing_third_party_can_arrive_quietly():
    """The NOTICE is a claim about the dependency list, so it is only as good as what enforces
    that list. This names the two tests that do, so deleting either one takes this with it.
    """
    import tests.test_second_distribution as self_mod

    for guard in ("test_the_checker_declares_no_dependencies_at_all",
                  "test_nothing_in_the_checker_imports_anything_heavy"):
        assert hasattr(self_mod, guard), (
            f"{guard} is what keeps checker/NOTICE honest; if it has been renamed or removed, "
            f"re-point this test at whatever replaced it rather than deleting the link")


def test_the_checker_has_a_readme_that_says_what_it_costs():
    """It is the PyPI project page for this distribution, and the one sentence a reader needs is
    that it pulls nothing.
    """
    readme = (CHECKER / "README.md").read_text(encoding="utf-8")
    # The checker's command line and hook were removed from its README on 2026-12-17, when the
    # public command line was retired, so the README states what the checker costs and stops there.
    assert "No torch" in readme or "no torch" in readme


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
DATA_UNDER_ITS_OWN_TERMS = {
    "senbonzakura/data/default-track.bin": "CC-BY-NC-4.0",
}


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
