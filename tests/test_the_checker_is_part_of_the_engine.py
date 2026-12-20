# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The checker is part of the engine, and the boundary it kept as a distribution still holds.

WHAT CHANGED

The checker shipped as a second distribution, `senbonzakura-check`, so that it could install in
seconds with no torch. The open core is now for reading and learning from rather than for
installing and running, so the checker was folded into the engine as `senbonzakura.checker`. This
file used to be `test_second_distribution.py` and asserted the split: an empty dependency list,
the pin between the two distributions, two version files kept in step, two disjoint import
packages and a licence copy each. Those described a distribution that no longer exists, so they
are replaced by what is true now and must stay true.

THE FAILURE THIS FILE STILL EXISTS TO PREVENT

Nothing goes wrong on any developer machine when somebody adds `from senbonzakura import
something` to a module under `senbonzakura/checker/`. The suite passes, the command works, and the
torch free property of `check` is silently gone until somebody runs it on a machine without the
stack. That is the same shape as every defect this project has had to withdraw a number over:
correct looking, and only wrong somewhere nobody was looking. Sitting inside the engine's package
makes it easier to do, because every sibling module is one absolute import away.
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
    "from senbonzakura import checker as c; "
    "assert c.load_checks(); "
    "print(sorted(m for m in __import__('sys').modules if m.startswith('senbonzakura')))"
)

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "senbonzakura"
CHECKER = PACKAGE / "checker"
OWN = "senbonzakura.checker"
#: The one engine module the checker may import. It imports nothing itself, so it cannot carry
#: anything heavy in with it, and it is what lets the checker report the engine's version rather
#: than a copy that has to be kept in step.
VERSION_MODULE = "senbonzakura._version"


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
    from senbonzakura import checker

    import senbonzakura

    big = Path(senbonzakura.__file__).resolve().parent
    small = Path(checker.__file__).resolve().parent
    assert small.parent == big, f"the checker is at {small}, not inside the engine at {big}"


# ── the direction of the imports, which is invisible and therefore gated ─────────────────────

def _imports_of(pkg):
    """Every import under `pkg` as `(file, line, absolute module name)`, with `pkg` read as the
    checker's own folder.

    A relative import is resolved against the file's place in the checker rather than skipped,
    because skipping it would let `from ... import cli` through: one level up from an adapter is
    still the checker, and one more is the rest of the engine.
    """
    out = []
    for py in sorted(pkg.rglob("*.py")):
        here = [*OWN.split("."), *py.relative_to(pkg).parent.parts]
        for node in ast.walk(ast.parse(py.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                out += [(py, node.lineno, a.name) for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = here[:len(here) - node.level + 1] if node.level else []
                out.append((py, node.lineno, ".".join([*base, *filter(None, [node.module])])))
    return out


def test_nothing_in_the_checker_imports_the_abliterator():
    """THE ONE RULE THE CHECKER'S TORCH FREE PROPERTY DEPENDS ON, and it fails silently if left to
    discipline. An import of the rest of the engine works perfectly in this repository, where the
    whole stack is installed, and breaks only for somebody running `check` without it.
    """
    offenders = [f"{p.relative_to(ROOT)}:{line} imports {name}"
                 for p, line, name in _imports_of(CHECKER)
                 if (name == "senbonzakura" or name.startswith("senbonzakura."))
                 and name != OWN and not name.startswith(OWN + ".") and name != VERSION_MODULE]
    assert not offenders, (
        "the checker imports the rest of the engine, which puts torch back into the one command "
        "that reads result files without it:\n  " + "\n  ".join(offenders))


def test_the_walk_resolves_an_upward_relative_import(tmp_path):
    """The walker is tested before its silence is trusted, on the spellings it has to resolve."""
    (tmp_path / "m.py").write_text("from .. import cli\nfrom . import registry\n", encoding="utf-8")
    (tmp_path / "adapters").mkdir()
    (tmp_path / "adapters" / "a.py").write_text(
        "from .. import cardread\nfrom ...metrics import wilson_interval\n", encoding="utf-8")
    assert sorted(name for _p, _l, name in _imports_of(tmp_path)) == sorted([
        "senbonzakura", OWN, OWN, "senbonzakura.metrics"])


def test_nothing_in_the_checker_imports_anything_heavy():
    """The stdlib-only claim, at the import graph. The runtime version of this claim is in
    `test_torch_free.py`, which runs the command with the stack made unimportable.
    """
    heavy = {"torch", "transformers", "accelerate", "optuna", "datasets",
             "bitsandbytes", "sentencepiece", "gguf", "numpy", "pyarrow", "pandas", "scipy"}
    offenders = [f"{p.relative_to(ROOT)}:{line} imports {name}"
                 for p, line, name in _imports_of(CHECKER)
                 if name.split(".")[0] in heavy]
    assert not offenders, "\n  ".join(["the checker reaches the deep-learning stack:", *offenders])


def test_the_checker_imports_cleanly_in_a_subprocess_of_its_own():
    """Imported on its own rather than after the test suite has already pulled the world in.

    In-process assertions about an import graph are read off the source; this actually does the
    import with nothing else arranged, which is the closest the suite gets to a fresh install.
    The engine's package and its version module are the only engine modules allowed to load.
    """
    got = subprocess.run(
        [sys.executable, "-c", PROBE],
        capture_output=True, text=True, check=False, timeout=120)
    assert got.returncode == 0, got.stderr
    loaded = [m for m in ast.literal_eval(got.stdout.strip())
              if m not in ("senbonzakura", VERSION_MODULE) and m != OWN and not m.startswith(OWN + ".")]
    assert not loaded, f"importing the checker dragged in the rest of the engine: {loaded}"


# ── one version, read rather than copied ─────────────────────────────────────────────────────

def test_the_checker_reports_the_engines_version(capsys):
    """One distribution out of one commit has one version, and the checker reports it.

    The checker had a `_version.py` of its own while it shipped separately, kept in step by this
    file. It reads the engine's now, so there is nothing left to drift.
    """
    from senbonzakura.checker.cli import build_parser

    from senbonzakura._version import __version__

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


def test_the_notice_stays_true_because_nothing_third_party_can_arrive_quietly():
    """The NOTICE is a claim about what the checker imports, so it is only as good as what enforces
    that. This names the two tests that do, so deleting either one takes this with it.
    """
    import tests.test_the_checker_is_part_of_the_engine as self_mod

    for guard in ("test_nothing_in_the_checker_imports_the_abliterator",
                  "test_nothing_in_the_checker_imports_anything_heavy"):
        assert hasattr(self_mod, guard), (
            f"{guard} is what keeps the checker's NOTICE honest; if it has been renamed or removed, "
            f"re-point this test at whatever replaced it rather than deleting the link")


def test_the_checker_says_what_it_costs():
    """The checker's README was its package page and said it pulls nothing. It was folded into the
    subpackage's docstring, which is where a reader of the source meets it.
    """
    from senbonzakura import checker

    assert "no torch" in checker.__doc__.lower()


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
