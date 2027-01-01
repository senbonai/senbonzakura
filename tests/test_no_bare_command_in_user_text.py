# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""No user-facing text names the bare console command, or tells anybody to run pip.

The console script was removed, so `senbonzakura doctor` in a message sends the reader to a command
that is not on their path. Every user-facing string builds its program name from `PROG` or
`CHECK_PROG` in `senbonzakura/_prog.py`, or uses the module form. This test walks the string
literals of the open package, the checker and the companion package, and fails on any that still name the
bare command.

The install story is a build from a clone (2026-12-19). No user-facing string and no
user-facing document tells anybody to install from the package index with `pip install`, `pipx install` or
`uv pip install`; only the clone forms (`pip install .`, `pip install ".[extra]"`) are allowed. Installing the
checker folder was one until the checker was folded into the engine.

Docstrings and comments are not user-facing and are not scanned. Package names, metadata keys, the
product name in the banner and the version line are not commands, so they do not match.
"""
import ast
import itertools
import re
from pathlib import Path

import pytest

from senbonzakura.entry import DELEGATED
from tests.tracked import submodule_roots, tracked_files, walk_files

REPO = Path(__file__).resolve().parent.parent
#: In the super repository the closed repository is a submodule inside this folder, so the walks
#: below (the shared lister, and `walk_files` for the package roots) leave the folders `.gitmodules`
#: declares alone. A guard for the open engine must not judge
#: closed files. The workbench scan below is a different layout (beside `open/`) and stays.
SUBMODULES = submodule_roots(REPO)
#: A companion package sits beside `open/` in the private repository, and it is the package the app
#: runs. It is absent from a standalone checkout of `open/`, which is why the scan checks for it.
WORKBENCH = REPO.parent / "workbench" / "src" / "senbonzakura_workbench"
#: The checker is `src/senbonzakura/checker/`, so the walk of the package reaches it.
SCAN_ROOTS = (REPO / "src" / "senbonzakura", *((WORKBENCH,) if WORKBENCH.is_dir() else ()))
#: Third party sources that the release build and the coverage job fetch into the package folder
#: (llama.cpp's converter, which has its own install advice in its messages). They are untracked, they
#: are not written for our readers, and they are absent on a plain checkout, so a scan that read them
#: would pass or fail by whether the job had fetched them.
VENDORED_SOURCES = (REPO / "src" / "senbonzakura" / "vendor" / "src",)

#: Every word that is a command, alias or retired name. The first test below fails if a new
#: command is added to DELEGATED without being listed here, so the guard cannot fall behind.
COMMAND_WORDS = (
    "abliterate", "kageyoshi", "harm-recognition", "head-to-head", "bench", "benchmark",
    "margin", "reproduce", "ceiling", "multi-turn", "multiturn", "compass", "score", "jailbreak",
    "tamper", "leak", "attribute", "stream-bake", "stream-extract", "coherence", "diff", "drift",
    "track", "measure", "validate", "capability", "report", "judge", "interactive",
    "quantise", "convert", "doctor", "setup", "imatrix", "fetch", "check", "gate", "baseline",
    "prereg", "budget", "suite", "toolcall", "fidelity", "card", "card-quant", "card-results", "card-refusal-checks",
)
WORD_ALT = "|".join(sorted((re.escape(w) for w in COMMAND_WORDS), key=len, reverse=True))

BARE_COMMAND = re.compile(
    r"(?<!-m )(?<![\w./-])senbonzakura"
    r"(?:[ \t]+(?:" + WORD_ALT + r")(?![\w-])|[ \t]+(?:-|<|\[)|:)"
)
BARE_CHECKER = re.compile(r"(?<![\w./-])senbonzakura-check(?=[ \t]+(?:-|<|\[|[a-z]))")
INSTALL_CONTEXT = re.compile(r"pip install\s+\S*$")
DYNAMIC_NAMES = frozenset({"name", "word", "command", "cmd", "sub", "given", "RETIRED[word]"})

#: What a pip install may point at without being a package index install: this clone (`.`, with or
#: without extras), after at most `--force-reinstall` and `--no-deps`. The checker folder was the
#: other target until the checker was folded into the engine.
CLONE_TARGET = (r"(?:\s+--(?:force-reinstall|no-deps))*\s+['\"]?(?:\.)"
                r"(?:\[[\w,]+\])?['\"]?(?![\w/.-])")

#: Any of the three ways to tell somebody to install a Python package with pip, other than from
#: this clone.
PIP_INSTALL = re.compile(r"(?<![\w-])(?:pip3?|pipx|uv\s+pip)\s+install\b(?!" + CLONE_TARGET + ")")

#: Internal files may name pip, because a builder, a runner or a maintainer needs the exact command.
#: Each exception says why it is internal. A user never reads these as instructions.
PIP_EXEMPT_DOCS = {
    "CHANGELOG.md": "past release entries record what shipped at the time, and stay as written",
    "RELEASING.md": "the maintainer's release runbook, which publishes wheels with pip and twine",
    "constraints/README.md": "explains the pinned build environment to maintainers",
}
#: Strings in the package that name pip for a reason the user cannot act on any other way. Empty:
#: the one that was here, the printed fallback for a CUDA build that will not start, now tells the
#: user what to do in the app. Add an entry only with a reason an app user cannot act on.
PIP_EXEMPT_STRINGS: dict[tuple[str, str], str] = {}

#: Where the documentation lives. Every markdown page, notebook and tape under the repository is
#: read, except vendored code and fixtures, which are not written for a reader.
DOC_SUFFIXES = (".md", ".ipynb", ".tape")
DOC_SKIP_DIRS = frozenset({"vendor", "node_modules", "target", ".venv", "build", "dist", "fixtures"})


def _violations_in(text):
    """Return the (start, matched text) pairs in `text` that name a bare command."""
    found = [(m.start(), m.group(0)) for m in BARE_COMMAND.finditer(text)]
    found.extend((m.start(), m.group(0)) for m in BARE_CHECKER.finditer(text)
                 if not INSTALL_CONTEXT.search(text[:m.start()]))
    return found


def _pip_violations_in(text):
    return [match.group(0) for match in PIP_INSTALL.finditer(text)]


def _docstring_nodes(tree):
    skipped = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                skipped.add(id(body[0].value))
    return skipped


def _user_strings(path):
    """Yield (line, text) for every string literal and f-string fragment in one module."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    skipped = _docstring_nodes(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in skipped:
            yield node.lineno, node.value
        if isinstance(node, ast.JoinedStr):
            for left, right in itertools.pairwise(node.values):
                if (isinstance(left, ast.Constant) and isinstance(left.value, str)
                        and isinstance(right, ast.FormattedValue)
                        and ast.unparse(right.value) in DYNAMIC_NAMES
                        and re.search(r"(?<![\w./-])senbonzakura[ `]$", left.value)):
                    yield node.lineno, left.value + "{" + ast.unparse(right.value) + "}"


def _scanned_files():
    for root in SCAN_ROOTS:
        yield from walk_files(root, (*SUBMODULES, *VENDORED_SOURCES), "*.py")


def _label(path):
    """The path as the failure messages and the exemptions name it: under `open/` or the companion package."""
    for base in (REPO, REPO.parent):
        if path.is_relative_to(base):
            return path.relative_to(base).as_posix()
    return path.as_posix()


def _doc_files():
    for path in tracked_files(REPO):
        if path.suffix not in DOC_SUFFIXES:
            continue
        relative = path.relative_to(REPO)
        if any(part in DOC_SKIP_DIRS or part.startswith(".") for part in relative.parts):
            continue
        yield relative


def test_the_command_word_list_covers_every_delegated_command():
    missing = sorted(set(DELEGATED) - set(COMMAND_WORDS))
    assert not missing, (
        f"These commands are not in COMMAND_WORDS, so a message naming them would not be caught: "
        f"{missing}. Add them to the list in this test.")


def test_the_scan_reaches_every_package():
    files = list(_scanned_files())
    assert any(p.name == "parser.py" for p in files), "the walk did not reach the package"
    assert any(p.name == "cli.py" and p.parent.name == "checker" for p in files), (
        "the walk did not reach the checker")
    scanned = sum(1 for path in files for _ in _user_strings(path))
    assert scanned > 500, f"only {scanned} strings were scanned; the walk is not finding them"


@pytest.mark.skipif(not WORKBENCH.is_dir(),
                    reason="the workbench is not beside open/ here (a standalone checkout of open/); "
                           "it is scanned wherever it is present, which is the proprietary repository")
def test_the_scan_reaches_the_workbench():
    files = {_label(p) for p in _scanned_files()}
    assert "workbench/src/senbonzakura_workbench/engine/cli.py" in files, (
        "the walk did not reach the workbench's engine command line")
    assert "workbench/src/senbonzakura_workbench/engine/parser.py" in files, (
        "the walk did not reach the workbench's argument parser")


def test_the_scan_reaches_the_documentation():
    docs = {p.as_posix() for p in _doc_files()}
    assert len(docs) > 30, f"only {len(docs)} documents were found; the walk is not finding them"
    # The checker's README was on this list until it was folded into the checker's docstring.
    for required in ("README.md", "CONTRIBUTING.md", "docs/guide/the-core.md"):
        assert required in docs, f"the walk did not reach {required}"


def test_no_user_facing_string_names_the_bare_command():
    offenders = []
    for path in _scanned_files():
        for line, text in _user_strings(path):
            for _start, matched in _violations_in(text):
                offenders.append(f"{_label(path)}:{line}: {matched!r}")
    assert not offenders, (
        "These messages name the bare console command, which no longer exists. Use PROG or "
        "CHECK_PROG from senbonzakura/_prog.py, so the message names `python -m senbonzakura`:\n  "
        + "\n  ".join(offenders))


def test_no_user_facing_string_tells_anybody_to_run_pip():
    offenders = []
    for path in _scanned_files():
        rel = _label(path)
        for line, text in _user_strings(path):
            for matched in _pip_violations_in(text):
                if any(rel == f and frag in text for f, frag in PIP_EXEMPT_STRINGS):
                    continue
                offenders.append(f"{rel}:{line}: {matched!r}")
    assert not offenders, (
        "These messages tell the user to install from the package index. The install is a build from a clone, "
        "so name the clone form instead (pip install .):\n  " + "\n  ".join(offenders))


def test_no_user_facing_document_tells_anybody_to_run_pip():
    offenders = []
    for relative in _doc_files():
        if relative.as_posix() in PIP_EXEMPT_DOCS:
            continue
        text = (REPO / relative).read_text(encoding="utf-8", errors="replace")
        offenders.extend(
            f"{relative}:{number}: {matched!r}"
            for number, line in enumerate(text.splitlines(), start=1)
            for matched in _pip_violations_in(line))
    assert not offenders, (
        "These documents tell the reader to install from the package index. Point them at the clone install, or at "
        "CONTRIBUTING.md for a clone:\n  " + "\n  ".join(offenders))


def test_the_pip_exemptions_still_name_real_files():
    """An exemption for a file that no longer holds the text would hide the next regression."""
    for relative in PIP_EXEMPT_DOCS:
        text = (REPO / relative).read_text(encoding="utf-8", errors="replace")
        assert _pip_violations_in(text), f"{relative} is exempt but no longer names pip"
    for relative, fragment in PIP_EXEMPT_STRINGS:
        text = (REPO / relative).read_text(encoding="utf-8")
        assert fragment in text, f"{relative} is exempt for {fragment!r}, which it no longer holds"


@pytest.mark.parametrize(("text", "flagged"), [
    ("run `senbonzakura doctor` first", True),
    ("usage: senbonzakura [-h] MODEL", True),
    ("   senbonzakura -i to start", True),
    ("the flags: senbonzakura --help-all", True),
    ("senbonzakura <model>", True),
    ("senbonzakura: cannot run 'x'", True),
    ("senbonzakura-check results/", True),
    ("pip install senbonzakura-check", False),
    ("python -m senbonzakura doctor", False),
    ("python -m senbonzakura_check results/", False),
    ("a senbonzakura run produced it", False),
    ("senbonzakura needs torch", False),
    ("senbonzakura 0.6.0", False),
    ("senbonzakura_check.cli", False),
    ("from senbonzakura import dataset", False),
    ("senbonzakura-check 0.5.0", False),
])
def test_the_guard_flags_the_bare_form_and_passes_the_rest(text, flagged):
    """Pins the rule itself, so a change to the regex that over- or under-matches fails here."""
    assert bool(_violations_in(text)) is flagged, text


@pytest.mark.parametrize(("text", "flagged"), [
    ("run pip install senbonzakura", True),
    ("pip install 'senbonzakura[hub]'", True),
    ("    python -m pip install --upgrade x", True),
    ("uv pip install nvidia-ml-py", True),
    ("pipx install senbonzakura", True),
    ("%pip install --quiet senbonzakura", True),
    ("!pip install senbonzakura", True),
    ("pip install --force-reinstall .", False),
    # The checker folder went when the checker was folded into the engine, so installing it is
    # no longer a clone install.
    ("pip install ./checker", True),
    ("pip install '.[hub]'", False),
    ("pip install .", False),
    ("pip install ..\\evil", True),
    ("uv sync --extra dev", False),
    ("pip installs happily on a Mac", False),
    ("the tip install is fine", False),
    ("-mpip install .", False),
])
def test_the_guard_flags_every_way_of_telling_somebody_to_pip_install(text, flagged):
    """Pins the install rule the same way: pip, pipx and uv pip, in any shell or notebook prefix."""
    assert bool(_pip_violations_in(text)) is flagged, text


#: A pip run that a machine executes or a reader copies: a workflow step, a script or a document.
#: The uv form is not matched, because uv is the install path. Every live install has moved to uv,
#: so the only pip runs left are prose quotations of history, and each is listed below with its
#: count. The guard fails on any new mention, and a count that falls must be lowered here.
PIP_RUN = re.compile(
    r"(?<![\w.-])(?<!uv )(?:pip3?|pipx)\s+install\b(?!" + CLONE_TARGET + r")"
    r"|python3?\s+-m\s+pip\s+install\b(?!" + CLONE_TARGET + ")")
#: The file kinds a tracked command can live in. Vendored code, fixtures and build output are skipped
#: by DOC_SKIP_DIRS, the same walk the documentation guard uses.
RUN_SUFFIXES = (".py", ".rs", ".sh", ".ps1", ".md", ".yml", ".yaml", ".toml", ".txt", ".lock",
                ".ipynb", ".tape", ".cfg")

#: Prose that names a pip install and is not run by anybody: a changelog entry, a maintainer
#: runbook, a docstring or comment that explains a past defect, a test that quotes a user's command.
#: Each count is a ceiling, and it only goes down: an entry above what the file now holds fails.
PIP_RUN_QUOTED = {
    # The fresh install job bootstraps uv through the Python on the runner, which is the one place a
    # package index install is wanted: it checks that a bare machine can reach the clone install.
    ".github/workflows/fresh-install.yml": 1,
    # One live pip run, kept on purpose. supply-chain.yml asks pip for a dry run with --no-index over the
    # downloaded wheels, as a second, independent check of the lock hashes beside uv. It installs
    # nothing; it makes pip itself confirm the install set, so a uv-side mistake cannot pass both checks.
    ".github/workflows/supply-chain.yml": 1,
    # Four past entries, and two annotations (December 2026) that quote the withdrawn install line in order to say
    # it no longer works.
    "CHANGELOG.md": 6,
    "RELEASING.md": 2,
    "constraints/floors.txt": 1,
    "constraints/loaders.lock": 1,
    "constraints.txt": 1,
    "pyproject.toml": 5,
    "setup.py": 0,
    "src/senbonzakura/preflight.py": 1,
    "src/senbonzakura/doctor.py": 1,
    "src/senbonzakura/entry.py": 1,
    "src/senbonzakura/interactive.py": 2,
    "src/senbonzakura/livedisplay.py": 2,
    "src/senbonzakura/trackbuild.py": 1,
    "tests/test_a_missing_dependency_is_found_before_the_model_loads.py": 1,
    "tests/test_dataset_preflight.py": 1,
    "tests/test_declared_floors.py": 1,
    "tests/test_docs_match_the_package.py": 7,
    "tests/test_doctor.py": 3,
    "tests/test_doctor_survives_a_torch_that_will_not_load.py": 1,
    "tests/test_envsetup.py": 1,
    "tests/test_model_formats_real.py": 1,
    "tests/test_modelload.py": 6,
    "tests/test_no_bare_command_in_user_text.py": 18,
    "tests/test_package_imports.py": 1,
    "tests/test_platform_wheel.py": 2,
    "tests/test_say_wraps_prose_and_nothing_else.py": 1,
    "tests/test_startup_cost.py": 2,
    "tests/test_the_bundled_prompt_count_is_derivable.py": 1,
    "tests/test_the_consequence_comes_before_the_instruction.py": 2,
    "tests/test_the_dashboard_says_what_it_measured.py": 4,
    "tests/test_the_gates_are_actually_wired_into_ci.py": 1,
    "tests/test_the_man_synopsis_names_real_flags.py": 1,
    "tests/test_torch_free.py": 2,
    "tests/test_track_preflights_the_writer.py": 3,
    "tests/test_trackio.py": 1,
    "tools/ci/audit_env.py": 2,
    "tools/ci/check_wheel.py": 1,
}


def _pip_run_counts():
    counts = {}
    for path in tracked_files(REPO):
        relative = path.relative_to(REPO)
        if any(part in DOC_SKIP_DIRS or (part.startswith(".") and part != ".github")
               for part in relative.parts):
            continue
        if path.suffix not in RUN_SUFFIXES and not path.name.startswith("Dockerfile"):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        found = len(PIP_RUN.findall(text))
        if found:
            counts[relative.as_posix()] = found
    return counts


def test_no_tracked_file_runs_pip_beyond_the_reviewed_count():
    over = [f"{name}: {found} found, {PIP_RUN_QUOTED.get(name, 0)} allowed"
            for name, found in _pip_run_counts().items() if found > PIP_RUN_QUOTED.get(name, 0)]
    assert not over, (
        "These files name a pip install beyond the reviewed count. uv is the only install path, so "
        "write `uv sync` or `uv pip install` instead. A prose quotation of history goes on "
        "PIP_RUN_QUOTED with a reason, and it is never a live command:\n  " + "\n  ".join(over))


def test_the_reviewed_pip_counts_only_go_down():
    counts = _pip_run_counts()
    stale = [f"{name}: {ceiling} allowed, {counts.get(name, 0)} found"
             for name, ceiling in PIP_RUN_QUOTED.items() if counts.get(name, 0) < ceiling]
    assert not stale, (
        "These reviewed counts are higher than what the file now holds. Lower them to match, so "
        "a quotation removed later cannot quietly leave room for a new one:\n  " + "\n  ".join(stale))


@pytest.mark.parametrize(("text", "flagged"), [
    ("    pip install -e .[dev]", True),
    ('    python -m pip install "uv==0.11.15"', True),
    ("RUN pipx install ruff", True),
    ("    uv pip install --python x torch", False),
    ("uv sync --extra dev", False),
    ("the pipeline installs nothing", False),
    ("pip installs happily", False),
])
def test_the_run_guard_flags_pip_and_not_the_uv_form(text, flagged):
    """Pins the rule the tracked-file guard uses, so a change to the regex fails here first."""
    assert bool(PIP_RUN.search(text)) is flagged, text
