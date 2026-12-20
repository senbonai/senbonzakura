# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The checker's import closure is the standard library and the checker itself, and nothing else.

WHY THIS IS NOT A WIDER BLOCKLIST

`test_torch_free.py` blocks a fixed list of names, and its bare fixture blocks the names the
engine declares. Both are enumerations, and an enumeration has a hole exactly the size of the
things nobody thought to list. A planted `import numpy` in the checker passes both: numpy is on
neither list, and on any machine with the engine's dependencies it imports successfully, so the
defect is invisible until somebody runs `check` without the deep-learning stack and the checker
falls over. This file states the claim as an allowlist: anything outside the standard library and
`senbonzakura.checker` is refused.

The checker was a separate distribution with `dependencies = []` until it was folded into the
engine as `senbonzakura.checker`. The property it held is kept: reading a result file needs no
torch, so `check` stays fast and runs on any machine. Sitting inside the engine's package makes
the property easier to lose, because every sibling module is now one absolute import away.

Two halves, because each misses something the other catches. The static scan reads every import in
every file, including ones inside a function body that only run on some command, so it cannot be
dodged by reachability. The runtime half imports every module under the allowlist and runs the CLI,
which catches anything reached by name at run time, such as a string handed to `importlib`.
"""
from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest
from tomlread import tomllib

ROOT = Path(__file__).resolve().parent.parent
CHECKER_SRC = ROOT / "src"
CHECKER_PACKAGE = CHECKER_SRC / "senbonzakura" / "checker"
ENGINE_PYPROJECT = ROOT / "pyproject.toml"
RECOVERED_FINDING = ROOT / "tests" / "fixtures" / "recovered" / (
    "2026-07-30-compass-qwen3-1.7b-as-first-published.json")

STDLIB = frozenset(sys.stdlib_module_names)
OWN_NAME = "senbonzakura.checker"
#: The one engine module outside the checker that it may import, by exact name. It imports nothing
#: itself, and it is how the checker reports the engine's version instead of a copy kept in step.
ALLOWED_ENGINE_MODULES = frozenset({"senbonzakura._version"})


def _offending_imports(source, filename="<snippet>"):
    """Every absolute import in `source` whose top-level package is neither stdlib nor the checker.

    Relative imports are the checker importing itself and are always allowed. The walk visits every
    node, so an import inside a function body or a conditional is found the same as one at the top.
    """
    tree = ast.parse(source, filename=filename)
    offenders = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                continue
            names = [node.module or ""]
        else:
            continue
        for name in names:
            top = name.partition(".")[0]
            own = name == OWN_NAME or name.startswith(OWN_NAME + ".") or name in ALLOWED_ENGINE_MODULES
            if top and top not in STDLIB and not own:
                offenders.append((node.lineno, name))
    return offenders


def test_the_checker_imports_nothing_the_engine_declares():
    """The claim the checker's own distribution made with `dependencies = []`, read against the
    engine's dependency list now that the engine is the only distribution.

    The checker had a pyproject of its own whose empty dependency list was the product. Folded into
    the engine, it has none, so the claim is checked from the other side: no package the engine
    declares, torch and the rest, is imported anywhere in the checker. A check that needs one does
    not ship (the v0.8 plan).
    """
    import re

    declared = tomllib.loads(ENGINE_PYPROJECT.read_text(encoding="utf-8"))["project"]["dependencies"]
    names = {re.split(r"[<>=!~;\[ ]", spec.strip(), maxsplit=1)[0].lower().replace("-", "_")
             for spec in declared}
    names |= {"pynvml"}  # nvidia-ml-py is imported under this name
    assert names, "read no dependencies from the engine's pyproject, so this checked nothing"
    found = {}
    for path in sorted(CHECKER_PACKAGE.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                tops = [a.name.partition(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level:
                tops = [(node.module or "").partition(".")[0]]
            else:
                continue
            hits = [t for t in tops if t.lower() in names]
            if hits:
                found.setdefault(str(path.relative_to(ROOT)), []).extend(hits)
    assert not found, (
        f"the checker imports packages the engine declares, so `check` needs them installed: {found}")


def test_every_import_in_the_checker_source_is_stdlib_or_the_checker_itself():
    """The static half. Reads every file, so reachability cannot hide an import."""
    found = {}
    for path in sorted(CHECKER_PACKAGE.rglob("*.py")):
        offenders = _offending_imports(path.read_text(encoding="utf-8"), str(path))
        if offenders:
            found[str(path.relative_to(ROOT))] = offenders
    assert not found, (
        "the checker imports something outside the standard library and itself, which breaks "
        f"`dependencies = []`: {found}")


def test_the_scanner_refuses_a_third_party_import_hidden_in_a_function():
    """The scanner is tested before its silence is trusted.

    A scan that reports nothing on a file it could not parse, or that ignores imports inside a
    function body, reads as a clean checker. Each case below is one way that would happen.
    """
    hidden = "def load():\n    import numpy\n    return numpy\n"
    assert _offending_imports(hidden) == [(2, "numpy")]

    dotted = "from yaml.loader import SafeLoader\n"
    assert _offending_imports(dotted) == [(1, "yaml.loader")]

    upward = "import senbonzakura\n"
    assert _offending_imports(upward) == [(1, "senbonzakura")], (
        "an upward import from the checker into the rest of the engine would put torch back "
        "into the torch-free checker")

    sideways = "from senbonzakura.metrics import wilson_interval\n"
    assert _offending_imports(sideways) == [(1, "senbonzakura.metrics")], (
        "the checker sits inside the engine's package now, so a sibling module is one absolute "
        "import away, and that import is the one that brings torch with it")


def test_the_scanner_stays_quiet_on_what_the_checker_is_allowed_to_do():
    """The other half of the control. A scanner that refuses everything proves nothing."""
    allowed = (
        "import json\n"
        "from __future__ import annotations\n"
        "from pathlib import Path\n"
        "import xml.etree.ElementTree\n"
        "from . import registry\n"
        "from .registry import load_checks\n"
        "from senbonzakura.checker.cli import main\n"
        "from senbonzakura.checker import cardread\n"
        "from senbonzakura._version import __version__\n"
    )
    assert _offending_imports(allowed) == []


def test_the_scanner_reports_a_file_it_cannot_parse_rather_than_passing_it():
    """A file that fails to parse must not read as a clean one. The syntax error is the finding."""
    with pytest.raises(SyntaxError):
        _offending_imports("def broken(:\n")


_PROBE = r"""
import importlib.abc
import pkgutil
import sys

STDLIB = frozenset(sys.stdlib_module_names)
#: The engine's package itself has to be imported to reach the checker inside it, and the checker
#: reads the engine's version module. Both import nothing at load, so allowing them by exact name
#: lets nothing else of the engine in.
ALLOWED_EXACTLY = frozenset({"senbonzakura", "senbonzakura._version"})
OWN = "senbonzakura.checker"


class _Refuse(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        own = name == OWN or name.startswith(OWN + ".")
        if name.partition(".")[0] not in STDLIB and name not in ALLOWED_EXACTLY and not own:
            raise ImportError(f"refused by the stdlib-only gate: {name}", name=name)
        return None


sys.meta_path.insert(0, _Refuse())

from senbonzakura import checker

if not checker.__file__.startswith(sys.argv[1]):
    raise SystemExit(f"loaded the wrong checker: {checker.__file__}")
for info in pkgutil.walk_packages(checker.__path__, "senbonzakura.checker."):
    __import__(info.name)

from senbonzakura.checker.cli import main

raise SystemExit(main([sys.argv[2]]))
"""


def test_the_checker_imports_and_runs_with_nothing_but_the_standard_library(tmp_path):
    """The runtime half, and the claim a stranger's install depends on.

    The probe imports every module of the checker under the allowlist and then runs the CLI over a
    real defective artefact. It must reach a finding (exit 1), not a traceback, and it must be the
    checker in this checkout that answered, which the probe asserts before anything else runs.
    """
    env = dict(os.environ)
    env["PYTHONPATH"] = str(CHECKER_SRC)
    env.pop("PYTHONDONTWRITEBYTECODE", None)
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE, str(CHECKER_SRC), str(RECOVERED_FINDING)],
        capture_output=True, text=True, env=env, cwd=str(tmp_path), timeout=300, check=False)
    assert "Traceback" not in proc.stderr, proc.stderr
    assert proc.returncode == 1, (
        f"the defective artefact should produce a finding (exit 1) with nothing but the standard "
        f"library, got {proc.returncode}:\n{proc.stdout}\n{proc.stderr}")
    assert "a-verdict-that-answers-the-same-to-every-item" in proc.stdout
