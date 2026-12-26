# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Every wait in tools/dev has a deadline, because a call that can block without one hangs the run.

The scanner reads the syntax tree, not the text, so a word in a string or a comment cannot pass or
fail it. The synthetic cases below prove the scanner can see a missing deadline before the real
tree is trusted to have none.
"""
from __future__ import annotations

import ast
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEV = ROOT / "tools" / "dev"

SUBPROCESS_CALLS = {"run", "call", "check_call", "check_output", "Popen"}
NETWORK_CALLS = {"urlopen"}
BLOCKING_METHODS = {"wait", "communicate"}


def _name_and_base(func):
    if isinstance(func, ast.Attribute):
        base = func.value.id if isinstance(func.value, ast.Name) else None
        return func.attr, base
    if isinstance(func, ast.Name):
        return func.id, None
    return None, None


def wait_sites(source, filename="<source>"):
    """Every blocking call in the source, as (line, name, bounded) where bounded means it has a deadline."""
    sites = []
    for node in ast.walk(ast.parse(source, filename=filename)):
        if not isinstance(node, ast.Call):
            continue
        name, base = _name_and_base(node.func)
        has_timeout = any(k.arg == "timeout" for k in node.keywords)
        if (name in SUBPROCESS_CALLS and base == "subprocess") or name in NETWORK_CALLS:
            sites.append((node.lineno, name, has_timeout))
        elif name in BLOCKING_METHODS and isinstance(node.func, ast.Attribute):
            sites.append((node.lineno, name, has_timeout or bool(node.args)))
    return sites


def test_a_subprocess_run_without_a_timeout_is_found():
    assert wait_sites("import subprocess\nsubprocess.run(['x'])\n") == [(2, "run", False)]


def test_a_bounded_run_and_a_bounded_wait_are_accepted():
    source = ("import subprocess\n"
              "subprocess.run(['x'], timeout=5)\n"
              "proc.wait(10)\n"
              "proc.communicate(timeout=1)\n")
    assert all(bounded for _line, _name, bounded in wait_sites(source))


def test_an_unbounded_wait_and_communicate_are_found():
    source = "proc.wait()\nproc.communicate()\n"
    assert [(n, b) for _l, n, b in wait_sites(source)] == [("wait", False), ("communicate", False)]


def test_a_urlopen_without_a_timeout_is_found():
    source = "import urllib.request\nurllib.request.urlopen(req)\n"
    assert wait_sites(source) == [(2, "urlopen", False)]


def test_the_tools_dev_tree_has_no_unbounded_wait():
    files = sorted(DEV.glob("*.py"))
    assert files, f"no tools/dev sources found under {DEV}, so nothing was checked"
    sites = []
    for path in files:
        sites.extend((path.name, *site) for site in wait_sites(path.read_text(encoding="utf-8"), str(path)))
    assert sites, "the scanner found no blocking call at all, so it is not looking at anything"
    unbounded = [s for s in sites if not s[3]]
    assert unbounded == [], f"waits with no deadline: {unbounded}"
