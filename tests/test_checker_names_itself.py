# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The checker can say which build it is, and names the command the reader actually typed.

WHAT PROMPTED IT, 2026-09-26

Two readers with no knowledge of this project used the checker and hit the same pair of small
things, both of which matter more to the audience this distribution exists for than to anyone else.

`senbonzakura-check --version` raised argparse's "unrecognised arguments" and exited 2. This package
is documented for continuous integration, where the entire point is recording what gated a build, so
a pipeline asking which checker ran got a usage block and a failure. The abliterator has carried
`--version` from the start; the gap survived in the smaller package because nobody ran it there.

The usage line said `senbonzakura check` whatever it was reached by. That is right when both
distributions are installed, where the two spellings are one command reached two ways. It is wrong
for the reader this package is FOR: the sceptic who installed the checker alone to avoid PyTorch,
who copies the usage line and finds no such command. One of them did copy it.

Neither is a wrong number. Both are the tool being unable to answer a question about itself, in a
tool whose whole argument is that claims should be checkable.
"""
import importlib.machinery
import subprocess
import sys
from pathlib import Path

import pytest
from senbonzakura.checker._version import __version__
from senbonzakura.checker.cli import _invoked_as, build_parser

CHECKER_SRC = Path(__file__).resolve().parent.parent / "checker" / "src"


def test_the_parser_offers_a_version_flag():
    """Read off the parser, so this holds however the command was reached."""
    flags = {opt for action in build_parser()._actions for opt in action.option_strings}
    assert "--version" in flags, (
        "`--version` is gone. A build that cannot say which build it is cannot gate anything, and "
        "this distribution is documented for exactly that job.")


def test_the_version_is_the_checkers_own_name_and_number(capsys):
    """`action="version"` exits 0 through SystemExit; anything else is the old exit-2 failure."""
    with pytest.raises(SystemExit) as exit_info:
        build_parser().parse_args(["--version"])
    assert exit_info.value.code == 0, (
        f"`--version` exited {exit_info.value.code}. It used to exit 2 with a usage block, which is "
        f"what a pipeline recording its gate received.")
    printed = capsys.readouterr().out.strip()
    assert printed == f"senbonzakura-check {__version__}", (
        f"`--version` printed {printed!r}. It names this distribution rather than the abliterator, "
        f"because the two ship separately and a bug report has to be traceable to one of them.")


@pytest.mark.parametrize(("running_as", "expected"), [
    pytest.param("senbonzakura.__main__", "python -m senbonzakura check", id="via-the-abliterator"),
    pytest.param("senbonzakura_check.__main__", "python -m senbonzakura_check", id="via-the-checker"),
    pytest.param(None, "python -m senbonzakura_check", id="not-run-as-a-module"),
])
def test_the_usage_line_names_the_route_it_was_reached_by(monkeypatch, running_as, expected):
    """The `senbonzakura-check` console script was removed, so the usage line names the module
    route that exists. The abliterator reaches this parser through its own module and says so.
    """
    spec = None if running_as is None else importlib.machinery.ModuleSpec(running_as, None)
    monkeypatch.setattr(sys.modules["__main__"], "__spec__", spec)
    assert _invoked_as() == expected


def test_it_really_names_itself_when_run_as_a_module():
    """The unit tests above fake the running module. This one runs it the way a pipeline does.

    Worth the subprocess: `prog` is computed at parser-build time from the running module, and a
    refactor that cached the parser or moved the call earlier would pass every test above and still
    print the wrong route to a real user. The command must also exit 0, which is the only thing a
    `python -m senbonzakura_check --help` step in CI.
    """
    done = subprocess.run(
        [sys.executable, "-m", "senbonzakura_check", "--help"],
        capture_output=True, text=True, timeout=60, check=False,
        env={"PYTHONPATH": str(CHECKER_SRC), "PATH": "/usr/bin:/bin"})
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("usage: python -m senbonzakura_check"), done.stdout
