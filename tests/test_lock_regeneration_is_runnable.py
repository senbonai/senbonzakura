# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The lockfile's documented regeneration command and the script that runs it cannot disagree.

WHY THIS EXISTS

`.github/workflows/supply-chain.yml` goes red whenever a pin moves and `requirements.lock` was not
regenerated in the same commit. That is correct, and it is only fair if regenerating is a command
somebody can actually run. Before this, the recipe lived in a comment in the lockfile's header and
nothing checked that the comment stayed true: the day `uv` renamed a flag or the pinned Python
moved, the job would have gone red for a reason nobody could fix from the file it pointed at.

So `tools/packaging/regenerate_lock.sh` holds the command, the lockfile header documents it, and
this holds the two together. It is the same shape as `test_declared_floors.py`, which keeps
`constraints.txt` and `requirements.lock` naming the same versions, and the same shape as
`test_accepted_advisories.py`, which fails when the pin an accepted advisory was assessed against
moves. A rule enforced by somebody remembering it is the gate this project keeps watching fail.

WHY THE SCRIPT LIVES IN tools/packaging/ AND NOT IN scripts/

It was written in `scripts/` first, which would have made this whole test a lie. `/scripts/` is in
`.git/info/exclude` alongside `/.githooks/` and the private tree, so nothing in it is tracked and
nothing in it reaches a clone. The script would have existed on one machine, `requirements.lock`
would have pointed at a path no reader has, and **this test would have failed in CI for the one
reason it was never meant to**: asserting the existence of a file the checkout cannot contain.
Caught by running `git check-ignore` on the new file rather than assuming a new path under a
familiar directory is tracked. `tools/` is tracked; `scripts/` is operator-local.

WHAT THIS DOES NOT DO

It does not run `uv`, and it does not regenerate anything. `uv` is not a declared dependency of
this project and a test that shells out to a package manager over the network is a test that fails
for reasons that have nothing to do with the assertion. This checks that the two recorded forms of
one command agree, which is the drift that actually happens.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "tools" / "packaging" / "regenerate_lock.sh"
LOCK = ROOT / "requirements.lock"


def test_the_script_exists_and_is_executable():
    """A runbook that is not executable is a comment with a shebang."""
    assert SCRIPT.is_file(), f"{SCRIPT} is missing, and the lockfile header points at it"
    import os
    assert os.access(SCRIPT, os.X_OK), (
        f"{SCRIPT.name} is not executable, so the command the lockfile documents cannot be run "
        f"the way it is documented."
    )


def _script_command() -> str:
    """Ask the script itself, so this reads its definition rather than a copy of it."""
    proc = subprocess.run(
        [str(SCRIPT), "--print-command"],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, (
        f"{SCRIPT.name} --print-command exited {proc.returncode}: {proc.stderr.strip()}"
    )
    return proc.stdout.strip()


def _header_command() -> str:
    """The command as the lockfile's own header documents it."""
    header = LOCK.read_text(encoding="utf-8")
    # Only the header, which is everything above the first pin. A `uv pip compile` string further
    # down would not be the documented recipe, and matching it would make this test pass on the
    # wrong line. This is the slicing mistake that cost a false finding during the design of the
    # verification job: take the region deliberately, not a fixed number of lines.
    first_pin = re.search(r"^[A-Za-z0-9_.-]+==", header, flags=re.MULTILINE)
    assert first_pin, "requirements.lock names no pinned versions, so it has no header to read"
    found = re.findall(r"uv export[^\n]*", header[: first_pin.start()])
    assert found, (
        "requirements.lock's header no longer documents a `uv export ...` command. The header is "
        "what a reader reaches for when the verification job goes red."
    )
    assert len(found) == 1, (
        f"the header documents {len(found)} different export commands: {found}. One of them is "
        f"the real one and a reader cannot tell which."
    )
    return found[0].strip()


@pytest.mark.skipif(sys.platform == "win32", reason="the script is bash; CI runs it on Linux")
def test_the_script_and_the_lockfile_header_agree_on_the_command():
    """The assertion this file exists for."""
    assert _script_command() == _header_command(), (
        f"tools/packaging/regenerate_lock.sh runs:\n    {_script_command()}\n"
        f"requirements.lock's header documents:\n    {_header_command()}\n"
        f"These have to be the same command. If the regeneration recipe changed, change it in "
        f"both places in the same commit."
    )


@pytest.mark.skipif(sys.platform == "win32", reason="the script is bash; CI runs it on Linux")
def test_the_command_exports_the_locked_closure_with_hashes():
    """`--frozen` and `--no-hashes` decide what this file is, so neither may drift.

    `--frozen` makes the export read uv.lock as it stands. Without it uv may re-check or re-resolve
    against the index, and the file would describe today's releases under the lock's name. Hashes
    are on by default in `uv export`, and the verification job has nothing to verify without them,
    so `--no-hashes` is refused outright. `--no-emit-project` keeps the project itself out of its
    own pin list, where a path could not carry a hash.
    """
    command = _script_command()
    for flag in ("--frozen", "--no-emit-project"):
        assert flag in command, (
            f"{flag} is missing from the regeneration command. It is load-bearing: see this "
            f"test's docstring and the lockfile's header."
        )
    assert "--no-hashes" not in command, (
        "the regeneration command omits hashes, so the lockfile would verify nothing. Remove "
        "--no-hashes; it belongs only in the constraints export."
    )


def test_the_lockfile_documents_an_install_command_that_actually_works():
    """Every documented install command for requirements.lock must run the way it is written.

    The lock holds the whole closure, so `--require-hashes` is the install and is what makes the
    hashes bite. A command that omits it installs the same versions without checking their bytes,
    which is exactly the reader the file exists to protect. A documented command that does not
    run is worse than no command, because a reader concludes the file is broken rather than the
    instruction.
    """
    header = LOCK.read_text(encoding="utf-8")
    first_pin = re.search(r"^[A-Za-z0-9_.-]+==", header, flags=re.MULTILINE)
    assert first_pin
    head = header[: first_pin.start()]
    documented = [
        line for line in head.splitlines()
        if "install" in line and "requirements.lock" in line
    ]
    assert documented, "the header documents no install command for requirements.lock"
    for line in documented:
        assert "--require-hashes" in line, (
            f"the header documents `{line.strip().lstrip('# ')}`, which installs without checking "
            f"the hashes this file records. It needs --require-hashes."
        )
        assert "--extra-index-url" in line, (
            f"the header documents `{line.strip().lstrip('# ')}`, which cannot find the +cpu torch "
            f"pin, because that wheel is only on the PyTorch index."
        )


@pytest.mark.skipif(sys.platform == "win32", reason="the script is bash; Windows runs it through no shell here")
def test_the_script_finds_the_repository_root_from_where_it_lives(tmp_path):
    """The script moved to `tools/packaging/` and kept a root of one level up, which is `tools/`.

    Run from there it refused with "uv.lock is missing" on every machine, because the lock is at the
    repository root. Found on 2026-12-20, the first time it was run after the move. A `uv` that only
    fails is put first on PATH, so getting as far as calling it proves the script found uv.lock and
    constraints.txt at the real root, and the refusal shows the lockfile was left alone.
    """
    import os

    fake = tmp_path / "uv"
    fake.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    fake.chmod(0o755)
    before = LOCK.read_bytes()
    env = {**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ.get('PATH', '')}",
           "TMPDIR": str(tmp_path)}
    proc = subprocess.run([str(SCRIPT)], capture_output=True, text=True, env=env, cwd=str(tmp_path),
                          timeout=60, check=False)
    assert proc.returncode == 1, proc.stderr
    assert "uv.lock is missing" not in proc.stderr, (
        f"{SCRIPT.name} looked for uv.lock somewhere other than the repository root: {proc.stderr}")
    assert "uv export failed. requirements.lock is unchanged." in proc.stderr, proc.stderr
    assert LOCK.read_bytes() == before, "a failed export changed requirements.lock"
