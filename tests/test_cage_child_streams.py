# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo
# Author:  Daniel Iwugo
"""The wall's child can be read, written and killed while another thread waits for it to exit.

The app waits for the exit on its own thread and talks to the child from another, so a method that needed the
child to itself would make every message fail.
"""

from __future__ import annotations

import json
import sys
import threading

import pytest

_native = pytest.importorskip("senbonzakura._native")

if sys.platform.startswith("linux"):
    ENTRY = ["/bin/cat"]
    MOUNTS = [{"kind": "ro-bind", "src": path, "dst": path} for path in ("/usr", "/bin", "/lib", "/lib64")]
elif sys.platform == "win32":
    # Echoes the first line it is given, then waits for a second one, so it is still running to be killed.
    ENTRY = [r"C:\Windows\System32\cmd.exe", "/v:on", "/c", "set /p first=&echo !first!&set /p second="]
    MOUNTS = []
else:
    pytest.skip("there is no wall on this system", allow_module_level=True)


def _child(tmp_path):
    try:
        _native.cage_check_wall()
    except _native.CageRefused as exc:
        pytest.skip(f"no wall can start here: {exc}")
    model, scratch = tmp_path / "model", tmp_path / "scratch"
    model.mkdir()
    scratch.mkdir()
    mounts = [mount for mount in MOUNTS if __import__("os").path.isdir(mount["src"])]
    spec = {"model_dir": str(model), "scratch_dir": str(scratch), "device": "cpu", "entry": ENTRY, "mounts": mounts,
            "wall_seconds": 60}
    return _native.cage_spawn(json.dumps(spec))


def test_the_child_is_written_to_and_killed_while_a_thread_waits_for_it(tmp_path):
    child = _child(tmp_path)
    waiter = threading.Thread(target=child.wait, daemon=True)
    waiter.start()
    try:
        waiter.join(0.5)
        assert waiter.is_alive(), f"the child ended at once: {child.stderr_tail()}"
        child.send(b"hello\n")
        assert child.recv(64, 10000).strip() == b"hello"
    finally:
        child.kill()
    waiter.join(10)
    assert not waiter.is_alive()


def test_a_spec_the_launcher_would_refuse_is_found_without_starting_anything(tmp_path):
    spec = {"model_dir": str(tmp_path), "scratch_dir": str(tmp_path), "device": "cpu", "entry": ["relative"],
            "mounts": []}
    with pytest.raises((_native.CageRefused, ValueError)):
        _native.cage_check_spec(json.dumps(spec))
