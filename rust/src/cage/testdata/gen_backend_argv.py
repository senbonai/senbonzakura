# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Writes the bubblewrap argv that backend.py builds for one fixed spec, as JSON on stdout.

This is the parity fixture for open/rust/src/cage/argv.rs. It is run on the GPU machine, inside the suite
venv, and its output is committed as backend_argv.json. The inputs here must match the inputs the
Rust test builds (the same mounts, the same model folder, the same entry); if one side changes, the
parity test fails and the fixture is regenerated from this file.

Run: python gen_backend_argv.py > backend_argv.json
"""

import json
import sys

from senbonzakura_workbench.sandbox import backend

MODEL = "/fixture/model"
MOUNTS = (
    ("ro-bind", "/usr", "/usr"),
    ("symlink", "usr/bin", "/bin"),
    ("ro-bind", "/opt/venv", "/opt/venv"),
    ("ro-bind", "/opt/src/pkg", "/opt/src/pkg"),
)

spec = backend.Spec(
    argv=("/model/probe.sh",),
    mounts=MOUNTS + (("ro-bind", MODEL, backend.MODEL_DIR),),
    gpu=False,
    env=dict(backend.SANDBOX_ENV),
    work_dir=backend.HOME_DIR,
)

argv = backend.build_argv(spec)
json.dump(
    {"generator": "gen_backend_argv.py", "bwrap": argv[0], "argv": argv},
    sys.stdout,
    indent=2,
)
sys.stdout.write("\n")
