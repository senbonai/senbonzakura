# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Build metadata that `pyproject.toml` cannot express.

Every wheel is platform-specific, because the package carries a compiled Rust extension (`rust/`,
installed as `senbonzakura._native`). The llama.cpp binaries are added to a wheel only when they
are vendored in the tree, and the wheel is tagged for the platform they were built for. A platform
with no wheel installs from the source distribution, which needs a Rust toolchain.

Build with `python -m build`. To include the llama.cpp binaries, run
`python tools/packaging/vendor_llama.py` first.
"""

import datetime
import json
import os
import pathlib
import subprocess

from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.dist import Distribution
from setuptools_rust import Binding, RustExtension

#: Where `tools/packaging/vendor_llama.py` places what it fetches.
ROOT = pathlib.Path(__file__).resolve().parent
VENDOR_BIN = ROOT / "src" / "senbonzakura" / "vendor" / "bin"
#: Where setuptools stages the package before it builds a wheel.
STAGED_BIN = ROOT / "build" / "lib" / "senbonzakura" / "vendor" / "bin"


#: Written at build time and shipped in the wheel. Kept out of git, because it is generated per build.
BUILD_STAMP = ROOT / "src" / "senbonzakura" / "_build.py"


def _commit_for_this_build():
    """The commit these artefacts come from, or None if it cannot be known.

    Reads `SENBON_BUILD_COMMIT` first, then `git rev-parse HEAD`.
    """
    env = os.environ.get("SENBON_BUILD_COMMIT", "").strip()
    if env:
        return env
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    sha = out.stdout.strip()
    return sha if out.returncode == 0 and sha else None


def _write_build_stamp():
    """Record the commit, unless that would replace a known one with nothing.

    The wheel is built from the sdist in a directory with no `.git`, so an unknown commit must not
    overwrite a stamp that is already there.
    """
    commit = _commit_for_this_build()
    if commit is None and BUILD_STAMP.exists():
        return
    BUILD_STAMP.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat()
    commit_literal = "None" if commit is None else json.dumps(commit)
    BUILD_STAMP.write_text(
        "# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0\n"
        "# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>\n"
        "# Author:  Daniel Iwugo\n"
        "# Generated at build time by setup.py. Not in git; see setup.py for why it exists.\n"
        f"COMMIT = {commit_literal}\n"
        f"BUILT_AT = {json.dumps(now)}\n",
        encoding="utf-8")


_write_build_stamp()

#: What `cargo llvm-cov show-env` exports, and the crate list its rustc wrapper reads.
COVERAGE_CRATES_ENV = "__CARGO_LLVM_COV_RUSTC_WRAPPER_CRATE_NAMES"
#: The `rustc --crate-name` of everything `rust/Cargo.toml` builds: the library and its path crate.
NATIVE_CRATE_NAMES = ("_native", "sz_scan", "build_script_build")


def add_native_crates_to_coverage(environ):
    """Let the coverage wrapper instrument `senbonzakura._native`, and do nothing outside coverage.

    `show-env` never sets RUSTFLAGS. It exports the flags inside a rustc wrapper, which applies them only to crates
    named in `COVERAGE_CRATES_ENV`, and that list holds the members of the workspace `show-env` ran in. The
    extension is built here, from another workspace, so the wrapper passed it over and the child that loaded it
    wrote no profile. Naming its crates in the same list is the whole fix; the flags stay show-env's own.

    With the variable absent (every release build) nothing is touched.
    """
    current = environ.get(COVERAGE_CRATES_ENV)
    if not current:
        return
    names = current.split(",")
    environ[COVERAGE_CRATES_ENV] = ",".join(names + [n for n in NATIVE_CRATE_NAMES if n not in names])


add_native_crates_to_coverage(os.environ)


def vendored_platforms():
    """Platform directories that actually hold an executable, not merely exist."""
    if not VENDOR_BIN.is_dir():
        return []
    return sorted(d.name for d in VENDOR_BIN.iterdir()
                  if d.is_dir() and any(d.glob("llama-quantize*")))


def _staged_platforms():
    if not STAGED_BIN.is_dir():
        return []
    return sorted(d.name for d in STAGED_BIN.iterdir()
                  if d.is_dir() and any(d.glob("llama-quantize*")))


class _PlatformAwareWheel(bdist_wheel):
    def finalize_options(self):
        super().finalize_options()
        found = vendored_platforms()

        stale = [x for x in _staged_platforms() if x not in found]
        if stale:
            raise SystemExit(
                f"build/lib/ still holds binaries for {', '.join(stale)}, which are not in the "
                f"source tree. They would be copied into this wheel while its tag says otherwise. "
                f"Remove the build directory and try again:  rm -rf build/")

        if not found:
            return
        if len(found) > 1:
            raise SystemExit(
                f"binaries for {len(found)} platforms are vendored ({', '.join(found)}), and a "
                f"wheel can carry one. Build each platform's wheel on (or for) that platform: "
                f"`python tools/packaging/vendor_llama.py --platform <key>` then `python -m build`.")
        # Not pure: setuptools then tags the wheel for the running interpreter's platform, and
        # pip on any other platform refuses it instead of installing a binary it cannot run.
        self.root_is_pure = False

    def get_tag(self):
        """`cp310-abi3-<platform>`: one wheel for CPython 3.10 and every release after it.

        The minimum matches the `abi3-py310` feature in `rust/Cargo.toml`.
        """
        _python, _abi, plat = super().get_tag()
        return "cp310", "abi3", plat


class _BinaryDistribution(Distribution):
    """Declares platform-specific content, so the binaries install under platlib, not purelib."""

    def has_ext_modules(self):
        return True


#: The compiled half. `rust/Cargo.toml` is the crate; `senbonzakura._native` is where it installs.
#: The leading underscore marks it private to the package; the Python-facing surface wraps it.
RUST = [
    RustExtension(
        "senbonzakura._native",
        path="rust/Cargo.toml",
        binding=Binding.PyO3,
        py_limited_api=True,
        debug=False,
    )
]

setup(
    distclass=_BinaryDistribution,
    cmdclass={"bdist_wheel": _PlatformAwareWheel},
    rust_extensions=RUST,
)
