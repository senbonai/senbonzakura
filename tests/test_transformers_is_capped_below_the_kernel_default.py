# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Every declaration of transformers admits exactly the release the decision log approved.

WHY THIS EXISTS

transformers 5.25.0 enables kernels by default in `from_pretrained`, and every later release keeps
them on. The load helper opts out, but the opt-out is the first layer only. The second is the
declared range: a `pyproject.toml` with a bare floor, or a lock file that drifted, would let a fresh
install land on a release nobody measured and change every number without any change in our code.

The approved release and the decision that approved it live in `open/transformers-approval.toml`.
This test reads every declaration of transformers in the three packages (pyproject files, uv lock
files, and pinned requirement and constraint files) and fails if any of them admits a release other
than the approved one. It also fails if the approval file has no decision reference or does not
record the kernel opt-out, so moving the version or the kernel setting cannot happen without a new
decision. Synthetic cases prove the scanner reports bad declarations, so a scanner that quietly
finds nothing cannot pass.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from tomlread import tomllib

REPO = Path(__file__).resolve().parents[1]
SKIPPED_DIRS = {".git", ".venv", "venv", "node_modules", "target", "build", "dist"}
APPROVAL_FILE = REPO / "transformers-approval.toml"


def _closed_root() -> Path | None:
    """Where the closed side's workbench and desktop trees are, or None in a checkout that has only the engine.

    A public checkout has no closed side, so its scan covers the engine alone. In the combined checkout the
    closed repository is mounted at `proprietary/`; the earlier single-repository layout kept the same trees
    beside the engine's folder instead.
    """
    for candidate in (REPO / "proprietary", REPO.parent):
        if (candidate / "workbench" / "pyproject.toml").is_file():
            return candidate
    return None


CLOSED = _closed_root()

APPROVAL = tomllib.loads(APPROVAL_FILE.read_text(encoding="utf-8"))
APPROVED_VERSION = APPROVAL["version"]

#: Releases a declaration is probed against. The approved release is always added, and the kernel
#: default line (5.25) is probed on both sides of it, so a range that stops short or runs past is
#: caught. A specifier must admit the approved release and nothing else among these probes.
PROBES = tuple(sorted({"5.10.1", "5.25.0rc1", "5.25.0", "5.25.1", "5.27.0", "5.99.0", "6.0.0", APPROVED_VERSION}))


def _admitted_probes(specifier: str) -> set[str]:
    spec = SpecifierSet(specifier)
    return {version for version in PROBES if spec.contains(version, prereleases=True)}


def _is_wrong_release(specifier: str) -> bool:
    return _admitted_probes(specifier) != {APPROVED_VERSION}


def _toml_declarations(node, found):
    """Every table that names transformers, with its specifier or its resolved version."""
    if isinstance(node, dict):
        if node.get("name") == "transformers":
            if "specifier" in node:
                found.append(node["specifier"])
            elif "version" in node:
                found.append(f"=={node['version']}")
        for value in node.values():
            _toml_declarations(value, found)
    elif isinstance(node, list):
        for value in node:
            _toml_declarations(value, found)
    return found


def _pyproject_declarations(text: str) -> list[str]:
    data = tomllib.loads(text)
    project = data.get("project", {})
    strings = list(project.get("dependencies", []))
    for group in project.get("optional-dependencies", {}).values():
        strings.extend(group)
    return [str(Requirement(s).specifier) for s in strings if Requirement(s).name == "transformers"]


def _text_declarations(text: str) -> list[str]:
    found = []
    for raw in text.splitlines():
        head = raw.split("#", 1)[0].rstrip().rstrip("\\").strip()
        rest = head[len("transformers"):]
        if head.startswith("transformers") and (not rest or rest[0] in "=<>~!;[ "):
            found.append(str(Requirement(head).specifier))
    return found


def declarations_in(path: Path, text: str) -> list[str]:
    """The version specifier of every transformers declaration in one file, read by the file's format."""
    if path.name == "uv.lock":
        return _toml_declarations(tomllib.loads(text), [])
    if path.name == "pyproject.toml":
        return _pyproject_declarations(text)
    return _text_declarations(text)


_LOCK_NAME = re.compile(r"(^|[-_.])lock")


def _is_declaration_file(relative: Path) -> bool:
    name = relative.name
    if name in {"pyproject.toml", "uv.lock"} or name.endswith(".lock"):
        return True
    if not name.endswith(".txt"):
        return False
    return "requirements" in name or "constraints" in relative.parts or bool(_LOCK_NAME.search(name))


def _declaration_files():
    """Every (path, name relative to its own repository root) that may declare transformers."""
    trees = [(REPO, REPO, {"proprietary"})]
    if CLOSED is not None:
        trees += [(CLOSED / "workbench", CLOSED, set()), (CLOSED / "desktop", CLOSED, set())]
    for tree, base, extra_skips in trees:
        for directory, subdirectories, names in os.walk(tree):
            subdirectories[:] = sorted(d for d in subdirectories if d not in SKIPPED_DIRS | extra_skips)
            for name in sorted(names):
                path = Path(directory, name)
                relative = path.relative_to(base)
                if _is_declaration_file(relative):
                    yield path, relative


#: GPU pod experiment locks that stay on an older release on purpose. transformers 5.20.1 is the one named
#: exception to the pod lock's upload-age rule (Q-174.2). The pod runs are resolved at that release, and
#: the release predates the kernel default, so kernels are off for them without any opt-out. The kernel risk
#: this file guards against does not reach them. The exemption is kept until those pod runs are re-measured
#: on the approved stack, which is recorded in private/plans/2026-12-17-rebaseline-inventory.md, section 1.
#: A pin is exempt only while it is exactly the release named here, and
#: `test_a_pod_exemption_is_still_needed_and_still_predates_the_kernel_default` fails the moment the file
#: moves on or the release stops predating the default.
PRE_KERNEL_PINS = {
    "workbench/tools/experiments/pod/lock-cu126.txt": "5.20.1",
    "workbench/tools/experiments/pod/lock-cu128.txt": "5.20.1",
}


def _is_exempt(relative: str, spec: str) -> bool:
    return relative in PRE_KERNEL_PINS and spec == f"=={PRE_KERNEL_PINS[relative]}"


def _wrong(path: Path, text: str) -> list[str]:
    return [spec for spec in declarations_in(path, text) if _is_wrong_release(spec)]


def test_every_declaration_of_transformers_admits_exactly_the_approved_release():
    checked = {}
    violations = {}
    for path, name in _declaration_files():
        text = path.read_text(encoding="utf-8")
        found = declarations_in(path, text)
        relative = name.as_posix()
        if found:
            checked[relative] = found
        bad = [spec for spec in found if _is_wrong_release(spec) and not _is_exempt(relative, spec)]
        if bad:
            violations[relative] = bad
    assert "pyproject.toml" in checked, "the scanner found no transformers declaration in the engine"
    if CLOSED is not None:
        assert "workbench/pyproject.toml" in checked, "the scanner found no transformers declaration in workbench/"
    assert violations == {}, (
        f"these declarations do not admit exactly transformers {APPROVED_VERSION} "
        f"(approved by {APPROVAL['decision']}): {violations}"
    )


def test_the_approval_file_names_a_decision_and_keeps_kernels_off():
    assert re.fullmatch(r"\d+\.\d+\.\d+", APPROVED_VERSION), "the approved version must be an exact release"
    assert re.fullmatch(r"Q-\d+", APPROVAL["decision"]), "the approval must cite a decision-log number"
    assert APPROVAL["use_kernels"] is False, "transformers kernels must stay off for every load"


def test_a_bare_floor_in_pyproject_is_reported():
    text = '[project]\ndependencies = ["transformers>=5.10.1"]\n'
    assert _wrong(Path("pyproject.toml"), text) == [">=5.10.1"]


def test_the_old_cap_below_the_kernel_default_is_reported_once_the_release_is_approved():
    text = '[project]\ndependencies = ["transformers>=5.10.1,<5.25"]\n'
    assert _wrong(Path("pyproject.toml"), text) == ["<5.25,>=5.10.1"]


def test_a_range_admitting_only_the_approved_release_is_accepted():
    text = '[project]\ndependencies = ["transformers>=5.26.0,<5.27"]\n'
    assert _wrong(Path("pyproject.toml"), text) == []


def test_a_range_that_runs_past_the_approved_release_is_reported():
    text = '[project]\ndependencies = ["transformers>=5.26.0"]\n'
    assert _wrong(Path("pyproject.toml"), text) == [">=5.26.0"]


def test_an_optional_extra_with_a_bare_floor_is_reported():
    text = '[project.optional-dependencies]\nquant = ["transformers>=5.10.1"]\n'
    assert _wrong(Path("pyproject.toml"), text) == [">=5.10.1"]


def test_a_pin_to_an_unapproved_kernel_default_release_is_reported_in_a_requirements_file():
    text = "transformers==5.25.0 \\\n    --hash=sha256:abc\n"
    assert _wrong(Path("requirements.lock"), text) == ["==5.25.0"]


def test_a_pin_to_an_older_release_is_reported_in_a_requirements_file():
    text = "# a comment\ntransformers==5.13.1 \\\n    --hash=sha256:abc\n"
    assert _wrong(Path("requirements.lock"), text) == ["==5.13.1"]


def test_a_pin_to_the_approved_release_is_accepted_in_a_requirements_file():
    text = f"transformers=={APPROVED_VERSION} \\\n    --hash=sha256:abc\n"
    assert _wrong(Path("requirements.lock"), text) == []


def test_a_locked_resolution_of_an_unapproved_release_is_reported():
    text = (
        '[[package]]\nname = "transformers"\nversion = "5.25.1"\n'
        '[[package]]\nname = "app"\n'
        'dependencies = [{ name = "transformers", version = "5.25.1" }]\n'
        'metadata = { requires-dist = [{ name = "transformers", specifier = ">=5.10.1" }] }\n'
    )
    bad = _wrong(Path("uv.lock"), text)
    assert "==5.25.1" in bad and ">=5.10.1" in bad


def test_a_locked_resolution_of_the_approved_release_is_accepted():
    text = (
        f'[[package]]\nname = "transformers"\nversion = "{APPROVED_VERSION}"\n'
        f'metadata = {{ requires-dist = [{{ name = "transformers", specifier = ">={APPROVED_VERSION},<5.27" }}] }}\n'
    )
    assert _wrong(Path("uv.lock"), text) == []


def test_a_comment_mentioning_transformers_is_not_a_declaration():
    text = "# transformers>=5.10.1 was the old floor\nnumpy==2.4.0\n"
    assert _text_declarations(text) == []


def test_a_pod_exemption_is_still_needed_and_still_predates_the_kernel_default():
    """An exemption is an allowance. It must still match a live pin and must still be safe to allow."""
    if CLOSED is None:
        pytest.skip("the pod locks are on the closed side, which this checkout does not have")
    for relative, version in PRE_KERNEL_PINS.items():
        assert (CLOSED / relative).is_file(), f"{relative} is exempt but no longer exists"
        found = declarations_in(CLOSED / relative, (CLOSED / relative).read_text(encoding="utf-8"))
        assert found == [f"=={version}"], f"{relative} no longer pins exactly {version}: {found}"
        assert _release_tuple_of(version) < (5, 25), (
            f"{version} is at or past the kernel default, so it cannot be exempt")


def _release_tuple_of(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split(".")[:2])
