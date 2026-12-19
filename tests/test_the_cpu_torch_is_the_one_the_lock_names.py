# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""`uv sync` installs the torch build each extra names, and the lock says so.

WHY THIS FILE EXISTS. The CI jobs that run `uv sync --extra cpu` have no GPU and no disk for the CUDA
build, which pulls in several gigabytes of nvidia-* wheels. The `cpu` extra therefore takes torch from
the CPU index and the `cuda` extra takes it from the cu132 index, and each index is marked `explicit`
so uv never searches it for any other package. macOS has no entry in either index and takes torch from
PyPI through a platform marker. `uv lock --check` does NOT catch the ways that wiring can quietly come
undone: deleting `explicit = true` leaves the resolved versions unchanged, and the lock records no trace
of it. So these tests read both files and state the properties directly.
"""
from pathlib import Path

from tomlread import load

ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = ROOT / "pyproject.toml"
LOCK = ROOT / "uv.lock"

CPU_INDEX_URL = "https://download.pytorch.org/whl/cpu"
CU132_INDEX_URL = "https://download.pytorch.org/whl/cu132"
TORCH_MARKER = "sys_platform != 'darwin'"
CUDA_EXTRA_MARKER = "extra-12-senbonzakura-cuda"


def _pyproject():
    with PYPROJECT.open("rb") as fh:
        return load(fh)


def _lock():
    with LOCK.open("rb") as fh:
        return load(fh)


def test_the_indexes_are_declared_and_explicit():
    indexes = {ix["name"]: ix for ix in _pyproject()["tool"]["uv"].get("index", [])}
    assert indexes["pytorch-cpu"]["url"] == CPU_INDEX_URL
    assert indexes["pytorch-cu132"]["url"] == CU132_INDEX_URL
    for name in ("pytorch-cpu", "pytorch-cu132"):
        assert indexes[name].get("explicit") is True, (
            f"{name} is not explicit, so uv would search it for every package, not only torch")


def test_torch_is_sourced_from_each_extras_index_on_non_macos_and_nothing_else_is():
    sources = _pyproject()["tool"]["uv"]["sources"]
    assert sources["torch"] == [
        {"index": "pytorch-cpu", "extra": "cpu", "marker": TORCH_MARKER},
        {"index": "pytorch-cu132", "extra": "cuda", "marker": TORCH_MARKER},
    ], sources["torch"]
    others = {name for name, spec in sources.items()
              if name != "torch" and spec.get("index") in ("pytorch-cpu", "pytorch-cu132")}
    assert not others, f"packages other than torch are sourced from a torch index: {others}"


def test_every_torch_entry_in_the_lock_comes_from_the_index_its_local_label_names():
    """A `+cpu` build must come from the CPU index, a `+cu132` build from cu132, and a plain release from PyPI.

    macOS is the only platform that takes a plain PyPI release, so a PyPI entry can only be one.
    """
    expected = {"cpu": CPU_INDEX_URL, "cu132": CU132_INDEX_URL}
    torch_entries = [pkg for pkg in _lock()["package"] if pkg["name"] == "torch"]
    assert torch_entries, "the lock does not name torch at all"
    for pkg in torch_entries:
        label = pkg["version"].partition("+")[2]
        registry = pkg["source"]["registry"]
        if label:
            assert expected.get(label) == registry, (
                f"torch {pkg['version']} is resolved from {registry}, not the index its label names")
        else:
            assert registry == "https://pypi.org/simple", (
                f"torch {pkg['version']} is resolved from {registry}, not PyPI")


def test_cuda_libraries_are_only_reachable_through_the_cuda_extra():
    """The CUDA closure is in the lock for the cuda extra, and nothing else pulls it in unconditionally."""
    lock = _lock()
    cuda_names = sorted(
        pkg["name"] for pkg in lock["package"]
        if (pkg["name"].startswith("nvidia-") and pkg["name"] != "nvidia-ml-py") or pkg["name"] == "triton")
    assert cuda_names, "the lock holds no CUDA closure, so the cuda extra would resolve to nothing"
    for name in cuda_names:
        markers = [dep.get("marker", "") for pkg in lock["package"] for dep in pkg.get("dependencies", [])
                   if dep["name"] == name]
        markers += [dep.get("marker", "") for pkg in lock["package"]
                    for group in pkg.get("optional-dependencies", {}).values() for dep in group
                    if dep["name"] == name]
        assert markers, f"{name} is in the lock but nothing depends on it"
        bare = [m for m in markers if CUDA_EXTRA_MARKER not in m]
        assert not bare, f"{name} is reached without the cuda extra: {bare[:1]}"
