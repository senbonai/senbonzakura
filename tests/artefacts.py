# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""One definition each for "this test needs an artefact that is built, not committed".

WHY THIS FILE EXISTS, AND WHAT IT COST NOT TO HAVE IT

Four artefacts ship inside a release and are deliberately absent from the git tree: the packed
evaluation track, the packed corpora, the vendored `convert_hf_to_gguf.py`, and the vendored
`llama-quantize` binary. The first two are the measuring set, which the desktop app fetches after sign in
and supplies to the engine through SENBONZAKURA_DATA_DIR; the last two are fetched at build time.

A test that needs one of them must SKIP on a checkout and FAIL in a release build, and the project
worked that out twice, in `test_quantise.py` and then again in `test_convert.py`, whose comment
records the discovery in full: "Fifteen of the tests below then FAILED, where the quantise suite
next door SKIPS for the same reason: `git clone && pytest` looked like broken code and was a
missing artefact."

Both times the guard was written into the file where the problem was noticed, and nowhere else.
So `test_dataset_preflight.py`, `test_imatrix.py`, `test_doctor.py`,
`test_method_args.py` and two more in `test_quantise.py` kept failing on any machine without the
artefacts, which is every machine except the author's.

**CI has run on a clean checkout since the beginning, so CI had been red since 2026-08-03: 37 days
and 18 consecutive runs, eight of ten jobs failing, on every platform and every interpreter.** The
README carries a live CI badge, so the public repository and the PyPI page rendered a failing
build that whole time. Nothing surfaced it, and six review passes and an eight-persona panel all
ran the suite locally, where the artefacts exist, and reported it green.

So the guards live here, once, and every file imports them. A guard that is copied is a guard that
drifts, and this one drifted by omission four times.

THE SKIP IS NOT THE HAZARD; A SILENT SKIP IS

`SENBON_REQUIRE_BUNDLED=1` turns every one of these into a hard failure, and `RELEASING.md`
requires it before the wheel is built. A skip is a statement about a source checkout. In a release
it is a defect, because a release that forgot to pack would otherwise go out with no corpus and a
green suite.
"""
import os
import shutil
from functools import cache
from pathlib import Path

import pytest

#: Set by the release build. `RELEASING.md` runs `SENBON_REQUIRE_BUNDLED=1 python -m pytest`
#: after packing and before building the wheel, so a forgotten artefact fails there rather than
#: skipping quietly into a release.
REQUIRE = os.environ.get("SENBON_REQUIRE_BUNDLED") == "1"


# ── three states, one gate ───────────────────────────────────────────────────────
#
# Every built artefact is in one of three states, and the gate treats each differently:
#
#   ABSENT    nothing is there. For an artefact the repository does not commit (the vendored binary and
#             converter) a checkout is in this state, so the test skips with the reason; a release build
#             fails instead. For a committed artefact (TRACKED, empty at present) absence is a lost file,
#             so it fails everywhere.
#   PARTIAL   something is there but it is not whole: a file with an interrupted-write leftover beside
#             it, a truncated or corrupt blob, a vendored directory with no binary in it. This always
#             FAILS, on a checkout and in a release alike. A skip here would read as "not built yet"
#             when the build ran and went wrong, which is the silent outcome this file exists to end.
#   COMPLETE  whole and checked by the same loader the tests use. The test runs.
#
# "Present" is decided by the artefact's own location (its file or directory), never by a helper
# that answers "absent" when it could not tell. Anything the probe cannot decide is PARTIAL.

ABSENT = "absent"
PARTIAL = "partial"
COMPLETE = "complete"

MARKER = "needs_artefact"
FAILURE_FIXTURE = "needs_artefact_check"

#: What an interrupted write leaves beside its target. Both builders write to one of these and
#: rename on close (the app's unpacker uses `.partial`, `vendor_llama.py` uses `.part`), so one of these
#: names next to an artefact means the build did not finish.
_TEMP_SUFFIXES = (".partial", ".part", ".tmp")

#: Artefacts this repository commits, whose absence is a broken checkout rather than a reason to
#: skip. None at present: the packed track and corpora are the measuring set, which the desktop app fetches after
#: sign in and is in no checkout, and the vendored binary and converter are fetched at build time.
#: A test that reads the real set therefore skips here, and runs where SENBONZAKURA_DATA_DIR supplies it.
TRACKED = frozenset()

#: What each kind is called in a message, and the command that builds it.
_WHAT = {
    "track": ("the evaluation track", "the desktop app, whose copy is supplied through SENBONZAKURA_DATA_DIR"),
    "corpora": ("the refusal corpora",
                "the desktop app's copy, supplied through SENBONZAKURA_DATA_DIR"),
    "binary": ("the vendored llama-quantize", "tools/packaging/vendor_llama.py"),
    "converter": ("the vendored converter", "tools/packaging/vendor_llama.py"),
}


def _leftovers(target):
    """Interrupted-write files beside `target`. Empty when the last write to it finished."""
    target = Path(target)
    return [target.with_name(target.name + s) for s in _TEMP_SUFFIXES
            if target.with_name(target.name + s).exists()]


def _interrupted(target):
    found = _leftovers(target)
    if not found:
        return None
    return (f"an interrupted write is left beside {target}: {found[0].name}. The build did not finish; "
            f"delete that file and rebuild.")


def _probe_track():
    import json

    from senbonzakura import measuringset
    target = measuringset.track_path()
    if target is None:
        return ABSENT, []
    if (msg := _interrupted(target)) is not None:
        return PARTIAL, [msg]
    if not target.exists() and not target.is_symlink():
        return ABSENT, []
    if not target.is_dir():
        return PARTIAL, [f"{target} exists but is not a folder"]
    try:
        json.loads((target / "track.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return PARTIAL, [f"{target / 'track.json'} could not be read ({e})"]
    return COMPLETE, []


def _probe_corpora():
    from senbonzakura import corpora, measuringset
    target = measuringset.corpora_path()
    if target is None:
        return ABSENT, []
    root = target.parent
    if (msg := _interrupted(target)) is not None:
        return PARTIAL, [msg]
    if not target.exists() and not target.is_symlink():
        return ABSENT, []
    if not target.is_file():
        return PARTIAL, [f"{target} exists but is not a file"]
    # The real loader, once per corpus the pack holds, because it is what the tests use. A pack built before
    # a registry entry has no row for it, which `doctor` does not fail either. `CorpusError` is the
    # loader's own report of a bad pack; anything else is not caught here and fails the test.
    try:
        packed = corpora.packed_keys(root=root)
    except corpora.CorpusError:
        packed = None
    keys = [key for key in sorted(corpora.CORPORA) if packed is None or key in packed]
    if not keys:
        return PARTIAL, [f"{target} holds none of the corpora this build knows"]
    problems = []
    for key in keys:
        try:
            corpora.load(key, root=root, log=lambda _line: None, attribute=False)
        except corpora.CorpusError as e:
            problems.append(f"{key}: {e}")
    return (PARTIAL, problems) if problems else (COMPLETE, [])


def _probe_binary():
    from senbonzakura import vendored
    key = vendored.platform_key()
    platform_dir = vendored.VENDOR_BIN / key if key else None
    if platform_dir is None or not platform_dir.is_dir():
        # No vendored directory for this platform. A llama-quantize on PATH is the documented
        # second route, so the artefact counts as present through it; neither route means absent.
        return (COMPLETE, []) if shutil.which("llama-quantize") else (ABSENT, [])
    # `find_binary` adds the `.exe` itself under a `windows-` key, so it is given the bare name; the file
    # on disk, which the interrupted-write check looks beside, carries the suffix.
    name = "llama-quantize"
    on_disk = name + ".exe" if key.startswith("windows") else name
    if (msg := _interrupted(platform_dir / on_disk)) is not None:
        return PARTIAL, [msg]
    copy = platform_dir / on_disk
    if copy.is_file() and not os.access(copy, os.X_OK):
        # find_binary restores the execute bit, which would make a probe repair the file it checks.
        return PARTIAL, [f"{copy} exists but is not executable, so it is not whole."]
    try:
        vendored.find_binary(name, key=key, search_path=False)
    except vendored.VendorError as e:
        # PATH does not rescue this: the directory is there, so the vendored copy was meant to be.
        return PARTIAL, [f"{platform_dir} exists but holds no runnable {on_disk}. {e}"]
    return COMPLETE, []


def _probe_converter():
    from senbonzakura import vendored
    src = Path(vendored.VENDOR_SRC)
    if not src.is_dir():
        return ABSENT, []
    script = "convert_hf_to_gguf.py"
    if (msg := _interrupted(src / script)) is not None:
        return PARTIAL, [msg]
    try:
        # `find_script`, not `find_converter`: the first draft of this file called a function that
        # does not exist and caught AttributeError alongside VendorError, so it answered "absent" on
        # a machine where the converter was present. Reporting absence when it means "I could not
        # tell" is the defect this whole file is about.
        vendored.find_script(script)
    except vendored.VendorError as e:
        return PARTIAL, [f"{src} exists but {script} is not in it. {e}"]
    return COMPLETE, []


_PROBES = {
    "track": _probe_track,
    "corpora": _probe_corpora,
    "binary": _probe_binary,
    "converter": _probe_converter,
}


@cache
def probe(kind):
    """The state of one artefact as `(state, problems)`, computed once per process.

    An error the probe did not expect is reported as PARTIAL with its text, so it fails the test
    rather than reading as an absent artefact and skipping.
    """
    if kind not in _PROBES:
        raise pytest.UsageError(f"needs_artefact names {kind!r}; the known kinds are {sorted(_PROBES)}")
    try:
        state, problems = _PROBES[kind]()
    except Exception as e:
        return PARTIAL, (f"could not be checked: {type(e).__name__}: {e}",)
    return state, tuple(problems)


def _skip_reason(kind):
    what, how = _WHAT[kind]
    return (f"{what} is not in this checkout; it comes from {how}. "
            f"Set SENBON_REQUIRE_BUNDLED=1 to make this a failure.")


def _failure_text(kind, state, problems):
    what, how = _WHAT[kind]
    if state == ABSENT and kind in TRACKED:
        return (f"{what} is missing from this checkout, but the repository tracks it, so the checkout "
                f"lost a committed file. Restore it from the repository (`git ls-files` lists the path).")
    if state == ABSENT:
        return (f"{what} is missing, and SENBON_REQUIRE_BUNDLED=1 requires it for a release build. "
                f"It is built by {how}.")
    lines = [f"{what} is present but not whole, so this test cannot prove anything about it:"]
    lines += [f"  - {p}" for p in problems]
    lines.append(f"Replace it with a whole copy (it comes from {how}), or remove the broken copy so the test skips "
                 f"on a checkout.")
    return "\n".join(lines)


def _failures(item):
    """The failure messages for one item's artefact markers, in marker order; empty when all is well."""
    failures = []
    for kind in _kinds(item):
        state, problems = probe(kind)
        if state == PARTIAL or (state == ABSENT and (REQUIRE or kind in TRACKED)):
            failures.append(_failure_text(kind, state, problems))
    return failures


def _kinds(item):
    kinds = []
    for marker in item.iter_markers(MARKER):
        if len(marker.args) != 1 or not isinstance(marker.args[0], str):
            raise pytest.UsageError(f"{item.nodeid}: {MARKER} takes one artefact kind as a string")
        kinds.append(marker.args[0])
    return kinds


def enforce(items) -> None:
    """Fail or skip each item by the state of the artefacts its markers name.

    A missing artefact skips the test on a checkout and fails it in a release build; a partial one
    fails it everywhere. Failures are raised in setup by a fixture, so the message reaches the
    report whatever the worker count (see conftest).
    """
    for item in items:
        kinds = _kinds(item)
        if not kinds:
            continue
        if _failures(item):
            item.fixturenames.insert(0, FAILURE_FIXTURE)
            continue
        absent = [k for k in kinds if probe(k)[0] == ABSENT]
        if absent:
            item.add_marker(pytest.mark.skip(reason=" ".join(_skip_reason(k) for k in absent)))


def fail_if_unmet(item) -> None:
    """The setup check for a test `enforce` left to run: fails with every unmet artefact named."""
    failures = _failures(item)
    if failures:
        pytest.fail("\n\n".join(failures), pytrace=False)


def tracked_missing(what, path):
    """Fail: `what` is a file this repository commits, and this checkout has lost it.

    Used where a test used to skip on a missing file. A skip there reads as "not applicable here",
    but a committed file that is absent means the checkout is damaged, and that must be loud.
    """
    pytest.fail(f"{what} is missing from this checkout ({path}). The repository tracks it, so the checkout "
                f"lost a committed file; restore it from the repository.", pytrace=False)


def closed_side_hook(engine_root):
    """Where the fleet's pre-commit hook is for a checkout rooted at `engine_root`.

    The hook is tracked on the closed side: at `proprietary/.githooks/` in the combined checkout, and one
    level above the engine's folder in the earlier single-repository layout. The first existing path wins;
    with neither present the combined checkout's path is returned, so the failure names it.
    """
    homes = (engine_root / "proprietary" / ".githooks" / "pre-commit", engine_root.parent / ".githooks" / "pre-commit")
    return next((p for p in homes if p.is_file()), homes[0])


def hook_missing(engine_root, hook):
    """A test needs the hook and it is not there: skip in a public checkout, fail where it is tracked.

    A checkout that carries the `.gitmodules` pointer is the combined layout; without the closed
    repository mounted, the hook was never part of what it holds, so a skip says the true thing. Anywhere
    else the hook is a tracked file and its absence means the checkout lost it.
    """
    if (engine_root / ".gitmodules").is_file():
        pytest.skip(f"the pre-commit hook is on the closed side ({hook}), which this checkout does not have")
    tracked_missing(".githooks/pre-commit (repository root)", hook)


def rederive_sources(cache, names):
    """The state of the local build cache for a corpus re-derivation, as `(state, missing)`.

    ABSENT when none of the pinned sources is cached (a checkout that never built the corpora), so
    the test skips. PARTIAL when some are cached and some are not: the builder stopped half way,
    and re-deriving from the rest would prove nothing about the set. COMPLETE when all are there.
    """
    cache = Path(cache)
    missing = [n for n in names if not (cache / n).is_file()]
    if len(missing) == len(names):
        return ABSENT, missing
    return (PARTIAL, missing) if missing else (COMPLETE, [])


needs_track = pytest.mark.needs_artefact("track")
needs_corpora = pytest.mark.needs_artefact("corpora")
needs_binary = pytest.mark.needs_artefact("binary")
needs_converter = pytest.mark.needs_artefact("converter")


def _have_install():
    from importlib.metadata import PackageNotFoundError, version
    try:
        version("senbonzakura")
    except PackageNotFoundError:
        return False
    return True


#: Install-metadata tests read the distribution's own declared requirements, which exist only once
#: the package is installed. They skip on a source checkout whatever SENBON_REQUIRE_BUNDLED says:
#: the release gate runs before the wheel is built, so the distribution cannot exist there, and a
#: skip is honest where a failure would only restate that nothing was installed.
needs_install = pytest.mark.skipif(
    not _have_install(),
    reason="senbonzakura is not installed as a distribution here, so its own declared requirements "
           "cannot be read; this checks the installed metadata, so install the package to run it")


def cuda_available():
    """Whether torch can see a usable CUDA device. Imports torch on demand, not at collection.

    A device test skips on a machine without a card whatever the release flag says. A release
    runner has no GPU, so making CUDA a required artefact would fail every release for a reason
    no change to the code can fix.
    """
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


# ── architectures the installed transformers may not carry ───────────────────────────
#
# THE SAME SHAPE ONE LAYER OUT. The guards above are about artefacts this repository does not
# ship. These are about model classes the DECLARED DEPENDENCY FLOOR does not have.
#
# `transformers>=4.56` is what pyproject declares, and the floors job installs exactly that. Eleven
# tests then failed there, because LFM2-MoE and glm4_moe_lite arrived in transformers after 4.56:
# `AttributeError: module transformers has no attribute Lfm2MoeConfig`, and `ValueError:
# Unrecognized model identifier: glm4_moe_lite`.
#
# The floor is not wrong. This project's support for an architecture is conditional on the
# installed transformers having it, which is a true statement about a plugin-shaped dependency, and
# forcing every user onto a newer transformers for a family they may never touch would be worse.
# What was wrong is that the tests asserted the conditional as though it were unconditional.


def has_architecture(*names):
    """Whether the installed transformers carries every one of these model classes."""
    import transformers
    return all(hasattr(transformers, n) for n in names)


def has_model_type(name):
    """Whether the installed transformers recognises this `model_type` string."""
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
    return name in CONFIG_MAPPING_NAMES


def needs_architecture(*names):
    """Skip unless the installed transformers has these classes, and say which are missing."""
    import transformers
    missing = [n for n in names if not hasattr(transformers, n)]
    return pytest.mark.skipif(
        bool(missing),
        reason=f"transformers {getattr(transformers, '__version__', '?')} has no "
               f"{', '.join(missing) or ''}; this architecture arrived after the declared floor")


def needs_model_type(name):
    """Skip unless the installed transformers recognises this `model_type`."""
    return pytest.mark.skipif(
        not has_model_type(name),
        reason=f"transformers does not recognise the model type {name!r}; it arrived after the "
               f"declared floor")
