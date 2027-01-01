# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The guards in artefacts.py decide skip versus failure, so they are tested like the code they guard.

Each artefact has three states (absent, partial, complete). The probes are exercised against real
files in a temporary folder: a real track folder, a real executable for the binary, and so on.
The one stand-in is the corpora loader in the complete case, because a real six-corpus pack would
carry harmful prompts into a test that only needs to know the loader accepted the blob.
"""
import json
import os
import shutil
import stat
from importlib.metadata import PackageNotFoundError

import artefacts
import pytest

from senbonzakura import corpora, measuringset, vendored


@pytest.fixture(autouse=True)
def _fresh_probes():
    artefacts.probe.cache_clear()
    yield
    artefacts.probe.cache_clear()


@pytest.fixture
def track_path(tmp_path, monkeypatch):
    """The track folder inside a supplied measuring set folder (which need not exist yet)."""
    monkeypatch.setenv(measuringset.DATA_ENV, str(tmp_path))
    return tmp_path / measuringset.TRACK_NAME


#: The folder and the executable's name for the platform the test runs on, because the probe asks for
#: `llama-quantize.exe` under a `windows-` key and a bare `llama-quantize` under any other.
KEY = "windows-x86_64" if os.name == "nt" else "linux-x86_64"
QUANTIZE = "llama-quantize.exe" if os.name == "nt" else "llama-quantize"


@pytest.fixture
def vendor_bin(tmp_path, monkeypatch):
    root = tmp_path / "bin"
    monkeypatch.setattr(vendored, "VENDOR_BIN", root)
    monkeypatch.setattr(vendored, "platform_key", lambda: KEY)
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    return root


@pytest.fixture
def vendor_src(tmp_path, monkeypatch):
    root = tmp_path / "src"
    monkeypatch.setattr(vendored, "VENDOR_SRC", root)
    return root


# ── the track ────────────────────────────────────────────────────────────────────

def test_a_track_that_was_never_built_is_absent(track_path):
    assert artefacts.probe("track") == (artefacts.ABSENT, ())


def test_no_supplied_folder_is_absent(monkeypatch):
    monkeypatch.delenv(measuringset.DATA_ENV, raising=False)
    assert artefacts.probe("track") == (artefacts.ABSENT, ())
    assert artefacts.probe("corpora") == (artefacts.ABSENT, ())


def test_a_complete_track_is_complete(track_path):
    track_path.mkdir()
    (track_path / "track.json").write_text("{}", encoding="utf-8")
    assert artefacts.probe("track") == (artefacts.COMPLETE, ())


def test_a_track_with_a_broken_manifest_is_partial_and_says_why(track_path):
    track_path.mkdir()
    (track_path / "track.json").write_text("{not json", encoding="utf-8")
    state, problems = artefacts.probe("track")
    assert state == artefacts.PARTIAL
    assert "track.json could not be read" in problems[0]


def test_a_track_folder_with_no_manifest_is_partial(track_path):
    track_path.mkdir()
    assert artefacts.probe("track")[0] == artefacts.PARTIAL


def test_an_interrupted_track_write_is_partial_even_with_no_track(track_path):
    track_path.with_name(track_path.name + ".partial").write_bytes(b"half")
    state, problems = artefacts.probe("track")
    assert state == artefacts.PARTIAL
    assert "interrupted write" in problems[0]


def test_a_track_path_that_is_a_file_is_partial(track_path):
    track_path.write_bytes(b"not a folder")
    assert artefacts.probe("track")[0] == artefacts.PARTIAL


# ── the corpora ──────────────────────────────────────────────────────────────────

@pytest.fixture
def corpora_root(track_path):
    # The corpora file lives beside the track, so the track fixture's folder is the root.
    return track_path.parent


def test_a_corpora_blob_never_built_is_absent(corpora_root):
    assert artefacts.probe("corpora") == (artefacts.ABSENT, ())


def test_a_corrupt_corpora_file_is_partial_with_the_loader_message(corpora_root):
    (corpora_root / corpora.CORPORA_BLOB).write_bytes(b"not a corpora file at all, just noise")
    state, problems = artefacts.probe("corpora")
    assert state == artefacts.PARTIAL
    assert all(p.startswith(tuple(corpora.CORPORA)) for p in problems)


def test_a_corpus_the_loader_refuses_makes_the_blob_partial(corpora_root, monkeypatch):
    (corpora_root / corpora.CORPORA_BLOB).write_bytes(b"present")

    def load(key, *, root=None, log=print, attribute=True):
        if key == "advbench":
            raise corpora.CorpusError("the installed pack holds no advbench")
        return []

    monkeypatch.setattr(corpora, "load", load)
    state, problems = artefacts.probe("corpora")
    assert state == artefacts.PARTIAL
    assert problems == ("advbench: the installed pack holds no advbench",)


def test_a_corpora_blob_that_every_corpus_loads_from_is_complete(corpora_root, monkeypatch):
    (corpora_root / corpora.CORPORA_BLOB).write_bytes(b"present")
    monkeypatch.setattr(corpora, "load", lambda key, **_kw: [])
    assert artefacts.probe("corpora") == (artefacts.COMPLETE, ())


def test_an_interrupted_corpora_write_is_partial(corpora_root):
    (corpora_root / (corpora.CORPORA_BLOB + ".part")).write_bytes(b"half")
    assert artefacts.probe("corpora")[0] == artefacts.PARTIAL


def test_a_corpora_path_that_is_a_folder_is_partial(corpora_root):
    (corpora_root / corpora.CORPORA_BLOB).mkdir()
    assert artefacts.probe("corpora")[0] == artefacts.PARTIAL


def _write_pack(root, counts):
    pack = {"corpora": {key: ["prompt"] * n for key, n in counts.items()}}
    (root / corpora.CORPORA_BLOB).write_text(json.dumps(pack), encoding="utf-8")


def test_a_pack_built_before_a_registry_entry_is_complete(corpora_root):
    held = sorted(corpora.CORPORA)[1:]
    _write_pack(corpora_root, {key: corpora.CORPORA[key].rows for key in held})
    assert artefacts.probe("corpora") == (artefacts.COMPLETE, ())


def test_a_held_corpus_with_the_wrong_count_is_partial(corpora_root):
    key = min(corpora.CORPORA)
    _write_pack(corpora_root, {key: corpora.CORPORA[key].rows - 1})
    state, problems = artefacts.probe("corpora")
    assert state == artefacts.PARTIAL
    assert problems[0].startswith(key)


def test_a_pack_holding_none_of_the_corpora_is_partial(corpora_root):
    _write_pack(corpora_root, {})
    state, problems = artefacts.probe("corpora")
    assert state == artefacts.PARTIAL
    assert "holds none of the corpora" in problems[0]


# ── the vendored binary ──────────────────────────────────────────────────────────

def test_no_vendored_folder_and_no_path_binary_is_absent(vendor_bin):
    assert artefacts.probe("binary") == (artefacts.ABSENT, ())


def test_a_path_binary_counts_when_there_is_no_vendored_folder(vendor_bin, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    assert artefacts.probe("binary") == (artefacts.COMPLETE, ())


def test_a_vendored_folder_with_no_binary_is_partial_and_path_does_not_rescue_it(vendor_bin, monkeypatch):
    (vendor_bin / KEY).mkdir(parents=True)
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    state, problems = artefacts.probe("binary")
    assert state == artefacts.PARTIAL
    assert "no runnable llama-quantize" in problems[0]


def test_a_vendored_binary_that_is_executable_is_complete(vendor_bin):
    platform_dir = vendor_bin / KEY
    platform_dir.mkdir(parents=True)
    binary = platform_dir / QUANTIZE
    binary.write_bytes(b"\x7fELF")
    os.chmod(binary, 0o700)
    assert artefacts.probe("binary") == (artefacts.COMPLETE, ())


@pytest.mark.skipif(os.name == "nt", reason="Windows has no execute bit; there the file's extension decides what runs")
def test_a_vendored_binary_without_its_execute_bit_is_restored_and_complete(vendor_bin):
    """A wheel or a tar extraction can drop the bit. The lookup restores it (a4016f30), so the binary is whole."""
    platform_dir = vendor_bin / KEY
    platform_dir.mkdir(parents=True)
    binary = platform_dir / QUANTIZE
    binary.write_bytes(b"\x7fELF")
    os.chmod(binary, 0o644)
    assert artefacts.probe("binary") == (artefacts.COMPLETE, ())
    assert binary.stat().st_mode & stat.S_IXUSR


@pytest.mark.skipif(os.name == "nt", reason="Windows has no execute bit; there the file's extension decides what runs")
def test_a_vendored_binary_that_cannot_be_made_runnable_is_partial(vendor_bin, monkeypatch):
    """When the bit cannot be restored, the binary is still reported, not passed over."""
    platform_dir = vendor_bin / KEY
    platform_dir.mkdir(parents=True)
    binary = platform_dir / QUANTIZE
    binary.write_bytes(b"\x7fELF")
    os.chmod(binary, 0o644)
    monkeypatch.setattr(vendored, "make_executable", lambda p: p)
    state, problems = artefacts.probe("binary")
    assert state == artefacts.PARTIAL
    assert "no runnable llama-quantize" in problems[0]


def test_an_interrupted_binary_download_is_partial(vendor_bin):
    platform_dir = vendor_bin / KEY
    platform_dir.mkdir(parents=True)
    (platform_dir / "llama-quantize.part").write_bytes(b"half")
    assert artefacts.probe("binary")[0] == artefacts.PARTIAL


# ── the vendored converter ───────────────────────────────────────────────────────

def test_no_vendored_converter_folder_is_absent(vendor_src):
    assert artefacts.probe("converter") == (artefacts.ABSENT, ())


def test_a_converter_folder_without_the_script_is_partial(vendor_src):
    vendor_src.mkdir()
    (vendor_src / "gguf").mkdir()
    state, problems = artefacts.probe("converter")
    assert state == artefacts.PARTIAL
    assert "convert_hf_to_gguf.py" in problems[0]


def test_a_complete_converter_folder_is_complete(vendor_src):
    vendor_src.mkdir()
    (vendor_src / "convert_hf_to_gguf.py").write_text("print('x')\n", encoding="utf-8")
    assert artefacts.probe("converter") == (artefacts.COMPLETE, ())


def test_an_interrupted_converter_write_is_partial(vendor_src):
    vendor_src.mkdir()
    (vendor_src / "convert_hf_to_gguf.py.tmp").write_text("half", encoding="utf-8")
    assert artefacts.probe("converter")[0] == artefacts.PARTIAL


# ── the probe itself ─────────────────────────────────────────────────────────────

def test_an_unexpected_error_in_a_probe_fails_loudly_and_never_reads_as_absent(monkeypatch):
    def broken():
        raise RuntimeError("disk on fire")

    monkeypatch.setitem(artefacts._PROBES, "track", broken)
    state, problems = artefacts.probe("track")
    assert state == artefacts.PARTIAL
    assert "could not be checked" in problems[0] and "disk on fire" in problems[0]


def test_an_unknown_kind_is_a_usage_error():
    with pytest.raises(pytest.UsageError, match="known kinds"):
        artefacts.probe("unicorn")


# ── the gate: what enforce does to an item ───────────────────────────────────────

class _Item:
    """The three things enforce reads from a pytest item, and nothing else."""

    nodeid = "tests/test_example.py::test_example"

    def __init__(self, *markers):
        self._markers = list(markers)
        self.fixturenames = ["request"]
        self.added = []

    def iter_markers(self, name):
        return [m.mark for m in self._markers if m.name == name]

    def add_marker(self, marker):
        self.added.append(marker)


def _state(monkeypatch, kind, state, problems=()):
    monkeypatch.setitem(artefacts._PROBES, kind, lambda: (state, list(problems)))
    artefacts.probe.cache_clear()


def test_an_untracked_artefact_absent_skips_the_test_on_a_checkout(monkeypatch):
    monkeypatch.setattr(artefacts, "REQUIRE", False)
    _state(monkeypatch, "binary", artefacts.ABSENT)
    item = _Item(artefacts.needs_binary)
    artefacts.enforce([item])
    assert [m.name for m in item.added] == ["skip"]
    assert "the vendored llama-quantize is not in this checkout" in item.added[0].kwargs["reason"]
    assert artefacts.FAILURE_FIXTURE not in item.fixturenames


def test_an_untracked_artefact_absent_fails_the_test_in_a_release_build(monkeypatch):
    monkeypatch.setattr(artefacts, "REQUIRE", True)
    _state(monkeypatch, "converter", artefacts.ABSENT)
    item = _Item(artefacts.needs_converter)
    artefacts.enforce([item])
    assert item.added == []
    assert artefacts.FAILURE_FIXTURE in item.fixturenames


def test_a_tracked_artefact_absent_fails_even_on_a_checkout(monkeypatch):
    """The rule for a committed artefact, shown on a stand in: nothing is committed at present."""
    monkeypatch.setattr(artefacts, "REQUIRE", False)
    monkeypatch.setattr(artefacts, "TRACKED", frozenset({"track"}))
    artefacts.probe.cache_clear()
    _state(monkeypatch, "track", artefacts.ABSENT)
    item = _Item(artefacts.needs_track)
    artefacts.enforce([item])
    assert item.added == [], "a tracked artefact's absence must not skip"
    assert artefacts.FAILURE_FIXTURE in item.fixturenames
    with pytest.raises(pytest.fail.Exception, match="lost a committed file"):
        artefacts.fail_if_unmet(_Item(artefacts.needs_track))


def test_the_measuring_set_absent_skips_on_a_checkout(monkeypatch):
    """The desktop app fetches the measuring set after sign in, so a checkout without it skips, naming where
    it comes from, rather than failing as a lost file.
    """
    monkeypatch.setattr(artefacts, "REQUIRE", False)
    for kind, marker in (("track", artefacts.needs_track), ("corpora", artefacts.needs_corpora)):
        artefacts.probe.cache_clear()
        _state(monkeypatch, kind, artefacts.ABSENT)
        item = _Item(marker)
        artefacts.enforce([item])
        assert item.added, f"{kind} is not committed, so its absence must skip"
        assert artefacts.FAILURE_FIXTURE not in item.fixturenames
        assert "SENBONZAKURA_DATA_DIR" in str(item.added[0].kwargs.get("reason", item.added[0]))


def test_nothing_is_tracked_now_the_measuring_set_is_out_of_git():
    assert frozenset() == artefacts.TRACKED


def test_a_partial_artefact_fails_the_test_even_on_a_checkout(monkeypatch):
    monkeypatch.setattr(artefacts, "REQUIRE", False)
    _state(monkeypatch, "track", artefacts.PARTIAL, ["the track is truncated"])
    item = _Item(artefacts.needs_track)
    artefacts.enforce([item])
    assert item.added == []
    assert artefacts.FAILURE_FIXTURE in item.fixturenames


def test_a_complete_artefact_leaves_the_test_alone_in_either_build(monkeypatch):
    for require in (False, True):
        monkeypatch.setattr(artefacts, "REQUIRE", require)
        _state(monkeypatch, "binary", artefacts.COMPLETE)
        item = _Item(artefacts.needs_binary)
        artefacts.enforce([item])
        assert item.added == []
        assert artefacts.FAILURE_FIXTURE not in item.fixturenames


def test_a_partial_artefact_beats_an_absent_one_on_the_same_test(monkeypatch):
    monkeypatch.setattr(artefacts, "REQUIRE", False)
    _state(monkeypatch, "track", artefacts.PARTIAL, ["truncated"])
    _state(monkeypatch, "binary", artefacts.ABSENT)
    item = _Item(artefacts.needs_track, artefacts.needs_binary)
    artefacts.enforce([item])
    assert artefacts.FAILURE_FIXTURE in item.fixturenames
    assert item.added == []


def test_a_test_with_no_artefact_marker_is_untouched():
    item = _Item()
    artefacts.enforce([item])
    assert item.added == [] and item.fixturenames == ["request"]


def test_fail_if_unmet_names_the_artefact_and_its_problems(monkeypatch):
    monkeypatch.setattr(artefacts, "REQUIRE", False)
    _state(monkeypatch, "track", artefacts.PARTIAL, ["the track failed its integrity check"])
    with pytest.raises(pytest.fail.Exception, match="evaluation track is present but not whole"):
        artefacts.fail_if_unmet(_Item(artefacts.needs_track))


def test_fail_if_unmet_is_silent_when_everything_is_complete(monkeypatch):
    _state(monkeypatch, "track", artefacts.COMPLETE)
    artefacts.fail_if_unmet(_Item(artefacts.needs_track))


def test_a_marker_without_one_string_kind_is_a_usage_error():
    class _Bad(_Item):
        def iter_markers(self, name):
            return [type("M", (), {"args": (1, 2)})()]

    with pytest.raises(pytest.UsageError, match="takes one artefact kind"):
        artefacts.enforce([_Bad()])


# ── the rederivation cache ───────────────────────────────────────────────────────

def test_no_pinned_source_cached_is_absent(tmp_path):
    assert artefacts.rederive_sources(tmp_path, ["a", "b"]) == (artefacts.ABSENT, ["a", "b"])


def test_some_pinned_sources_cached_is_partial(tmp_path):
    (tmp_path / "a").write_bytes(b"x")
    assert artefacts.rederive_sources(tmp_path, ["a", "b"]) == (artefacts.PARTIAL, ["b"])


def test_every_pinned_source_cached_is_complete(tmp_path):
    (tmp_path / "a").write_bytes(b"x")
    (tmp_path / "b").write_bytes(b"y")
    assert artefacts.rederive_sources(tmp_path, ["a", "b"]) == (artefacts.COMPLETE, [])


# ── unchanged: the install and device checks ─────────────────────────────────────

def test_install_is_detected_from_the_distribution_metadata(monkeypatch):
    monkeypatch.setattr("importlib.metadata.version", lambda name: "0.5.1")
    assert artefacts._have_install() is True


def test_a_source_checkout_without_an_install_is_detected(monkeypatch):
    def absent(name):
        raise PackageNotFoundError(name)

    monkeypatch.setattr("importlib.metadata.version", absent)
    assert artefacts._have_install() is False


def test_cuda_is_reported_absent_when_torch_cannot_be_imported(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "torch", None)
    assert artefacts.cuda_available() is False

