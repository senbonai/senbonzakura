# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The one link rule for model folders (`senbonzakura._native`), tested on real symlinks in `tmp_path`.

Every escape target lives outside the model's folder and the shared blob folder, and the outside file's bytes
are a sentinel. The seam (the third argument of `link_open_within`)
records every path that gets past the check to the open step, so a refused read is shown
never to reach the open. A refusal alone is not enough evidence that nothing was read.

The shared layout copies a real Hugging Face cache (checked on the GPU machine on 2026-12-13): a snapshot file links to
`<model>/blobs/<name>`, which links to `<hub>/blobs/<xx>/<hash>`, and the blob has a `<hash>.refs` record beside it
whose line `<model folder>/blobs/<name>` says which model owns the link.

Four tests were removed when the walk moved to the Rust crate, because they patched Python internals the module no
longer runs: an unreadable link (`os.readlink`), the Windows shortcut rule (`_IS_WINDOWS`), and the junction and
reparse-point checks (`_is_windows_link`). Their cases are in `rust/crates/sz-cachepaths/tests/links.rs`: the
unreadable link and the unreadable reparse attribute through a disk that fails one call, and the shortcut rule
through its flag. A real junction is not built by any test yet.

The open itself moved into the binding (`rust/src/bind/openwithin.rs`), so two more tests went. The identity check
was monkeypatched through `os.path.samestat`, which no longer runs; its cases are the unit tests of `confirm` and
`same_file` in that file. The recorder that watched Python's `open` is replaced by the seam above.
`test_cachepaths_parity.py` pins the answer for every
case on Linux and on Windows. The tests that expect a followed link are skipped on Windows, where the rule refuses
every link.
"""

from __future__ import annotations

import os
import sys

import pytest
from senbonzakura._native import LinkRefusedError

from senbonzakura import _native

SENTINEL = b"OUTSIDE-SENTINEL-BYTES"
#: These tests expect a followed link. On Windows the rule refuses every link (the Windows answers are
#: pinned by test_cachepaths_parity.py), so a followed-link test does not describe that platform.
_LINKS_FOLLOWED = pytest.mark.skipif(
    sys.platform == "win32",
    reason=("the followed-link cases are not yet run on Windows after the link-rule fix; "
            "enable them after a Windows run passes"),
)
MECHANISM_WORDS = (
    "sandbox",
    "cage",
    "jail",
    "bubblewrap",
    "namespace",
    "seccomp",
    "container",
    "isolation",
    "appcontainer",
    "seatbelt",
    "job object",
    "landlock",
    "chroot",
)


def _model(cache, name="models--org--name", rev="rev1"):
    folder = cache / name / "snapshots" / rev
    folder.mkdir(parents=True)
    return folder


def _hf_layout(tmp_path, *, shared=False, tagged=False, record=True):
    """A real Hugging Face cache: a snapshot whose files are links into blobs.

    `shared` puts the bytes in `<hub>/blobs/ab/` with a `.refs` record each, and the model's own `blobs/` holds
    links into it, as the GPU machine cache does. Otherwise the bytes sit in the model's own `blobs/`.
    """
    hub = tmp_path / "hub"
    hub.mkdir()
    model = hub / "models--org--name"
    if shared:
        store = hub / "blobs" / "ab"
        store.mkdir(parents=True)
        if tagged:
            (hub / "CACHEDIR.TAG").write_text("Signature: 8a477f597d28d172789f06886806bc55\n")
        for name, payload in (("wtsha", b"weights"), ("cfgsha", b"{}")):
            (store / name).write_bytes(payload)
            if record:
                (store / f"{name}.refs").write_text(f"models--org--name/blobs/{name}\n")
        model_blobs = model / "blobs"
        model_blobs.mkdir(parents=True)
        for name in ("wtsha", "cfgsha"):
            os.symlink(f"../../blobs/ab/{name}", model_blobs / name)
    else:
        blobs = model / "blobs"
        blobs.mkdir(parents=True)
        (blobs / "wtsha").write_bytes(b"weights")
        (blobs / "cfgsha").write_text("{}")
    snapshot = _model(hub)
    os.symlink("../../blobs/wtsha", snapshot / "model.safetensors")
    os.symlink("../../blobs/cfgsha", snapshot / "config.json")
    return hub, snapshot


@pytest.fixture
def reached():
    """The paths that got past the check to the open step. A refused read must never appear here.

    The seam runs after the check and before the file is opened, so this list is the record of what reached the
    open. The open itself is in the binding, so a test cannot watch the call directly.
    """
    return []


@_LINKS_FOLLOWED
def test_hf_cache_symlinks_inside_root_are_accepted(tmp_path):
    for shared, tagged in ((False, False), (True, False), (True, True)):
        case = tmp_path / f"case-{shared}-{tagged}"
        case.mkdir()
        hub, snapshot = _hf_layout(case, shared=shared, tagged=tagged)
        root = _native.link_model_folder(str(snapshot))
        assert os.path.realpath(root) == os.path.realpath(hub / "models--org--name")
        real = _native.link_resolve_within(str(snapshot / "model.safetensors"), root)
        assert real.endswith("wtsha")
        with _native.link_open_within(str(snapshot / "model.safetensors"), root) as handle:
            assert handle.read() == b"weights"


@_LINKS_FOLLOWED
def test_a_shared_blob_is_followed_when_its_record_has_windows_line_endings_and_other_models(tmp_path):
    hub, snapshot = _hf_layout(tmp_path, shared=True)
    (hub / "blobs" / "ab" / "wtsha.refs").write_bytes(
        b"models--other--model/blobs/wtsha\r\n  models--org--name/blobs/wtsha \r\n"
    )
    root = _native.link_model_folder(str(snapshot))
    with _native.link_open_within(str(snapshot / "model.safetensors"), root) as handle:
        assert handle.read() == b"weights"


def test_the_root_is_the_model_folder_whether_given_the_snapshot_or_the_model_folder(tmp_path):
    hub, snapshot = _hf_layout(tmp_path, shared=True)
    repo = hub / "models--org--name"
    assert _native.link_model_folder(str(repo)) == _native.link_model_folder(str(snapshot)) == str(repo)
    plain = tmp_path / "not-a-cache"
    plain.mkdir()
    assert _native.link_model_folder(str(plain)) == str(plain)


def test_symlink_escaping_cache_root_is_refused(tmp_path, reached):
    hub, snapshot = _hf_layout(tmp_path)
    outside = tmp_path / "outside.bin"
    outside.write_bytes(SENTINEL)
    link = snapshot / "model.safetensors"
    root = _native.link_model_folder(str(snapshot))
    os.remove(link)
    os.symlink(outside, link)
    with pytest.raises(LinkRefusedError, match="is a link to somewhere outside the model's folder, so it wasn't read"):
        _native.link_open_within(str(link), root, reached.append)
    os.remove(link)
    os.symlink("../../../../outside.bin", link)
    with pytest.raises(LinkRefusedError, match="outside the model's folder"):
        _native.link_resolve_within(str(link), root)
    assert not any(p.endswith("outside.bin") for p in reached)


def test_link_to_another_models_blob_is_refused(tmp_path, reached):
    cache = tmp_path / "hub"
    other = cache / "models--other--model" / "blobs"
    other.mkdir(parents=True)
    (other / "othersha").write_bytes(SENTINEL)
    snapshot = _model(cache)
    os.symlink(other / "othersha", snapshot / "model.safetensors")
    root = _native.link_model_folder(str(snapshot))
    assert os.path.realpath(root) == os.path.realpath(cache / "models--org--name")
    with pytest.raises(LinkRefusedError, match="outside the model's folder"):
        _native.link_open_within(str(snapshot / "model.safetensors"), root, reached.append)
    assert not any(p.endswith("othersha") for p in reached)


@_LINKS_FOLLOWED
def test_a_shared_blob_another_model_owns_is_refused_and_never_opened(tmp_path, reached):
    hub, snapshot = _hf_layout(tmp_path, shared=True)
    store = hub / "blobs" / "ab"
    (store / "othersha").write_bytes(SENTINEL)
    (store / "othersha.refs").write_text("models--other--model/blobs/othersha\n")
    model_blobs = hub / "models--org--name" / "blobs"
    os.symlink("../../blobs/ab/othersha", model_blobs / "othersha")
    os.remove(snapshot / "model.safetensors")
    os.symlink("../../blobs/othersha", snapshot / "model.safetensors")
    root = _native.link_model_folder(str(snapshot))
    with pytest.raises(LinkRefusedError, match="this model's own record doesn't list, so it wasn't read"):
        _native.link_open_within(str(snapshot / "model.safetensors"), root, reached.append)
    assert not any(p.endswith("othersha") for p in reached)


@_LINKS_FOLLOWED
def test_a_record_naming_this_model_under_another_entry_name_is_refused(tmp_path):
    hub, snapshot = _hf_layout(tmp_path, shared=True)
    (hub / "blobs" / "ab" / "wtsha.refs").write_text("models--org--name/blobs/some-other-entry\n")
    root = _native.link_model_folder(str(snapshot))
    with pytest.raises(LinkRefusedError, match="this model's own record doesn't list, so it wasn't read"):
        _native.link_resolve_within(str(snapshot / "model.safetensors"), root)


@_LINKS_FOLLOWED
def test_a_shared_blob_without_a_record_is_refused_in_plain_words(tmp_path, reached):
    hub, snapshot = _hf_layout(tmp_path, shared=True, record=False)
    root = _native.link_model_folder(str(snapshot))
    with pytest.raises(LinkRefusedError, match="whose record could not be read, so it wasn't read"):
        _native.link_open_within(str(snapshot / "model.safetensors"), root, reached.append)
    assert not any(p.endswith("wtsha") for p in reached)


@_LINKS_FOLLOWED
def test_an_unreadable_oversized_or_non_text_record_is_refused(tmp_path):
    hub, snapshot = _hf_layout(tmp_path, shared=True)
    record = hub / "blobs" / "ab" / "wtsha.refs"
    root = _native.link_model_folder(str(snapshot))
    link = str(snapshot / "model.safetensors")

    os.remove(record)
    record.mkdir()
    with pytest.raises(LinkRefusedError, match="whose record could not be read"):
        _native.link_resolve_within(link, root)
    record.rmdir()

    record.write_bytes(b"x" * (_native.LINK_MAX_RECORD_BYTES + 1))
    with pytest.raises(LinkRefusedError, match="whose record could not be read"):
        _native.link_resolve_within(link, root)

    record.write_bytes(b"\xff\xfe models--org--name/blobs/wtsha")
    with pytest.raises(LinkRefusedError, match="whose record could not be read"):
        _native.link_resolve_within(link, root)


@_LINKS_FOLLOWED
def test_a_record_exactly_at_the_size_limit_is_read(tmp_path):
    hub, snapshot = _hf_layout(tmp_path, shared=True)
    line = "models--org--name/blobs/wtsha\n"
    padding = "#" * (_native.LINK_MAX_RECORD_BYTES - len(line))
    (hub / "blobs" / "ab" / "wtsha.refs").write_text(line + padding)
    assert _native.link_resolve_within(str(snapshot / "model.safetensors"), _native.link_model_folder(str(snapshot)))


@_LINKS_FOLLOWED
def test_a_snapshot_link_straight_into_the_shared_store_is_refused(tmp_path, reached):
    hub, snapshot = _hf_layout(tmp_path, shared=True)
    os.remove(snapshot / "model.safetensors")
    os.symlink("../../../blobs/ab/wtsha", snapshot / "model.safetensors")
    root = _native.link_model_folder(str(snapshot))
    with pytest.raises(LinkRefusedError, match="this model's own record doesn't list, so it wasn't read"):
        _native.link_open_within(str(snapshot / "model.safetensors"), root, reached.append)
    assert not any(p.endswith("wtsha") for p in reached)


@_LINKS_FOLLOWED
def test_a_link_into_the_hub_outside_its_blob_store_is_refused(tmp_path, reached):
    hub, snapshot = _hf_layout(tmp_path, shared=True)
    elsewhere = hub / "other"
    elsewhere.mkdir()
    (elsewhere / "x.bin").write_bytes(SENTINEL)
    model_blobs = hub / "models--org--name" / "blobs"
    os.remove(model_blobs / "wtsha")
    os.symlink("../../other/x.bin", model_blobs / "wtsha")
    root = _native.link_model_folder(str(snapshot))
    with pytest.raises(LinkRefusedError, match="outside the model's folder"):
        _native.link_open_within(str(snapshot / "model.safetensors"), root, reached.append)
    assert not any(p.endswith("x.bin") for p in reached)


def test_a_folder_that_is_not_a_model_gets_no_shared_store(tmp_path, reached):
    hub, _snapshot = _hf_layout(tmp_path, shared=True)
    stray = hub / "not-a-model"
    stray.mkdir()
    os.symlink("../blobs/ab/wtsha", stray / "model.safetensors")
    with pytest.raises(LinkRefusedError, match="outside the model's folder"):
        _native.link_open_within(str(stray / "model.safetensors"), str(stray), reached.append)
    assert not any(p.endswith("wtsha") for p in reached)


@_LINKS_FOLLOWED
def test_symlink_loop_and_long_chain_are_refused(tmp_path):
    # The chain test builds MAX_LINKS + 1 real links, so a bound that is far too large would otherwise build
    # millions of them before failing. The policy bound is 8; anything over 16 is a broken bound, refused here.
    assert _native.LINK_MAX_LINKS <= 16
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "data.bin").write_bytes(b"x")
    os.symlink(folder / "b.bin", folder / "a.bin")
    os.symlink(folder / "a.bin", folder / "b.bin")
    with pytest.raises(LinkRefusedError, match="links back to itself, so it wasn't read"):
        _native.link_resolve_within(str(folder / "a.bin"), str(folder))

    for hops in (_native.LINK_MAX_LINKS, _native.LINK_MAX_LINKS + 1):
        chain = tmp_path / f"chain{hops}"
        chain.mkdir()
        (chain / "end.bin").write_bytes(b"x")
        previous = "end.bin"
        for i in range(hops):
            name = f"l{i}.bin"
            os.symlink(chain / previous, chain / name)
            previous = name
        if hops == _native.LINK_MAX_LINKS:
            assert _native.link_resolve_within(str(chain / previous), str(chain)).endswith("end.bin")
        else:
            with pytest.raises(LinkRefusedError, match="linked through too many other files to follow"):
                _native.link_resolve_within(str(chain / previous), str(chain))


def test_regular_folder_still_works_exactly_as_before(tmp_path):
    folder = tmp_path / "plain"
    folder.mkdir()
    (folder / "model.safetensors").write_bytes(b"weights")
    (folder / "config.json").write_text("{}")
    assert _native.link_model_folder(str(folder)) == str(folder)
    assert _native.link_resolve_within(str(folder / "config.json"), str(folder)) == os.path.realpath(
        folder / "config.json"
    )
    assert _native.link_is_within(str(folder / "model.safetensors"), str(folder))
    with _native.link_open_within(str(folder / "model.safetensors"), str(folder)) as handle:
        assert handle.read() == b"weights"


@_LINKS_FOLLOWED
def test_a_link_swapped_between_the_check_and_the_open_is_refused(tmp_path, reached):
    hub, snapshot = _hf_layout(tmp_path)
    outside = tmp_path / "outside.bin"
    outside.write_bytes(SENTINEL)
    link = snapshot / "model.safetensors"
    root = _native.link_model_folder(str(snapshot))

    def swap_to_outside(path):
        reached.append(path)
        os.remove(path)
        os.symlink(outside, path)

    with pytest.raises(LinkRefusedError, match="outside the model's folder"):
        _native.link_open_within(str(link), root, swap_to_outside)
    assert not any(p.endswith("outside.bin") for p in reached)


@_LINKS_FOLLOWED
def test_a_file_swapped_for_another_inside_the_root_is_refused(tmp_path):
    hub, snapshot = _hf_layout(tmp_path)
    other = hub / "models--org--name" / "blobs" / "other"
    other.write_bytes(b"not the same file")
    link = snapshot / "model.safetensors"
    root = _native.link_model_folder(str(snapshot))

    def swap_inside(path):
        os.remove(path)
        os.symlink(other, path)

    with pytest.raises(LinkRefusedError, match="changed while it was being read"):
        _native.link_open_within(str(link), root, swap_inside)


@_LINKS_FOLLOWED
def test_a_dangling_link_and_a_missing_file_fail_in_plain_words(tmp_path):
    folder = tmp_path / "model"
    folder.mkdir()
    os.symlink(folder / "gone.bin", folder / "dangling.bin")
    with pytest.raises(LinkRefusedError, match="could not be opened, so it wasn't read"):
        _native.link_open_within(str(folder / "dangling.bin"), str(folder))
    with pytest.raises(LinkRefusedError, match="could not be opened, so it wasn't read"):
        _native.link_open_within(str(folder / "missing.bin"), str(folder))


def test_a_directory_link_in_the_middle_of_a_path_is_refused(tmp_path, reached):
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    (outside_dir / "w.bin").write_bytes(SENTINEL)
    folder = tmp_path / "model"
    folder.mkdir()
    os.symlink(outside_dir, folder / "dir")
    with pytest.raises(LinkRefusedError, match="outside the model's folder"):
        _native.link_open_within(str(folder / "dir" / "w.bin"), str(folder), reached.append)
    assert not any(p.endswith("w.bin") for p in reached)


@_LINKS_FOLLOWED
def test_is_within_answers_yes_for_inside_and_no_for_an_escape(tmp_path):
    hub, snapshot = _hf_layout(tmp_path)
    root = _native.link_model_folder(str(snapshot))
    assert _native.link_is_within(str(snapshot / "model.safetensors"), root) is True
    outside = tmp_path / "outside.bin"
    outside.write_bytes(SENTINEL)
    os.remove(snapshot / "config.json")
    os.symlink(outside, snapshot / "config.json")
    assert _native.link_is_within(str(snapshot / "config.json"), root) is False


def test_refusal_messages_have_no_mechanism_words_or_hyphens(tmp_path):
    hub, snapshot = _hf_layout(tmp_path, shared=True)
    (hub / "blobs" / "ab" / "wtsha.refs").write_text("models--other--model/blobs/wtsha\n")
    folder = tmp_path / "model"
    folder.mkdir()
    outside = tmp_path / "outside.bin"
    outside.write_bytes(SENTINEL)
    os.symlink(outside, folder / "escape.bin")
    os.symlink(folder / "b.bin", folder / "a.bin")
    os.symlink(folder / "a.bin", folder / "b.bin")
    os.symlink(folder / "gone.bin", folder / "dangling.bin")
    messages = []
    for name in ("escape.bin", "a.bin", "dangling.bin"):
        with pytest.raises(LinkRefusedError) as caught:
            _native.link_open_within(str(folder / name), str(folder))
        messages.append(str(caught.value))
    with pytest.raises(LinkRefusedError) as caught:
        _native.link_open_within(str(snapshot / "model.safetensors"), _native.link_model_folder(str(snapshot)))
    messages.append(str(caught.value))
    for message in messages:
        lowered = message.lower()
        assert not [word for word in MECHANISM_WORDS if word in lowered], message
        assert "-" not in message, message


def test_a_seam_that_raises_stops_the_read_and_nothing_is_returned(tmp_path, reached):
    hub, snapshot = _hf_layout(tmp_path)
    root = _native.link_model_folder(str(snapshot))

    def boom(path):
        reached.append(path)
        raise RuntimeError("the seam refused")

    with pytest.raises(RuntimeError, match="the seam refused"):
        _native.link_open_within(str(snapshot / "model.safetensors"), root, boom)
    assert len(reached) == 1


def _open_descriptors():
    """The numbers of this process's open descriptors. Linux lists them in /proc, macOS in /dev/fd."""
    return os.listdir("/dev/fd" if sys.platform == "darwin" else "/proc/self/fd")


@pytest.mark.skipif(sys.platform == "win32", reason="counts the open descriptors through /proc, which Windows lacks")
def test_a_failed_fdopen_is_raised_and_the_descriptor_is_released(tmp_path, monkeypatch):
    hub, snapshot = _hf_layout(tmp_path)
    root = _native.link_model_folder(str(snapshot))

    def refuse(*args, **kwargs):
        raise OSError("injected fdopen failure")

    monkeypatch.setattr(os, "fdopen", refuse)
    before = len(_open_descriptors())
    with pytest.raises(OSError, match="injected fdopen failure"):
        _native.link_open_within(str(snapshot / "model.safetensors"), root)
    assert len(_open_descriptors()) == before


@pytest.mark.skipif(sys.platform != "win32", reason="the C runtime descriptor exists on Windows only")
def test_a_failed_runtime_descriptor_on_windows_is_raised(tmp_path, monkeypatch):
    import msvcrt

    hub, snapshot = _hf_layout(tmp_path)
    root = _native.link_model_folder(str(snapshot))

    def refuse(*args, **kwargs):
        raise OSError("injected open_osfhandle failure")

    monkeypatch.setattr(msvcrt, "open_osfhandle", refuse)
    with pytest.raises(OSError, match="injected open_osfhandle failure"):
        _native.link_open_within(str(snapshot / "model.safetensors"), root)


def test_a_path_object_is_taken_the_same_as_its_text(tmp_path):
    _, snapshot = _hf_layout(tmp_path)
    root = _native.link_model_folder(snapshot)
    assert root == _native.link_model_folder(str(snapshot))
    weights = snapshot / "model.safetensors"
    assert _native.link_resolve_within(weights, root) == _native.link_resolve_within(str(weights), root)
    assert _native.link_is_within(weights, root) is True
    with _native.link_open_within(weights, root) as handle:
        assert handle.read(1)


def test_a_value_that_is_not_a_path_is_refused_as_a_type_error(tmp_path):
    _, snapshot = _hf_layout(tmp_path)
    root = _native.link_model_folder(snapshot)
    with pytest.raises(TypeError):
        _native.link_model_folder(42)
    with pytest.raises(TypeError):
        _native.link_resolve_within(42, root)
    with pytest.raises(TypeError):
        _native.link_is_within(snapshot / "model.safetensors", 42)
    with pytest.raises(TypeError):
        _native.link_open_within(42, root)
