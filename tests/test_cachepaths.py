# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The one link rule for model folders (`senbonzakura.cachepaths`), tested on real symlinks in `tmp_path`.

Every escape target lives outside the model's folder and the shared blob folder, and the outside file's bytes
are a sentinel. The recorder below stands in for the module's `open`, so a test fails if the module ever opens
an outside file, even when it would then refuse the read. A refusal alone is not enough evidence that nothing
was read.

The shared layout copies a real Hugging Face cache (checked on the GPU machine on 2026-12-13): a snapshot file links to
`<model>/blobs/<name>`, which links to `<hub>/blobs/<xx>/<hash>`, and the blob has a `<hash>.refs` record beside it
whose line `<model folder>/blobs/<name>` says which model owns the link.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

from senbonzakura import cachepaths
from senbonzakura.cachepaths import LinkRefusedError

SENTINEL = b"OUTSIDE-SENTINEL-BYTES"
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
def recorded_opens(monkeypatch):
    """Every path the module opens is recorded. An outside path being opened is the failure this suite is for."""
    opened = []
    real_open = open

    def recorder(path, *args, **kwargs):
        opened.append(os.fspath(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(cachepaths, "open", recorder, raising=False)
    return opened


def test_hf_cache_symlinks_inside_root_are_accepted(tmp_path):
    for shared, tagged in ((False, False), (True, False), (True, True)):
        case = tmp_path / f"case-{shared}-{tagged}"
        case.mkdir()
        hub, snapshot = _hf_layout(case, shared=shared, tagged=tagged)
        root = cachepaths.model_folder(str(snapshot))
        assert os.path.realpath(root) == os.path.realpath(hub / "models--org--name")
        real = cachepaths.resolve_within(str(snapshot / "model.safetensors"), root)
        assert real.endswith("wtsha")
        with cachepaths.open_within(str(snapshot / "model.safetensors"), root) as handle:
            assert handle.read() == b"weights"


def test_a_shared_blob_is_followed_when_its_record_has_windows_line_endings_and_other_models(tmp_path):
    hub, snapshot = _hf_layout(tmp_path, shared=True)
    (hub / "blobs" / "ab" / "wtsha.refs").write_bytes(
        b"models--other--model/blobs/wtsha\r\n  models--org--name/blobs/wtsha \r\n"
    )
    root = cachepaths.model_folder(str(snapshot))
    with cachepaths.open_within(str(snapshot / "model.safetensors"), root) as handle:
        assert handle.read() == b"weights"


def test_the_root_is_the_model_folder_whether_given_the_snapshot_or_the_model_folder(tmp_path):
    hub, snapshot = _hf_layout(tmp_path, shared=True)
    repo = hub / "models--org--name"
    assert cachepaths.model_folder(str(repo)) == cachepaths.model_folder(str(snapshot)) == str(repo)
    plain = tmp_path / "not-a-cache"
    plain.mkdir()
    assert cachepaths.model_folder(str(plain)) == str(plain)


def test_symlink_escaping_cache_root_is_refused(tmp_path, recorded_opens):
    hub, snapshot = _hf_layout(tmp_path)
    outside = tmp_path / "outside.bin"
    outside.write_bytes(SENTINEL)
    link = snapshot / "model.safetensors"
    root = cachepaths.model_folder(str(snapshot))
    os.remove(link)
    os.symlink(outside, link)
    with pytest.raises(LinkRefusedError, match="is a link to somewhere outside the model's folder, so it wasn't read"):
        cachepaths.open_within(str(link), root)
    os.remove(link)
    os.symlink("../../../../outside.bin", link)
    with pytest.raises(LinkRefusedError, match="outside the model's folder"):
        cachepaths.resolve_within(str(link), root)
    assert not any(p.endswith("outside.bin") for p in recorded_opens)


def test_link_to_another_models_blob_is_refused(tmp_path, recorded_opens):
    cache = tmp_path / "hub"
    other = cache / "models--other--model" / "blobs"
    other.mkdir(parents=True)
    (other / "othersha").write_bytes(SENTINEL)
    snapshot = _model(cache)
    os.symlink(other / "othersha", snapshot / "model.safetensors")
    root = cachepaths.model_folder(str(snapshot))
    assert os.path.realpath(root) == os.path.realpath(cache / "models--org--name")
    with pytest.raises(LinkRefusedError, match="outside the model's folder"):
        cachepaths.open_within(str(snapshot / "model.safetensors"), root)
    assert not any(p.endswith("othersha") for p in recorded_opens)


def test_a_shared_blob_another_model_owns_is_refused_and_never_opened(tmp_path, recorded_opens):
    hub, snapshot = _hf_layout(tmp_path, shared=True)
    store = hub / "blobs" / "ab"
    (store / "othersha").write_bytes(SENTINEL)
    (store / "othersha.refs").write_text("models--other--model/blobs/othersha\n")
    model_blobs = hub / "models--org--name" / "blobs"
    os.symlink("../../blobs/ab/othersha", model_blobs / "othersha")
    os.remove(snapshot / "model.safetensors")
    os.symlink("../../blobs/othersha", snapshot / "model.safetensors")
    root = cachepaths.model_folder(str(snapshot))
    with pytest.raises(LinkRefusedError, match="this model's own record doesn't list, so it wasn't read"):
        cachepaths.open_within(str(snapshot / "model.safetensors"), root)
    assert not any(p.endswith("othersha") for p in recorded_opens)


def test_a_record_naming_this_model_under_another_entry_name_is_refused(tmp_path, recorded_opens):
    hub, snapshot = _hf_layout(tmp_path, shared=True)
    (hub / "blobs" / "ab" / "wtsha.refs").write_text("models--org--name/blobs/some-other-entry\n")
    root = cachepaths.model_folder(str(snapshot))
    with pytest.raises(LinkRefusedError, match="this model's own record doesn't list, so it wasn't read"):
        cachepaths.resolve_within(str(snapshot / "model.safetensors"), root)


def test_a_shared_blob_without_a_record_is_refused_in_plain_words(tmp_path, recorded_opens):
    hub, snapshot = _hf_layout(tmp_path, shared=True, record=False)
    root = cachepaths.model_folder(str(snapshot))
    with pytest.raises(LinkRefusedError, match="whose record could not be read, so it wasn't read"):
        cachepaths.open_within(str(snapshot / "model.safetensors"), root)
    assert not any(p.endswith("wtsha") for p in recorded_opens)


def test_an_unreadable_oversized_or_non_text_record_is_refused(tmp_path):
    hub, snapshot = _hf_layout(tmp_path, shared=True)
    record = hub / "blobs" / "ab" / "wtsha.refs"
    root = cachepaths.model_folder(str(snapshot))
    link = str(snapshot / "model.safetensors")

    os.remove(record)
    record.mkdir()
    with pytest.raises(LinkRefusedError, match="whose record could not be read"):
        cachepaths.resolve_within(link, root)
    record.rmdir()

    record.write_bytes(b"x" * (cachepaths.MAX_RECORD_BYTES + 1))
    with pytest.raises(LinkRefusedError, match="whose record could not be read"):
        cachepaths.resolve_within(link, root)

    record.write_bytes(b"\xff\xfe models--org--name/blobs/wtsha")
    with pytest.raises(LinkRefusedError, match="whose record could not be read"):
        cachepaths.resolve_within(link, root)


def test_a_record_exactly_at_the_size_limit_is_read(tmp_path):
    hub, snapshot = _hf_layout(tmp_path, shared=True)
    line = "models--org--name/blobs/wtsha\n"
    padding = "#" * (cachepaths.MAX_RECORD_BYTES - len(line))
    (hub / "blobs" / "ab" / "wtsha.refs").write_text(line + padding)
    assert cachepaths.resolve_within(str(snapshot / "model.safetensors"), cachepaths.model_folder(str(snapshot)))


def test_a_snapshot_link_straight_into_the_shared_store_is_refused(tmp_path, recorded_opens):
    hub, snapshot = _hf_layout(tmp_path, shared=True)
    os.remove(snapshot / "model.safetensors")
    os.symlink("../../../blobs/ab/wtsha", snapshot / "model.safetensors")
    root = cachepaths.model_folder(str(snapshot))
    with pytest.raises(LinkRefusedError, match="this model's own record doesn't list, so it wasn't read"):
        cachepaths.open_within(str(snapshot / "model.safetensors"), root)
    assert not any(p.endswith("wtsha") for p in recorded_opens)


def test_a_link_into_the_hub_outside_its_blob_store_is_refused(tmp_path, recorded_opens):
    hub, snapshot = _hf_layout(tmp_path, shared=True)
    elsewhere = hub / "other"
    elsewhere.mkdir()
    (elsewhere / "x.bin").write_bytes(SENTINEL)
    model_blobs = hub / "models--org--name" / "blobs"
    os.remove(model_blobs / "wtsha")
    os.symlink("../../other/x.bin", model_blobs / "wtsha")
    root = cachepaths.model_folder(str(snapshot))
    with pytest.raises(LinkRefusedError, match="outside the model's folder"):
        cachepaths.open_within(str(snapshot / "model.safetensors"), root)
    assert not any(p.endswith("x.bin") for p in recorded_opens)


def test_a_folder_that_is_not_a_model_gets_no_shared_store(tmp_path, recorded_opens):
    hub, _snapshot = _hf_layout(tmp_path, shared=True)
    stray = hub / "not-a-model"
    stray.mkdir()
    os.symlink("../blobs/ab/wtsha", stray / "model.safetensors")
    with pytest.raises(LinkRefusedError, match="outside the model's folder"):
        cachepaths.open_within(str(stray / "model.safetensors"), str(stray))
    assert not any(p.endswith("wtsha") for p in recorded_opens)


def test_symlink_loop_and_long_chain_are_refused(tmp_path, recorded_opens):
    # The chain test builds MAX_LINKS + 1 real links, so a bound that is far too large would otherwise build
    # millions of them before failing. The policy bound is 8; anything over 16 is a broken bound, refused here.
    assert cachepaths.MAX_LINKS <= 16
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "data.bin").write_bytes(b"x")
    os.symlink(folder / "b.bin", folder / "a.bin")
    os.symlink(folder / "a.bin", folder / "b.bin")
    with pytest.raises(LinkRefusedError, match="links back to itself, so it wasn't read"):
        cachepaths.resolve_within(str(folder / "a.bin"), str(folder))

    for hops in (cachepaths.MAX_LINKS, cachepaths.MAX_LINKS + 1):
        chain = tmp_path / f"chain{hops}"
        chain.mkdir()
        (chain / "end.bin").write_bytes(b"x")
        previous = "end.bin"
        for i in range(hops):
            name = f"l{i}.bin"
            os.symlink(chain / previous, chain / name)
            previous = name
        if hops == cachepaths.MAX_LINKS:
            assert cachepaths.resolve_within(str(chain / previous), str(chain)).endswith("end.bin")
        else:
            with pytest.raises(LinkRefusedError, match="linked through too many other files to follow"):
                cachepaths.resolve_within(str(chain / previous), str(chain))


def test_regular_folder_still_works_exactly_as_before(tmp_path):
    folder = tmp_path / "plain"
    folder.mkdir()
    (folder / "model.safetensors").write_bytes(b"weights")
    (folder / "config.json").write_text("{}")
    assert cachepaths.model_folder(str(folder)) == str(folder)
    assert cachepaths.resolve_within(str(folder / "config.json"), str(folder)) == os.path.realpath(
        folder / "config.json"
    )
    assert cachepaths.is_within(str(folder / "model.safetensors"), str(folder))
    with cachepaths.open_within(str(folder / "model.safetensors"), str(folder)) as handle:
        assert handle.read() == b"weights"


def test_a_link_swapped_between_the_check_and_the_open_is_refused(tmp_path, recorded_opens):
    hub, snapshot = _hf_layout(tmp_path)
    outside = tmp_path / "outside.bin"
    outside.write_bytes(SENTINEL)
    link = snapshot / "model.safetensors"
    root = cachepaths.model_folder(str(snapshot))

    def swap_to_outside(path):
        os.remove(path)
        os.symlink(outside, path)

    with pytest.raises(LinkRefusedError, match="outside the model's folder"):
        cachepaths.open_within(str(link), root, _between_check_and_open=swap_to_outside)
    assert not any(p.endswith("outside.bin") for p in recorded_opens)


def test_a_file_swapped_for_another_inside_the_root_is_refused(tmp_path):
    hub, snapshot = _hf_layout(tmp_path)
    other = hub / "models--org--name" / "blobs" / "other"
    other.write_bytes(b"not the same file")
    link = snapshot / "model.safetensors"
    root = cachepaths.model_folder(str(snapshot))

    def swap_inside(path):
        os.remove(path)
        os.symlink(other, path)

    with pytest.raises(LinkRefusedError, match="changed while it was being read"):
        cachepaths.open_within(str(link), root, _between_check_and_open=swap_inside)


def test_a_dangling_link_and_a_missing_file_fail_in_plain_words(tmp_path):
    folder = tmp_path / "model"
    folder.mkdir()
    os.symlink(folder / "gone.bin", folder / "dangling.bin")
    with pytest.raises(LinkRefusedError, match="could not be opened, so it wasn't read"):
        cachepaths.open_within(str(folder / "dangling.bin"), str(folder))
    with pytest.raises(LinkRefusedError, match="could not be opened, so it wasn't read"):
        cachepaths.open_within(str(folder / "missing.bin"), str(folder))


def test_a_directory_link_in_the_middle_of_a_path_is_refused(tmp_path, recorded_opens):
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    (outside_dir / "w.bin").write_bytes(SENTINEL)
    folder = tmp_path / "model"
    folder.mkdir()
    os.symlink(outside_dir, folder / "dir")
    with pytest.raises(LinkRefusedError, match="outside the model's folder"):
        cachepaths.open_within(str(folder / "dir" / "w.bin"), str(folder))
    assert not any(p.endswith("w.bin") for p in recorded_opens)


def test_a_link_the_system_cannot_read_fails_in_plain_words(tmp_path, monkeypatch):
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "real.bin").write_bytes(b"x")
    os.symlink(folder / "real.bin", folder / "link.bin")

    def refuse(path):
        raise PermissionError(13, "Permission denied", path)

    monkeypatch.setattr(os, "readlink", refuse)
    with pytest.raises(LinkRefusedError, match="could not be checked, so it wasn't read") as caught:
        cachepaths.resolve_within(str(folder / "link.bin"), str(folder))
    assert "Permission denied" not in str(caught.value)


def test_a_file_that_cannot_be_checked_after_the_open_is_refused(tmp_path, monkeypatch):
    hub, snapshot = _hf_layout(tmp_path)
    root = cachepaths.model_folder(str(snapshot))

    def unreadable(a, b):
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(os.path, "samestat", unreadable)
    with pytest.raises(LinkRefusedError, match="changed while it was being read"):
        cachepaths.open_within(str(snapshot / "model.safetensors"), root)


def test_is_within_answers_yes_for_inside_and_no_for_an_escape(tmp_path):
    hub, snapshot = _hf_layout(tmp_path)
    root = cachepaths.model_folder(str(snapshot))
    assert cachepaths.is_within(str(snapshot / "model.safetensors"), root) is True
    outside = tmp_path / "outside.bin"
    outside.write_bytes(SENTINEL)
    os.remove(snapshot / "config.json")
    os.symlink(outside, snapshot / "config.json")
    assert cachepaths.is_within(str(snapshot / "config.json"), root) is False


def test_windows_shortcuts_and_junctions_are_refused_in_plain_words(tmp_path, monkeypatch):
    monkeypatch.setattr(cachepaths, "_IS_WINDOWS", True)
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "real.bin").write_bytes(b"x")
    os.symlink(folder / "real.bin", folder / "link.bin")
    with pytest.raises(
        LinkRefusedError, match="is a shortcut or junction, which this doesn't follow, so it wasn't read"
    ):
        cachepaths.resolve_within(str(folder / "link.bin"), str(folder))
    assert cachepaths.resolve_within(str(folder / "real.bin"), str(folder)) == os.path.realpath(folder / "real.bin")


def test_a_junction_is_recognised_where_the_runtime_reports_it(tmp_path, monkeypatch):
    target = tmp_path / "plain.bin"
    target.write_bytes(b"x")
    monkeypatch.setattr(os.path, "isjunction", lambda path: True, raising=False)
    assert cachepaths._is_windows_link(str(target)) is True


def test_a_reparse_point_is_recognised_from_its_attributes(tmp_path, monkeypatch):
    target = tmp_path / "plain.bin"
    target.write_bytes(b"x")
    real_lstat = os.lstat

    def tagged(path, *args, **kwargs):
        result = real_lstat(path, *args, **kwargs)
        return SimpleNamespace(st_mode=result.st_mode, st_file_attributes=cachepaths._WINDOWS_REPARSE_POINT)

    assert cachepaths._is_windows_link(str(target)) is False
    monkeypatch.setattr(os, "lstat", tagged)
    assert cachepaths._is_windows_link(str(target)) is True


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
            cachepaths.open_within(str(folder / name), str(folder))
        messages.append(str(caught.value))
    with pytest.raises(LinkRefusedError) as caught:
        cachepaths.open_within(str(snapshot / "model.safetensors"), cachepaths.model_folder(str(snapshot)))
    messages.append(str(caught.value))
    for message in messages:
        lowered = message.lower()
        assert not [word for word in MECHANISM_WORDS if word in lowered], message
        assert "-" not in message, message
