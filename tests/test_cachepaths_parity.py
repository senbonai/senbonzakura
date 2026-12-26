# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The link rule gives the same answer as it did before the Rust port, on every case below.

Each case is a real layout in `tmp_path`: real files, real symlinks, and for the Windows golden real Windows
links. The answer recorded for a case is what `resolve_within`, `model_folder` and `open_within` returned or
refused. The goldens in `tests/golden/cachepaths/` were written by the Python module before the port: `linux.json`
on a Linux machine and `windows.json` on a Windows machine. This test compares the current answer with the
golden for the machine it runs on, so one record checks both the Python-era rule and the Rust-era rule.

A golden changes only in a commit that says why the recorded answer was wrong and why the new one is right.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from senbonzakura import _native, cachepaths

GOLDEN_DIR = Path(__file__).resolve().parent / "golden" / "cachepaths"
GOLDEN = GOLDEN_DIR / ("windows.json" if sys.platform == "win32" else "linux.json")
HOSTILE_PAYLOAD = b"OUTSIDE-SENTINEL-BYTES"


def _write(path: Path, data: bytes | str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, bytes):
        path.write_bytes(data)
    else:
        path.write_text(data, encoding="utf-8", newline="")
    return path


def _link(target: Path | str, link: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    is_dir = isinstance(target, Path) and target.is_dir()
    os.symlink(target, link, target_is_directory=is_dir)


def _hf(base: Path, *, shared: bool, record: str | bytes | None = "default", tagged: bool = False):
    """A Hugging Face cache: a snapshot of links. `shared` keeps the bytes in `<hub>/blobs/ab/` with a record."""
    hub = base / "hub"
    model = hub / "models--org--name"
    if shared:
        store = hub / "blobs" / "ab"
        store.mkdir(parents=True)
        if tagged:
            _write(hub / "CACHEDIR.TAG", "Signature: 8a477f597d28d172789f06886806bc55\n")
        for name, payload in (("wtsha", b"weights"), ("cfgsha", b"{}")):
            _write(store / name, payload)
            if record == "default":
                _write(store / f"{name}.refs", f"models--org--name/blobs/{name}\n")
            elif record is not None:
                _write(store / f"{name}.refs", record)
        for name in ("wtsha", "cfgsha"):
            _link(f"../../blobs/ab/{name}", model / "blobs" / name)
    else:
        _write(model / "blobs" / "wtsha", b"weights")
        _write(model / "blobs" / "cfgsha", b"{}")
    snapshot = model / "snapshots" / "rev1"
    snapshot.mkdir(parents=True)
    _link("../../blobs/wtsha", snapshot / "model.safetensors")
    _link("../../blobs/cfgsha", snapshot / "config.json")
    return hub, model, snapshot


def _cases(base: Path) -> dict[str, tuple[str, str]]:
    """Each case as (path, root). The layouts are built under `base`, one folder per case."""
    cases: dict[str, tuple[str, str]] = {}

    def add(name: str, path: Path | str, root: Path | str) -> None:
        cases[name] = (str(path), str(root))

    _, model, snap = _hf(base / "hf_plain", shared=False)
    add("hf_plain", snap / "model.safetensors", snap)
    _, model, snap = _hf(base / "hf_shared", shared=True)
    add("hf_shared", snap / "model.safetensors", snap)
    _, model, snap = _hf(base / "hf_shared_tagged", shared=True, tagged=True)
    add("hf_shared_tagged", snap / "config.json", snap)
    _, model, snap = _hf(
        base / "hf_crlf_other_models",
        shared=True,
        record=b"models--other--model/blobs/wtsha\r\n  models--org--name/blobs/wtsha \r\n",
    )
    add("hf_crlf_other_models", snap / "model.safetensors", snap)
    _, model, snap = _hf(base / "root_model_folder", shared=True)
    add("root_model_folder", snap / "model.safetensors", model)
    add("root_trailing_separator", snap / "model.safetensors", str(snap) + os.sep)
    add("root_is_symlink", snap / "model.safetensors", _link_to(base / "root_symlink", model))

    hub, model, snap = _hf(base / "escape_absolute", shared=False)
    outside = _write(base / "escape_absolute" / "outside.bin", b"OUTSIDE")
    os.remove(snap / "model.safetensors")
    _link(outside, snap / "model.safetensors")
    add("escape_absolute", snap / "model.safetensors", snap)

    hub, model, snap = _hf(base / "escape_relative", shared=False)
    os.remove(snap / "model.safetensors")
    _link("../../../../outside.bin", snap / "model.safetensors")
    add("escape_relative", snap / "model.safetensors", snap)

    cache = base / "other_model" / "hub"
    _write(cache / "models--other--model" / "blobs" / "othersha", HOSTILE_PAYLOAD)
    snap = cache / "models--org--name" / "snapshots" / "rev1"
    snap.mkdir(parents=True)
    _link(cache / "models--other--model" / "blobs" / "othersha", snap / "model.safetensors")
    add("other_model_blob", snap / "model.safetensors", snap)

    hub, model, snap = _hf(base / "shared_other_owner", shared=True)
    store = hub / "blobs" / "ab"
    _write(store / "othersha", HOSTILE_PAYLOAD)
    _write(store / "othersha.refs", "models--other--model/blobs/othersha\n")
    _link("../../blobs/ab/othersha", model / "blobs" / "othersha")
    os.remove(snap / "model.safetensors")
    _link("../../blobs/othersha", snap / "model.safetensors")
    add("shared_other_owner", snap / "model.safetensors", snap)

    hub, model, snap = _hf(base / "record_other_entry", shared=True,
                           record="models--org--name/blobs/some-other-entry\n")
    add("record_other_entry", snap / "model.safetensors", snap)

    hub, model, snap = _hf(base / "shared_no_record", shared=True, record=None)
    add("shared_no_record", snap / "model.safetensors", snap)

    hub, model, snap = _hf(base / "record_directory", shared=True, record=None)
    (hub / "blobs" / "ab" / "wtsha.refs").mkdir()
    add("record_directory", snap / "model.safetensors", snap)

    hub, model, snap = _hf(base / "record_oversized", shared=True, record="x" * (cachepaths.MAX_RECORD_BYTES + 1))
    add("record_oversized", snap / "model.safetensors", snap)

    hub, model, snap = _hf(base / "record_not_utf8", shared=True, record=b"\xff\xfe models--org--name/blobs/wtsha")
    add("record_not_utf8", snap / "model.safetensors", snap)

    line = "models--org--name/blobs/wtsha\n"
    hub, model, snap = _hf(
        base / "record_exact_limit",
        shared=True,
        record=line + "#" * (cachepaths.MAX_RECORD_BYTES - len(line)),
    )
    add("record_exact_limit", snap / "model.safetensors", snap)

    hub, model, snap = _hf(
        base / "record_python_breaks",
        shared=True,
        record="junk\x1cmodels--org--name/blobs/wtsha other\n",
    )
    add("record_python_breaks", snap / "model.safetensors", snap)

    hub, model, snap = _hf(base / "record_bom", shared=True, record="\ufeffmodels--org--name/blobs/wtsha\n")
    add("record_bom", snap / "model.safetensors", snap)

    hub, model, snap = _hf(base / "store_direct", shared=True)
    os.remove(snap / "model.safetensors")
    _link("../../../blobs/ab/wtsha", snap / "model.safetensors")
    add("store_direct", snap / "model.safetensors", snap)

    hub, model, snap = _hf(base / "hub_outside_store", shared=True)
    _write(hub / "other" / "x.bin", HOSTILE_PAYLOAD)
    os.remove(model / "blobs" / "wtsha")
    _link("../../other/x.bin", model / "blobs" / "wtsha")
    add("hub_outside_store", snap / "model.safetensors", snap)

    stray = base / "stray" / "hub" / "not-a-model"
    _hf(base / "stray", shared=True)
    stray.mkdir(parents=True)
    _link("../blobs/ab/wtsha", stray / "model.safetensors")
    add("stray_not_model", stray / "model.safetensors", stray)

    folder = base / "loop"
    _write(folder / "data.bin", b"x")
    _link(folder / "b.bin", folder / "a.bin")
    _link(folder / "a.bin", folder / "b.bin")
    add("loop", folder / "a.bin", folder)

    for hops in (cachepaths.MAX_LINKS, cachepaths.MAX_LINKS + 1):
        chain = base / f"chain{hops}"
        _write(chain / "end.bin", b"x")
        previous = "end.bin"
        for i in range(hops):
            _link(chain / previous, chain / f"l{i}.bin")
            previous = f"l{i}.bin"
        add(f"chain_{hops}", chain / previous, chain)

    folder = base / "plain_folder"
    _write(folder / "model.safetensors", b"weights")
    _write(folder / "config.json", "{}")
    add("plain_folder_config", folder / "config.json", folder)
    add("plain_folder_missing", folder / "missing.bin", folder)

    folder = base / "dangling"
    folder.mkdir()
    _link(folder / "gone.bin", folder / "dangling.bin")
    add("dangling_link", folder / "dangling.bin", folder)

    folder = base / "dir_in_middle"
    outside_dir = base / "dir_in_middle_outside"
    _write(outside_dir / "w.bin", HOSTILE_PAYLOAD)
    folder.mkdir()
    _link(outside_dir, folder / "dir")
    add("dir_link_in_middle", folder / "dir" / "w.bin", folder)

    folder = base / "plain_link"
    _write(folder / "real.bin", b"x")
    _link(folder / "real.bin", folder / "link.bin")
    add("plain_link_in_plain_folder", folder / "link.bin", folder)
    add("plain_real_in_plain_folder", folder / "real.bin", folder)

    folder = base / "dangling_outside"
    folder.mkdir()
    _link("../../nothing/x.bin", folder / "x.bin")
    add("dangling_link_outside", folder / "x.bin", folder)
    return cases


def _link_to(link: Path, target: Path) -> Path:
    _link(target, link)
    return link


def _normalise(text: str, base: Path) -> str:
    roots = {str(base), os.path.realpath(base)}
    for root in sorted(roots, key=len, reverse=True):
        text = text.replace(root, "<root>")
    return text.replace("\\", "/")


def _outcome(path: str, root: str, base: Path, open_with=None) -> dict:
    open_with = open_with or cachepaths.open_within
    record: dict = {"model": _normalise(cachepaths.model_folder(root), base)}
    try:
        record["resolve"] = ["resolved", _normalise(cachepaths.resolve_within(path, root), base)]
    except cachepaths.LinkRefusedError as exc:
        record["resolve"] = ["refused", str(exc)]
    try:
        with open_with(path, root) as handle:
            record["open"] = ["read", handle.read().hex()]
    except cachepaths.LinkRefusedError as exc:
        record["open"] = ["refused", str(exc)]
    return record


def collect(base: Path, open_with=None) -> dict[str, dict]:
    """The answer for every case, keyed by case name. `base` must be an empty folder."""
    if base.exists() and any(base.iterdir()):
        raise ValueError(f"{base} is not empty, so the cases would be built over an old layout")
    return {name: _outcome(path, root, base, open_with) for name, (path, root) in sorted(_cases(base).items())}


def _recorded() -> dict[str, dict]:
    return json.loads(GOLDEN.read_text(encoding="utf-8"))


def pytest_generate_tests(metafunc):
    if "name" in metafunc.fixturenames:
        metafunc.parametrize("name", sorted(_recorded()))


def test_the_answer_for_each_case_matches_the_recorded_one(tmp_path, name):
    actual = collect(tmp_path)
    assert name in actual, f"the case {name} is no longer built"
    assert actual[name] == _recorded()[name]


def test_the_native_open_gives_the_recorded_answer_for_each_case(tmp_path, name):
    # The binding's own open, before the Python function that calls it is removed. Both must match the golden.
    actual = collect(tmp_path, open_with=_native.link_open_within)
    assert name in actual, f"the case {name} is no longer built"
    assert actual[name]["open"] == _recorded()[name]["open"]


def test_every_recorded_case_is_built_and_no_case_is_missing(tmp_path):
    assert sorted(collect(tmp_path)) == sorted(_recorded())


def test_collect_refuses_a_base_that_already_holds_files(tmp_path):
    (tmp_path / "stale.txt").write_text("from an earlier run", encoding="utf-8")
    with pytest.raises(ValueError, match="is not empty"):
        collect(tmp_path)
