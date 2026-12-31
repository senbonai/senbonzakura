# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""A model read from held files is recorded under its real path (`senbonzakura.heldpath`)."""
import io
import json
import os
import sys

import pytest

from senbonzakura import checkpoint, entry, heldpath, stamps
from senbonzakura.crashsafe import atomic_write
from senbonzakura.events import EventLog

LINUX = sys.platform.startswith("linux")
posix_paths = pytest.mark.skipif(
    os.name != "posix", reason="a held folder ends in a POSIX real path, which Windows cannot spell")


@pytest.fixture(autouse=True)
def forget(monkeypatch):
    monkeypatch.setattr(heldpath, "_prefixes", set())
    monkeypatch.setattr(sys, "argv", ["tool"])


def held(base, real):
    return f"{base}/{heldpath.MARKER}{real}"


def test_the_real_path_is_what_follows_the_marker(tmp_path):
    path = held(tmp_path / "v", "/srv/models/one")
    assert heldpath.real(path) == "/srv/models/one"
    assert heldpath.real(f"{path}/config.json") == "/srv/models/one/config.json"


@pytest.mark.parametrize("given", ["/srv/model", "org/name", "", None, 3, b"/x/.senbonzakura-held/y"])
def test_anything_else_is_returned_as_given(given):
    assert heldpath.real(given) is given


@posix_paths
def test_a_path_object_inside_a_held_folder_is_answered_as_text(tmp_path):
    assert heldpath.real(tmp_path / heldpath.MARKER / "m") == "/m"


@pytest.mark.parametrize("base", ["/state/views/a", "/home/Zoë Q/state dir", '/odd"quote'])
@pytest.mark.parametrize("ascii_only", [True, False])
def test_a_text_is_restored_plain_and_as_json(base, ascii_only):
    path = held(base, "/models/one")
    heldpath.note(path + "/")
    document = json.dumps({"model": path, "file": f"{path}/config.json"}, ensure_ascii=ascii_only)
    assert json.loads(heldpath.restore(document)) == {"model": "/models/one", "file": "/models/one/config.json"}
    assert heldpath.restore(f"loading {path} now") == "loading /models/one now"


def test_the_held_folders_named_on_the_command_line_are_known(monkeypatch):
    path = held("/state/v", "/models/one")
    monkeypatch.setattr(sys, "argv", ["tool", f"--model={path}"])
    assert heldpath.restore(f"--model={path}") == "--model=/models/one"


def test_a_text_that_names_no_held_folder_is_left_alone():
    heldpath.note(None, "/plain/path", 4)
    assert heldpath.restore("/plain/path and /state/v") == "/plain/path and /state/v"


@posix_paths
def test_a_published_file_names_the_real_path(tmp_path):
    path = held(tmp_path, "/models/one")
    heldpath.note(path + "/")
    with atomic_write(tmp_path / "result.json") as f:
        json.dump({"model": path}, f)
    assert json.loads((tmp_path / "result.json").read_text()) == {"model": "/models/one"}
    with atomic_write(tmp_path / "raw.bin", binary=True) as f:
        f.write(path.encode())
    assert (tmp_path / "raw.bin").read_bytes() == path.encode()


@posix_paths
def test_an_event_names_the_real_path(tmp_path):
    path = held(tmp_path, "/models/one")
    heldpath.note(path + "/")
    with EventLog(str(tmp_path / "events.jsonl")) as events:
        events.emit("base_model_released", path=path)
    assert json.loads((tmp_path / "events.jsonl").read_text())["path"] == "/models/one"


@posix_paths
def test_the_identity_of_a_held_model_is_its_real_one(tmp_path):
    path = held(tmp_path, "/models/one")
    os.makedirs(path)

    class Model:
        class config:  # noqa: N801
            _name_or_path = path

    identity = stamps.model_identity(Model(), path)
    assert (identity["given"], identity["id"]) == ("/models/one", "/models/one")


@pytest.mark.skipif(not LINUX, reason="only Linux can name an open file for another process")
def test_a_new_link_keeps_leading_to_the_held_file_after_its_name_is_taken(tmp_path):
    blob = tmp_path / "blob"
    blob.write_bytes(b"checked")
    folder = tmp_path / heldpath.MARKER / "model"
    folder.mkdir(parents=True)
    with blob.open("rb") as handle:
        link = folder / "weights"
        link.symlink_to(f"/proc/{os.getpid()}/fd/{handle.fileno()}")
        assert heldpath.link_target(link) == link
        (tmp_path / "evil").write_bytes(b"evil")
        os.replace(tmp_path / "evil", blob)
        assert heldpath.link_target(link).read_bytes() == b"checked"


@pytest.mark.skipif(os.name != "posix", reason="making a link needs a privilege on Windows")
def test_a_new_link_otherwise_points_at_the_resolved_file(tmp_path):
    (tmp_path / "blob").write_bytes(b"x")
    (tmp_path / "plain").symlink_to(tmp_path / "blob")
    assert heldpath.link_target(tmp_path / "plain") == (tmp_path / "blob").resolve()
    folder = tmp_path / heldpath.MARKER
    folder.mkdir()
    (folder / "other").symlink_to(tmp_path / "blob")
    assert heldpath.link_target(folder / "other") == (tmp_path / "blob").resolve()
    (folder / "file").write_bytes(b"y")
    assert heldpath.link_target(folder / "file") == (folder / "file").resolve()


@pytest.mark.skipif(not LINUX, reason="only Linux can name an open file for another process")
def test_the_converter_takes_a_held_link_and_still_refuses_one_that_leaves_the_folder(tmp_path):
    (tmp_path / "blob").write_bytes(b"x")
    folder = tmp_path / heldpath.MARKER / "model"
    folder.mkdir(parents=True)
    with (tmp_path / "blob").open("rb") as handle:
        (folder / "model.safetensors").symlink_to(f"/proc/{os.getpid()}/fd/{handle.fileno()}")
        assert checkpoint.link_refusals(folder) == []
        (folder / "other").symlink_to(tmp_path / "blob")
        [refused] = checkpoint.link_refusals(folder)
        assert refused.strip().startswith("other ->")


@posix_paths
def test_a_command_given_a_held_folder_prints_the_real_path(tmp_path, monkeypatch):
    path = held(tmp_path, "/models/one")
    out, err = io.StringIO(), io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    heldpath.restore_output(["--model", path])
    assert sys.stdout.write(f"loading {path} now") == len(f"loading {path} now")
    print(path, file=sys.stderr)
    sys.stdout.flush()
    assert (out.getvalue(), err.getvalue()) == ("loading /models/one now", "/models/one\n")


def test_a_command_given_no_held_folder_prints_as_before(monkeypatch):
    out = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    heldpath.restore_output(["--model", "/plain", None])
    assert sys.stdout is out


def test_the_front_door_restores_what_it_prints(tmp_path, capsys):
    path = held(tmp_path, "/models/one")
    with pytest.raises(SystemExit):
        entry.main(["no-such-command", path])
    captured = capsys.readouterr()
    assert heldpath.MARKER not in captured.out + captured.err
