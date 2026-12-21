# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The edges of the wheel check: stale bytecode, unreadable members, source distributions.

`tools/ci/check_wheel.py` is the gate between a build and strangers, and its happy path was always
tested. These cover what happens when the artefact is odd: a wheel that carries compiled bytecode,
a data blob that cannot be read, metadata that is missing, a source distribution with a binary in
it, and the command line for each of those. A gate that has only been shown the easy cases has not
been shown to say no.
"""
import importlib.util
import io
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "check_wheel", Path(__file__).resolve().parent.parent / "tools" / "ci" / "check_wheel.py")
cw = importlib.util.module_from_spec(_SPEC)
sys.modules["check_wheel"] = cw
_SPEC.loader.exec_module(cw)


def _wheel(tmp_path, members, name="thing-1.0-py3-none-any.whl"):
    path = tmp_path / name
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("thing-1.0.dist-info/WHEEL", "Wheel-Version: 1.0\nTag: py3-none-any\n")
        for member, data in members.items():
            z.writestr(member, data)
    return path


def _sdist(tmp_path, members, name="thing-1.0.tar.gz"):
    path = tmp_path / name
    with tarfile.open(path, "w:gz") as tar:
        for member, data in members.items():
            info = tarfile.TarInfo(member)
            if data is None:
                info.type = tarfile.DIRTYPE
                tar.addfile(info)
                continue
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


def test_compiled_bytecode_in_a_wheel_is_a_problem(tmp_path):
    path = _wheel(tmp_path, {"thing/__pycache__/a.cpython-314.pyc": b"x", "thing/a.py": b""})
    found = cw.problems(cw.inspect(path))
    assert len(found) == 1
    assert "compiled bytecode" in found[0] and "__pycache__" in found[0]


def test_a_wheel_with_no_bytecode_has_no_bytecode_problem(tmp_path):
    path = _wheel(tmp_path, {"thing/a.py": b""})
    assert cw.problems(cw.inspect(path)) == []


def test_a_data_blob_that_cannot_be_read_is_skipped_not_fatal(tmp_path, monkeypatch):
    path = _wheel(tmp_path, {"thing/data.json": b'"/home/someone/x"'})
    real = zipfile.ZipFile.read

    def read(self, name, *args, **kwargs):
        if name == "thing/data.json":
            raise OSError("disk went away")
        return real(self, name, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "read", read)
    assert cw.leaks_a_build_path(path) == []


def test_a_build_path_in_a_data_blob_is_reported(tmp_path):
    path = _wheel(tmp_path, {"thing/data.json": b'{"p": "/home/someone/cache/x"}'})
    found = cw.leaks_a_build_path(path)
    assert found and "thing/data.json" in found[0]


def test_a_wheel_with_no_metadata_file_cannot_be_checked_for_dependencies(tmp_path):
    path = _wheel(tmp_path, {})
    found = cw.prerelease_dependency_in_a_release(path)
    assert len(found) == 1
    assert "could not read the wheel's metadata" in found[0]


def test_a_file_that_is_not_a_zip_cannot_be_checked_for_dependencies(tmp_path):
    path = tmp_path / "thing-1.0-py3-none-any.whl"
    path.write_bytes(b"not a zip")
    assert "could not read the wheel's metadata" in cw.prerelease_dependency_in_a_release(path)[0]


def test_an_sdist_with_a_binary_is_refused_by_name(tmp_path):
    path = _sdist(tmp_path, {"thing-1.0/vendor/bin/linux-x86_64/lib.so": b"x",
                             "thing-1.0/vendor/bin/linux-x86_64/llama-quantize": b"x",
                             "thing-1.0/vendor/bin/LICENSE": b"x",
                             "thing-1.0/vendor/bin/linux-x86_64": None,
                             "thing-1.0/a.py": b""})
    found = cw.sdist_problems(path)
    assert len(found) == 1
    assert "2 platform-specific file(s)" in found[0]
    assert "lib.so" in found[0] and "llama-quantize" in found[0]


def test_a_clean_sdist_has_no_problems(tmp_path):
    assert cw.sdist_problems(_sdist(tmp_path, {"thing-1.0/a.py": b""})) == []


def test_an_unreadable_sdist_is_reported(tmp_path):
    path = tmp_path / "thing-1.0.tar.gz"
    path.write_bytes(b"not a tarball")
    found = cw.sdist_problems(path)
    assert len(found) == 1 and "could not be read as a source distribution" in found[0]


def test_the_command_line_passes_a_clean_sdist(tmp_path, capsys):
    assert cw.main([str(_sdist(tmp_path, {"thing-1.0/a.py": b""}))]) == 0
    assert "carries nothing platform-specific" in capsys.readouterr().out


def test_the_command_line_fails_a_dirty_sdist(tmp_path, capsys):
    assert cw.main([str(_sdist(tmp_path, {"thing-1.0/x.dll": b"x"}))]) == 1
    out = capsys.readouterr().out
    assert "PROBLEM" in out and "would install a binary that cannot run" in out


def test_expect_failure_accepts_a_dirty_sdist_and_rejects_a_clean_one(tmp_path, capsys):
    dirty = _sdist(tmp_path, {"thing-1.0/x.pyd": b"x"}, name="dirty-1.0.tar.gz")
    clean = _sdist(tmp_path, {"thing-1.0/a.py": b""}, name="clean-1.0.tar.gz")
    assert cw.main(["--expect-failure", str(dirty)]) == 0
    assert "this check has teeth" in capsys.readouterr().out
    assert cw.main(["--expect-failure", str(clean)]) == 1
    assert "an sdist built to be wrong passed" in capsys.readouterr().out


def test_a_missing_file_is_a_usage_error(tmp_path, capsys):
    assert cw.main([str(tmp_path / "nope.whl")]) == 2
    assert "no such file" in capsys.readouterr().err


def test_a_file_that_is_not_a_wheel_is_a_usage_error(tmp_path, capsys):
    path = tmp_path / "thing-1.0-py3-none-any.whl"
    path.write_bytes(b"not a zip")
    assert cw.main([str(path)]) == 2
    assert "could not be read as a wheel" in capsys.readouterr().err


def test_a_filename_with_too_few_fields_is_a_usage_error(tmp_path, capsys):
    path = _wheel(tmp_path, {}, name="thing.whl")
    assert cw.main([str(path)]) == 2
    assert "too few fields" in capsys.readouterr().err


def test_release_and_intermediate_together_are_refused(tmp_path, capsys):
    path = _wheel(tmp_path, {})
    assert cw.main(["--release", "--intermediate", str(path)]) == 1
    assert "contradict each other" in capsys.readouterr().out


def test_an_intermediate_release_wheel_says_what_it_skipped(tmp_path, capsys):
    path = _wheel(tmp_path, {}, name="senbonzakura-1.0-py3-none-any.whl")
    assert cw.main(["--intermediate", str(path)]) == 1
    out = capsys.readouterr().out
    assert "release checks  ON" in out or "not published" in out


@pytest.mark.parametrize(("expect_failure", "code", "word"),
                         [(False, 0, "OK: the tag"), (True, 1, "FAILED: a wheel built")])
def test_an_honest_wheel_passes_and_fails_the_inverted_check(tmp_path, capsys, expect_failure, code, word):
    path = _wheel(tmp_path, {"thing/a.py": b""})
    argv = (["--expect-failure"] if expect_failure else []) + [str(path)]
    assert cw.main(argv) == code
    assert word in capsys.readouterr().out


def test_a_dishonest_wheel_fails_and_passes_the_inverted_check(tmp_path, capsys):
    path = _wheel(tmp_path, {"thing/lib.so": b"x"})
    assert cw.main([str(path)]) == 1
    assert "does not describe itself honestly" in capsys.readouterr().out
    assert cw.main(["--expect-failure", str(path)]) == 0
    assert "this check has teeth" in capsys.readouterr().out
