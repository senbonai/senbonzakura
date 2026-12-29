# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The sharder that splits the full-suite workflow must lose no test and count none twice.

WHY THESE TESTS EXIST

The full-suite workflow runs eight shards per operating system and then checks that the shards between
them ran every collected test exactly once. If the split itself dropped a file, or the check accepted a
short run, the workflow would go green over tests that never ran, which is the failure this project
has been caught by before. These tests pin the split, the pytest-to-JUnit name mapping, and every
refusal the check makes.
"""
import collections
import importlib.util
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "tools" / "ci" / "shard_tests.py"

_spec = importlib.util.spec_from_file_location("shard_tests", MODULE)
shard_tests = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(shard_tests)


def _nodeids(files, per_file=2):
    return [f"tests/{name}::test_{n}" for name in files for n in range(per_file)]


FILES = [f"test_file_{n:02d}.py" for n in range(19)]


# ── the split ─────────────────────────────────────────────────────────────────────────────


def test_every_file_lands_in_exactly_one_shard():
    nodeids = _nodeids(FILES)
    shards = [shard_tests.shard_files(nodeids, index, 8) for index in range(8)]
    flat = [path for shard in shards for path in shard]
    assert sorted(flat) == sorted({f"tests/{name}" for name in FILES})
    assert len(flat) == len(set(flat))


def test_shards_are_balanced_to_within_one_file():
    shards = [shard_tests.shard_files(_nodeids(FILES), index, 8) for index in range(8)]
    sizes = [len(shard) for shard in shards]
    assert max(sizes) - min(sizes) <= 1


def test_shard_takes_every_nth_file_of_the_sorted_list():
    shard = shard_tests.shard_files(_nodeids(["b.py", "a.py", "c.py", "d.py"]), 1, 2)
    assert shard == ["tests/b.py", "tests/d.py"]


def test_the_split_does_not_depend_on_collection_order():
    forward = _nodeids(FILES)
    backward = list(reversed(forward))
    for index in range(8):
        assert shard_tests.shard_files(forward, index, 8) == shard_tests.shard_files(backward, index, 8)


def test_a_file_never_straddles_two_shards():
    nodeids = _nodeids(FILES, per_file=5)
    for index in range(8):
        files = shard_tests.shard_files(nodeids, index, 8)
        for name in files:
            # every nodeid of the file is in this shard's list, so the file's tests all run together
            assert len([n for n in nodeids if n.startswith(name + "::")]) == 5


@pytest.mark.parametrize("index", [-1, 8, 99])
def test_a_shard_index_outside_the_range_is_refused(index):
    with pytest.raises(shard_tests.ShardError, match="outside 0 to 7"):
        shard_tests.shard_files(_nodeids(FILES), index, 8)


def test_a_shard_count_below_one_is_refused():
    with pytest.raises(shard_tests.ShardError, match="at least 1"):
        shard_tests.shard_files(_nodeids(FILES), 0, 0)


def test_an_empty_shard_is_refused_rather_than_run_as_nothing():
    with pytest.raises(shard_tests.ShardError, match="has no test files, because there are only 2"):
        shard_tests.shard_files(_nodeids(["a.py", "b.py"]), 5, 8)


def test_nodeid_file_is_everything_before_the_first_separator():
    assert shard_tests.nodeid_file("tests/test_a.py::TestB::test_c[x::y]") == "tests/test_a.py"


# ── reading the collection ────────────────────────────────────────────────────────────────


def test_parse_collection_counts_the_selected_tests_not_the_total():
    stdout = (
        "tests/test_a.py::test_one\n"
        "tests/test_a.py::test_two\n"
        "2/5 tests collected (3 deselected) in 0.10s\n"
    )
    assert shard_tests.parse_collection(stdout, "log") == ["tests/test_a.py::test_one", "tests/test_a.py::test_two"]


def test_parse_collection_accepts_the_plain_summary_line():
    stdout = "tests/test_a.py::test_one\n1 test collected in 0.01s\n"
    assert shard_tests.parse_collection(stdout, "log") == ["tests/test_a.py::test_one"]


def test_parse_collection_refuses_output_with_no_summary_line():
    with pytest.raises(shard_tests.CollectError, match=r"no collection summary line.*log"):
        shard_tests.parse_collection("tests/test_a.py::test_one\n", "log")


def test_parse_collection_refuses_a_count_that_disagrees_with_the_list():
    stdout = "tests/test_a.py::test_one\n3 tests collected in 0.01s\n"
    with pytest.raises(shard_tests.CollectError, match="reported 3 selected tests but listed 1"):
        shard_tests.parse_collection(stdout, "log")


def test_parse_collection_refuses_a_nodeid_listed_twice():
    stdout = "tests/test_a.py::test_one\ntests/test_a.py::test_one\n2 tests collected in 0.01s\n"
    with pytest.raises(shard_tests.CollectError, match="collected more than once"):
        shard_tests.parse_collection(stdout, "log")


def test_read_nodeids_skips_blank_lines(tmp_path):
    path = tmp_path / "nodeids.txt"
    path.write_text("tests/a.py::x\n\n  tests/b.py::y  \n", encoding="utf-8")
    assert shard_tests.read_nodeids(path) == ["tests/a.py::x", "tests/b.py::y"]


def test_read_nodeids_refuses_a_missing_file(tmp_path):
    with pytest.raises(shard_tests.ShardError, match="cannot read the collected nodeids"):
        shard_tests.read_nodeids(tmp_path / "absent.txt")


def test_read_nodeids_refuses_an_empty_file(tmp_path):
    path = tmp_path / "nodeids.txt"
    path.write_text("\n", encoding="utf-8")
    with pytest.raises(shard_tests.ShardError, match="are empty"):
        shard_tests.read_nodeids(path)


def test_collect_writes_the_nodeids_and_its_log(tmp_path, monkeypatch):
    stdout = "tests/test_a.py::test_one\n1 test collected in 0.01s\n"
    monkeypatch.setattr(
        shard_tests.subprocess, "run",
        lambda *a, **k: SimpleNamespace(returncode=0, stdout=stdout, stderr=""))
    out = tmp_path / "collect" / "nodeids.txt"
    assert shard_tests.collect(out) == ["tests/test_a.py::test_one"]
    assert out.read_text(encoding="utf-8") == "tests/test_a.py::test_one\n"
    assert out.with_name("nodeids.txt.log").read_text(encoding="utf-8") == stdout


def test_collect_refuses_a_failed_pytest_run(tmp_path, monkeypatch):
    monkeypatch.setattr(
        shard_tests.subprocess, "run",
        lambda *a, **k: SimpleNamespace(returncode=2, stdout="", stderr="ImportError"))
    with pytest.raises(shard_tests.CollectError, match=r"exited with 2.*nodeids.txt.log"):
        shard_tests.collect(tmp_path / "nodeids.txt")


def test_collect_refuses_a_hung_pytest_run_and_says_where_the_log_is(tmp_path, monkeypatch):
    def hang(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="pytest", timeout=kwargs["timeout"])

    monkeypatch.setattr(shard_tests.subprocess, "run", hang)
    with pytest.raises(shard_tests.CollectError, match=r"timed out.*nodeids.txt.log"):
        shard_tests.collect(tmp_path / "nodeids.txt")
    assert "did not finish" in (tmp_path / "nodeids.txt.log").read_text(encoding="utf-8")


# ── junit names ───────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("nodeid", "expected"),
    [
        ("tests/test_a.py::test_b", ("tests.test_a", "test_b")),
        ("tests/test_a.py::TestC::test_d", ("tests.test_a.TestC", "test_d")),
        ("tests/test_a.py::test_e[x.y]", ("tests.test_a", "test_e[x.y]")),
        ("tests/test_a.py::test_f[1::2]", ("tests.test_a", "test_f[1::2]")),
        ("tests/sub/test_g.py::TestH::test_i[a]", ("tests.sub.test_g.TestH", "test_i[a]")),
        ("tests/test_a.py::()::test_j", ("tests.test_a", "test_j")),
        ("tests/data::item", ("tests.data", "item")),
    ],
)
def test_junit_key_matches_the_name_pytest_writes(nodeid, expected):
    assert shard_tests.junit_key(nodeid) == expected


def test_junit_key_matches_real_pytest_output(tmp_path):
    """The mapping is the one thing that could silently pass every check, so it is verified against
    the XML pytest actually writes for a file with a class, a dotted parameter and a `::` parameter.
    """
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_mapping.py").write_text(
        "import pytest\n"
        "class TestBox:\n"
        "    def test_plain(self):\n"
        "        pass\n"
        "@pytest.mark.parametrize('value', ['x.y', 'p::q'])\n"
        "def test_param(value):\n"
        "    pass\n",
        encoding="utf-8",
    )
    nodeids = shard_tests.collect(tmp_path / "nodeids.txt", root=tmp_path)
    junit = tmp_path / "junit.xml"
    subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", f"--junitxml={junit}", "tests"],
        cwd=tmp_path, check=True, capture_output=True, timeout=300)
    actual = shard_tests.read_testcases(junit)
    assert shard_tests.compare(nodeids, actual) == []
    assert sorted(actual) == sorted(shard_tests.junit_key(n) for n in nodeids)


# ── the check ─────────────────────────────────────────────────────────────────────────────


def test_compare_is_clean_when_every_test_ran_once():
    nodeids = _nodeids(["a.py", "b.py"])
    actual = [shard_tests.junit_key(n) for n in nodeids]
    assert shard_tests.compare(nodeids, actual) == []


def test_compare_reports_a_missing_test():
    nodeids = _nodeids(["a.py"])
    actual = [shard_tests.junit_key(nodeids[0])]
    problems = shard_tests.compare(nodeids, actual)
    assert any(p.startswith("missing: tests.a::test_1") for p in problems)
    assert any("the shards ran 1 tests but collection found 2" in p for p in problems)


def test_compare_reports_a_test_counted_twice():
    nodeids = _nodeids(["a.py"], per_file=1)
    key = shard_tests.junit_key(nodeids[0])
    problems = shard_tests.compare(nodeids, [key, key])
    assert any(p.startswith("duplicated: tests.a::test_0 was run 2 times") for p in problems)


def test_compare_reports_a_test_nobody_collected():
    nodeids = _nodeids(["a.py"], per_file=1)
    actual = [shard_tests.junit_key(nodeids[0]), ("tests.ghost", "test_none")]
    problems = shard_tests.compare(nodeids, actual)
    assert any(p.startswith("unexpected: tests.ghost::test_none") for p in problems)


def test_read_testcases_reads_the_classname_and_name(tmp_path):
    path = tmp_path / "junit.xml"
    path.write_text(
        '<testsuites><testsuite><testcase classname="tests.a" name="test_b"/>'
        '<testcase name="bare"/></testsuite></testsuites>',
        encoding="utf-8")
    assert shard_tests.read_testcases(path) == [("tests.a", "test_b"), ("", "bare")]


def test_read_testcases_refuses_malformed_xml(tmp_path):
    path = tmp_path / "junit.xml"
    path.write_text("<testsuites><testsuite>", encoding="utf-8")
    with pytest.raises(shard_tests.CheckError, match="cannot read the JUnit XML"):
        shard_tests.read_testcases(path)


def test_read_testcases_refuses_a_missing_file(tmp_path):
    with pytest.raises(shard_tests.CheckError, match="cannot read the JUnit XML"):
        shard_tests.read_testcases(tmp_path / "absent.xml")


def _junit_folder(root, slug, index, testcases=(), name="junit.xml"):
    folder = root / f"junit-{slug}-shard-{index}"
    folder.mkdir(parents=True, exist_ok=True)
    body = "".join(f'<testcase classname="{c}" name="{n}"/>' for c, n in testcases)
    (folder / name).write_text(f"<testsuites><testsuite>{body}</testsuite></testsuites>", encoding="utf-8")
    return folder


def _write_nodeids(path, nodeids):
    path.write_text("".join(f"{n}\n" for n in nodeids), encoding="utf-8")
    return path


def test_check_passes_when_all_shards_together_ran_everything_once(tmp_path):
    nodeids = _nodeids(["a.py", "b.py", "c.py"])
    nodeids_path = _write_nodeids(tmp_path / "nodeids.txt", nodeids)
    for index in range(3):
        mine = set(shard_tests.shard_files(nodeids, index, 3))
        cases = [shard_tests.junit_key(n) for n in nodeids if shard_tests.nodeid_file(n) in mine]
        _junit_folder(tmp_path / "junit", "ubuntu-latest", index, cases)
    report = shard_tests.check(nodeids_path, tmp_path / "junit", count=3)
    problems, reported = report["ubuntu-latest"]
    assert problems == []
    assert reported == len(nodeids)


def test_check_reports_a_missing_shard_and_its_missing_tests(tmp_path):
    nodeids = _nodeids(["a.py"])
    nodeids_path = _write_nodeids(tmp_path / "nodeids.txt", nodeids)
    _junit_folder(tmp_path / "junit", "windows-latest", 0, [])
    problems, _ = shard_tests.check(nodeids_path, tmp_path / "junit", count=2)["windows-latest"]
    assert any("missing shard(s) [1]" in p for p in problems)


def test_check_reports_a_shard_that_uploaded_no_xml(tmp_path):
    nodeids_path = _write_nodeids(tmp_path / "nodeids.txt", _nodeids(["a.py"], per_file=1))
    folder = tmp_path / "junit" / "junit-macos-latest-shard-0"
    folder.mkdir(parents=True)
    problems, _ = shard_tests.check(nodeids_path, tmp_path / "junit", count=1)["macos-latest"]
    assert problems == ["shard 0 uploaded no XML file", "the shards ran 0 tests but collection found 1",
                        "missing: tests.a::test_0 was collected but no shard ran it"]


def test_find_shard_folders_ignores_unrelated_folders_and_files(tmp_path):
    root = tmp_path / "junit"
    _junit_folder(root, "ubuntu-latest", 3)
    (root / "unrelated").mkdir()
    (root / "junit-stray-shard-x").mkdir()
    (root / "junit-file-shard-1").write_text("not a folder", encoding="utf-8")
    found = shard_tests.find_shard_folders(root)
    assert set(found) == {"ubuntu-latest"}
    assert set(found["ubuntu-latest"]) == {3}


def test_find_shard_folders_refuses_a_missing_root(tmp_path):
    with pytest.raises(shard_tests.CheckError, match="does not exist"):
        shard_tests.find_shard_folders(tmp_path / "absent")


def test_find_shard_folders_refuses_a_root_with_no_shard_folders(tmp_path):
    (tmp_path / "junit").mkdir()
    with pytest.raises(shard_tests.CheckError, match="no shard folders"):
        shard_tests.find_shard_folders(tmp_path / "junit")


def test_run_shard_passes_the_files_to_pytest_and_returns_its_code(tmp_path, monkeypatch):
    nodeids_path = _write_nodeids(tmp_path / "nodeids.txt", _nodeids(["a.py", "b.py"], per_file=1))
    seen = {}

    def fake_run(command, **kwargs):
        seen["command"] = command
        return SimpleNamespace(returncode=5)

    monkeypatch.setattr(shard_tests.subprocess, "run", fake_run)
    junit = tmp_path / "out" / "junit.xml"
    assert shard_tests.run_shard(nodeids_path, 0, junit, count=2) == 5
    assert "tests/a.py" in seen["command"]
    assert "tests/b.py" not in seen["command"]
    assert f"--junitxml={junit}" in seen["command"]
    assert "--allow-missing-model-cache" in seen["command"]
    assert junit.parent.is_dir()


def test_run_shard_counts_a_timed_out_shard_as_failed(tmp_path, monkeypatch, capsys):
    nodeids_path = _write_nodeids(tmp_path / "nodeids.txt", _nodeids(["a.py"], per_file=1))

    def hang(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="pytest", timeout=kwargs["timeout"])

    monkeypatch.setattr(shard_tests.subprocess, "run", hang)
    assert shard_tests.run_shard(nodeids_path, 0, tmp_path / "junit.xml", count=1) == 1
    assert "did not finish" in capsys.readouterr().out


# ── the command line ──────────────────────────────────────────────────────────────────────


def test_main_shard_prints_one_file_per_line(tmp_path, capsys):
    nodeids_path = _write_nodeids(tmp_path / "nodeids.txt", _nodeids(["a.py", "b.py"], per_file=1))
    assert shard_tests.main(["shard", "--nodeids", str(nodeids_path), "--index", "1", "--count", "2"]) == 0
    assert capsys.readouterr().out == "tests/b.py\n"


def test_main_reports_a_refused_shard_with_exit_code_2(tmp_path, capsys):
    nodeids_path = _write_nodeids(tmp_path / "nodeids.txt", _nodeids(["a.py"], per_file=1))
    assert shard_tests.main(["shard", "--nodeids", str(nodeids_path), "--index", "4", "--count", "2"]) == 2
    assert "outside 0 to 1" in capsys.readouterr().out


def test_main_run_returns_the_pytest_exit_code(tmp_path, monkeypatch):
    nodeids_path = _write_nodeids(tmp_path / "nodeids.txt", _nodeids(["a.py"], per_file=1))
    monkeypatch.setattr(shard_tests.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1))
    code = shard_tests.main(
        ["run", "--nodeids", str(nodeids_path), "--index", "0", "--count", "1", "--junit", str(tmp_path / "j.xml")])
    assert code == 1


def test_main_collect_writes_the_list_and_reports_the_count(tmp_path, monkeypatch, capsys):
    stdout = "tests/test_a.py::test_one\n1 test collected in 0.01s\n"
    monkeypatch.setattr(
        shard_tests.subprocess, "run",
        lambda *a, **k: SimpleNamespace(returncode=0, stdout=stdout, stderr=""))
    out = tmp_path / "nodeids.txt"
    assert shard_tests.main(["collect", "--out", str(out)]) == 0
    assert "collected 1 tests" in capsys.readouterr().out


def test_main_collect_reports_a_broken_collection_with_exit_code_2(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        shard_tests.subprocess, "run",
        lambda *a, **k: SimpleNamespace(returncode=4, stdout="", stderr=""))
    assert shard_tests.main(["collect", "--out", str(tmp_path / "n.txt")]) == 2
    assert "exited with 4" in capsys.readouterr().out


def test_main_check_exits_1_on_a_problem_and_0_when_clean(tmp_path, capsys):
    nodeids = _nodeids(["a.py"], per_file=1)
    nodeids_path = _write_nodeids(tmp_path / "nodeids.txt", nodeids)
    _junit_folder(tmp_path / "junit", "ubuntu-latest", 0, [shard_tests.junit_key(nodeids[0])])
    assert shard_tests.main(
        ["check", "--nodeids", str(nodeids_path), "--junit-root", str(tmp_path / "junit"), "--count", "1"]) == 0
    assert "every collected test ran exactly once (1 testcases)" in capsys.readouterr().out

    _junit_folder(tmp_path / "junit", "windows-latest", 0, [])
    code = shard_tests.main(
        ["check", "--nodeids", str(nodeids_path), "--junit-root", str(tmp_path / "junit"), "--count", "1"])
    assert code == 1
    assert "windows-latest: 2 problem(s)" in capsys.readouterr().out


def test_main_check_exits_2_when_there_is_nothing_to_check(tmp_path, capsys):
    nodeids_path = _write_nodeids(tmp_path / "nodeids.txt", _nodeids(["a.py"], per_file=1))
    code = shard_tests.main(
        ["check", "--nodeids", str(nodeids_path), "--junit-root", str(tmp_path / "absent")])
    assert code == 2
    assert "does not exist" in capsys.readouterr().out


def test_main_check_names_the_nodeids_it_could_not_read(tmp_path, capsys):
    code = shard_tests.main(
        ["check", "--nodeids", str(tmp_path / "absent.txt"), "--junit-root", str(tmp_path)])
    assert code == 2
    assert "cannot read the collected nodeids" in capsys.readouterr().out


def test_an_end_to_end_split_of_real_files_ran_every_test_once(tmp_path):
    """Collect a small real suite, run its two shards with pytest's own JUnit writer, and check."""
    tests = tmp_path / "tests"
    tests.mkdir()
    for name, count in (("test_alpha.py", 2), ("test_beta.py", 3), ("test_gamma.py", 1)):
        body = "".join(f"def test_{n}():\n    assert True\n" for n in range(count))
        (tests / name).write_text(body, encoding="utf-8")
    nodeids = shard_tests.collect(tmp_path / "work" / "nodeids.txt", root=tmp_path)
    assert len(nodeids) == 6
    for index in range(2):
        files = shard_tests.shard_files(nodeids, index, 2)
        junit = tmp_path / "work" / "junit" / f"junit-ubuntu-latest-shard-{index}" / "junit.xml"
        junit.parent.mkdir(parents=True)
        subprocess.run(
            [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", f"--junitxml={junit}", *files],
            cwd=tmp_path, check=True, capture_output=True, timeout=300)
    assert shard_tests.main(
        ["check", "--nodeids", str(tmp_path / "work" / "nodeids.txt"),
         "--junit-root", str(tmp_path / "work" / "junit"), "--count", "2"]) == 0
    per_shard = collections.Counter()
    for index in range(2):
        per_shard[index] = len(shard_tests.read_testcases(
            tmp_path / "work" / "junit" / f"junit-ubuntu-latest-shard-{index}" / "junit.xml"))
    assert sum(per_shard.values()) == 6


# ── a module skipped as a whole on one operating system ──────────────────────────────────────────

def _write_skipped_module_junit(path, module):
    """The JUnit a module-level skip writes: one testcase with no classname and a skipped child."""
    path.write_text(
        f'<testsuites><testsuite><testcase name="{module}">'
        '<skipped message="needs fcntl"/></testcase></testsuite></testsuites>',
        encoding="utf-8")
    return path


def test_read_module_skips_reads_only_skipped_records_without_a_classname(tmp_path):
    path = tmp_path / "junit.xml"
    path.write_text(
        '<testsuites><testsuite>'
        '<testcase name="tests.test_gone"><skipped message="no fcntl"/></testcase>'
        '<testcase classname="tests.test_ran" name="test_b"/>'
        '<testcase name="tests.test_broke"/>'
        '<testcase classname="tests.test_skip_inside" name="test_c"><skipped/></testcase>'
        '</testsuite></testsuites>',
        encoding="utf-8")
    assert shard_tests.read_module_skips(path) == {"tests.test_gone"}


def test_read_module_skips_refuses_a_missing_file(tmp_path):
    with pytest.raises(shard_tests.CheckError, match="cannot read the JUnit XML"):
        shard_tests.read_module_skips(tmp_path / "absent.xml")


def test_compare_counts_a_whole_module_skip_as_its_collected_tests():
    nodeids = _nodeids(["a.py", "b.py"], per_file=2)
    actual = [("", "tests.a")] + [shard_tests.junit_key(n) for n in nodeids if "b.py" in n]
    assert shard_tests.compare(nodeids, actual, frozenset({"tests.a"})) == []


def test_compare_still_reports_a_module_that_was_not_collected_at_all():
    """A skip record for a module that collection never found is a test nobody collected."""
    nodeids = _nodeids(["a.py"], per_file=1)
    actual = [shard_tests.junit_key(nodeids[0]), ("", "tests.ghost")]
    problems = shard_tests.compare(nodeids, actual, frozenset({"tests.ghost"}))
    assert "unexpected: ::tests.ghost was run but collection did not find it" in problems
    assert "the shards ran 2 tests but collection found 1" in problems


def test_compare_still_reports_a_collected_module_with_no_record(tmp_path):
    """A module that was collected and ran nowhere, with no skip record, is still missing."""
    nodeids = _nodeids(["a.py", "b.py"], per_file=1)
    actual = [shard_tests.junit_key(nodeids[0])]
    problems = shard_tests.compare(nodeids, actual, frozenset({"tests.other"}))
    assert any(p.startswith("missing: tests.b::test_0") for p in problems)


def test_check_accepts_a_module_skipped_on_one_system_and_still_reports_a_missing_shard(tmp_path):
    nodeids = _nodeids(["a.py", "b.py"], per_file=2)
    nodeids_path = _write_nodeids(tmp_path / "nodeids.txt", nodeids)
    folder = tmp_path / "junit" / "junit-windows-latest-shard-0"
    folder.mkdir(parents=True)
    _write_skipped_module_junit(folder / "junit.xml", "tests.a")
    cases = [shard_tests.junit_key(n) for n in nodeids if "b.py" in n]
    _junit_folder(tmp_path / "junit", "windows-latest", 0, cases, name="b.xml")
    problems, _ = shard_tests.check(nodeids_path, tmp_path / "junit", count=2)["windows-latest"]
    assert problems == ["missing shard(s) [1], so their tests did not run"]


def test_check_reports_a_module_skip_for_a_file_that_does_not_exist(tmp_path):
    nodeids_path = _write_nodeids(tmp_path / "nodeids.txt", _nodeids(["a.py"], per_file=1))
    folder = tmp_path / "junit" / "junit-windows-latest-shard-0"
    folder.mkdir(parents=True)
    _write_skipped_module_junit(folder / "junit.xml", "tests.vanished")
    problems, _ = shard_tests.check(nodeids_path, tmp_path / "junit", count=1)["windows-latest"]
    assert "unexpected: ::tests.vanished was run but collection did not find it" in problems
    assert "missing: tests.a::test_0 was collected but no shard ran it" in problems


# ── the workflow ──────────────────────────────────────────────────────────────────────────


def _workflow_jobs():
    yaml = pytest.importorskip("yaml")
    path = ROOT / ".github" / "workflows" / "full-suite.yml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"]


def test_the_workflow_runs_every_shard_on_all_three_systems_and_checks_them_all():
    jobs = _workflow_jobs()
    shard_jobs = {name: job for name, job in jobs.items() if name.startswith("shard")}
    cells = [(os_, shard) for job in shard_jobs.values()
             for os_ in job["strategy"]["matrix"]["os"] for shard in job["strategy"]["matrix"]["shard"]]
    assert sorted(cells) == sorted((os_, shard) for os_ in ("ubuntu-latest", "windows-latest", "macos-latest")
                                   for shard in range(8))
    assert set(jobs["check"]["needs"]) == {"collect", *shard_jobs}
    assert all(job["needs"] == "collect" for job in shard_jobs.values())


def test_macos_shards_are_held_below_the_runner_limit():
    assert _workflow_jobs()["shard-macos"]["strategy"]["max-parallel"] <= 3


def test_a_private_copy_of_the_workflow_runs_nothing():
    jobs = _workflow_jobs()
    assert jobs["collect"]["if"] == "${{ !github.event.repository.private }}"
    assert "needs.collect.result == 'success'" in jobs["check"]["if"]
