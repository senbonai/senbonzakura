#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Split the test suite into shards that run as separate CI jobs, and prove the split lost nothing.

WHY THIS EXISTS

The full suite takes about sixteen minutes on one runner, and the full-suite workflow runs it on
three operating systems in eight shards each. A hand-written list of paths would have to be kept in
step with every test file anybody adds, and a file missing from the list would simply never run.
This script takes the split from pytest's own collection, so a new file lands in a shard without
anyone editing anything.

THE SPLIT IS BY FILE, NOT BY TEST

The shard of a file is decided by its position in the sorted list of files: shard `i` takes every
`count`-th file starting at `i`. The sort makes the answer a pure function of the file names, so
every runner computes the same split. A file never straddles two shards, so a module-scoped fixture
is built once in a shard exactly as it is built once in a full run.

THE PROOF THAT NOTHING WAS LOST

Collection on Linux is the reference. `check` reads the JUnit XML from every shard on every operating
system and compares each run, as a multiset, with the nodeids collection produced. A test that no shard
ran is reported as missing. A test reported twice is reported as duplicated, and a test nobody
collected is reported as unexpected. The total is compared as well, so a count that is right by
coincidence does not pass.

COMMANDS

  collect  run `pytest --collect-only`, write the nodeids, one per line
  shard    print the test files that one shard runs
  run      run the test files of one shard, writing JUnit XML
  check    compare the JUnit XML of every operating system with the collected nodeids

EXIT CODES
  0  everything checked is fine
  1  a shard's tests failed, or `check` found a missing, duplicated or unexpected test
  2  the input is broken: collection failed, an argument is wrong, or a file cannot be read
"""
import argparse
import collections
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

#: The number of shards per operating system. Changing it changes the workflow's matrix too, and
#: `check` refuses a set of artefacts that does not hold exactly this many shards.
SHARD_COUNT = 8

#: Seconds before a pytest run is treated as hung. Every wait in CI has a bound; these are generous
#: because a shard runs about two minutes on a fast runner and a slow one is still a finding.
COLLECT_TIMEOUT = 900
SHARD_TIMEOUT = 3600

#: pytest's final collection line, with the selected count on the left. `6626/6641 tests collected
#: (15 deselected)` is the selected suite, which is the one a shard runs, so the left-hand figure is
#: the one compared against, never the total.
COLLECTED = re.compile(r"^(?P<selected>\d+)(?:/\d+)? tests? collected", re.MULTILINE)

#: A nodeid line from `pytest --collect-only -q`: a path with no spaces, then `::`, then the test.
NODEID = re.compile(r"^\S+\.py::\S.*$", re.MULTILINE)

#: The artefact folder a shard uploads, named by operating system and shard index.
JUNIT_FOLDER = re.compile(r"^junit-(?P<slug>.+)-shard-(?P<index>\d+)$")


class ShardError(Exception):
    """The request is wrong: a bad shard index, an empty shard, or an unreadable input."""


class CollectError(Exception):
    """pytest could not list the tests, or listed them in a form that does not add up."""


class CheckError(Exception):
    """The artefacts for the check are missing or unreadable, so there is nothing to compare."""


def parse_collection(stdout, log_path):
    """Return the nodeids in a `pytest --collect-only -q` run, refusing output that does not add up.

    The summary line states how many tests were selected. If the nodeids listed disagree with it, or
    one nodeid is listed twice, something in collection is wrong and no shard can be trusted to cover
    the suite, so it is refused here rather than passed on.
    """
    summary = COLLECTED.search(stdout)
    if summary is None:
        raise CollectError(f"pytest printed no collection summary line; the output is in {log_path}")
    nodeids = NODEID.findall(stdout)
    selected = int(summary.group("selected"))
    if len(nodeids) != selected:
        raise CollectError(
            f"pytest reported {selected} selected tests but listed {len(nodeids)} nodeids; "
            f"the output is in {log_path}")
    repeated = [nodeid for nodeid, times in collections.Counter(nodeids).items() if times > 1]
    if repeated:
        raise CollectError(
            f"{len(repeated)} nodeid(s) were collected more than once, the first is {repeated[0]}; "
            f"the output is in {log_path}")
    return nodeids


def collect(out, root=None):
    """Run pytest's collection over the tests folder and write the nodeids to `out`.

    The run uses the project's own pytest options, so a marker that deselects a test in CI deselects
    it here too. Collection is the same on every operating system, so the list is taken once, on Linux.
    """
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    log_path = out.with_name(out.name + ".log")
    command = [sys.executable, "-m", "pytest", "--collect-only", "-q", "--no-cov", "-n", "0", "tests"]
    try:
        completed = subprocess.run(
            command, cwd=root, capture_output=True, text=True, timeout=COLLECT_TIMEOUT, check=False)
    except subprocess.TimeoutExpired as error:
        log_path.write_text(f"collection did not finish in {COLLECT_TIMEOUT} seconds\n", encoding="utf-8")
        raise CollectError(f"pytest collection timed out; the log is in {log_path}") from error
    log_path.write_text(completed.stdout + completed.stderr, encoding="utf-8")
    if completed.returncode != 0:
        raise CollectError(
            f"pytest --collect-only exited with {completed.returncode}; the output is in {log_path}")
    nodeids = parse_collection(completed.stdout, log_path)
    out.write_text("".join(f"{nodeid}\n" for nodeid in nodeids), encoding="utf-8")
    return nodeids


def read_nodeids(path):
    """Read the nodeids file `collect` wrote. A missing or empty file is refused, never read as no tests."""
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise ShardError(f"cannot read the collected nodeids from {path}: {error}") from error
    nodeids = [line.strip() for line in lines if line.strip()]
    if not nodeids:
        raise ShardError(f"the collected nodeids in {path} are empty, so there is nothing to shard")
    return nodeids


def nodeid_file(nodeid):
    """The file a nodeid belongs to: everything before the first `::`."""
    return nodeid.split("::", 1)[0]


def shard_files(nodeids, index, count=SHARD_COUNT):
    """The test files shard `index` of `count` runs.

    Every file is in exactly one shard. The files are sorted first, so the split depends only on the
    names, and shard `i` takes the files at positions `i`, `i + count`, `i + 2 * count` and so on.
    """
    if count < 1:
        raise ShardError(f"the shard count must be at least 1, not {count}")
    if not 0 <= index < count:
        raise ShardError(f"shard index {index} is outside 0 to {count - 1}")
    files = sorted({nodeid_file(nodeid) for nodeid in nodeids})
    chosen = files[index::count]
    if not chosen:
        raise ShardError(f"shard {index} of {count} has no test files, because there are only {len(files)}")
    return chosen


def junit_key(nodeid):
    """The (classname, name) pair pytest writes into JUnit XML for a nodeid.

    pytest splits the path at its first `[`, so a parameter that contains `::` or a dot stays whole,
    and the path becomes a dotted module name with the `.py` dropped. Matching that exactly is what
    lets `check` compare the two without guessing.
    """
    head, bracket, params = nodeid.partition("[")
    names = [name for name in head.split("::") if name != "()"]
    names[0] = names[0].replace("/", ".")
    names[0] = names[0].removesuffix(".py")
    names[-1] += bracket + params
    return ".".join(names[:-1]), names[-1]


def _testcase_elements(path):
    """The testcase elements of one JUnit XML file, read from the file pytest wrote for this run."""
    try:
        # The file is what pytest wrote for this same run, not input from anyone else.
        root = ET.parse(path).getroot()  # noqa: S314
    except (OSError, ET.ParseError) as error:
        raise CheckError(f"cannot read the JUnit XML in {path}: {error}") from error
    return list(root.iter("testcase"))


def read_testcases(path):
    """The (classname, name) of every testcase in one JUnit XML file."""
    return [(case.get("classname", ""), case.get("name", "")) for case in _testcase_elements(path)]


def read_module_skips(path):
    """The names of the modules that were skipped as a whole in one JUnit XML file.

    pytest writes a module skipped at import (`pytest.importorskip`, or `allow_module_level`) as one
    testcase with no classname, named for the module, and a `skipped` child. That one record stands
    for every test the module holds, so the check needs to know which records are whole-module skips.
    """
    return {case.get("name", "") for case in _testcase_elements(path)
            if case.get("classname", "") == "" and case.find("skipped") is not None}


def compare(expected_nodeids, actual_keys, module_skips=frozenset()):
    """Problems with a set of JUnit testcases against the collected nodeids. An empty list means
    every collected test ran exactly once, and nothing else ran.

    A module named in `module_skips` whose tests were collected is covered by its one skip record:
    the tests it holds count as run, and the record counts as the one run that stands for them. A
    module that was not collected gets no such cover, so its record is reported as unexpected, and a
    module with no record at all is still reported as missing.
    """
    want = collections.Counter(junit_key(nodeid) for nodeid in expected_nodeids)
    got = collections.Counter(actual_keys)
    covered_tests = 0
    records_used = 0
    for module in sorted(module_skips):
        if got[("", module)] == 0:
            continue
        covered = [key for key in want if key[0] == module]
        if not covered:
            continue
        for key in covered:
            covered_tests += want.pop(key)
        got[("", module)] -= 1
        records_used += 1
    reported = len(actual_keys) - records_used + covered_tests
    problems = []
    if reported != len(expected_nodeids):
        problems.append(f"the shards ran {reported} tests but collection found {len(expected_nodeids)}")
    problems.extend(f"missing: {key[0]}::{key[1]} was collected but no shard ran it"
                    for key in sorted((want - got).elements()))
    problems.extend(f"duplicated: {key[0]}::{key[1]} was run {got[key]} times"
                    for key in sorted(key for key, times in got.items() if times > 1))
    problems.extend(f"unexpected: {key[0]}::{key[1]} was run but collection did not find it"
                    for key in sorted((got - want).elements()))
    return problems


def find_shard_folders(junit_root):
    """Map each operating system to the shard indexes present under `junit_root`.

    Folders that do not match the artefact naming are ignored, so an unrelated download beside them
    cannot be mistaken for a shard. Each shard's XML files are returned as a list of paths.
    """
    root = Path(junit_root)
    if not root.is_dir():
        raise CheckError(f"the JUnit folder {root} does not exist, so no shard reported anything")
    found = collections.defaultdict(dict)
    for folder in sorted(root.iterdir()):
        match = JUNIT_FOLDER.match(folder.name)
        if match is None or not folder.is_dir():
            continue
        found[match.group("slug")][int(match.group("index"))] = sorted(folder.rglob("*.xml"))
    if not found:
        raise CheckError(f"no shard folders named junit-<os>-shard-<n> were found under {root}")
    return found


def check(nodeids_path, junit_root, count=SHARD_COUNT):
    """Compare every operating system's shards with the collected nodeids. Returns the problems found,
    keyed by operating system, and the number of tests each operating system's shards reported.
    """
    expected = read_nodeids(nodeids_path)
    report = {}
    for slug, shards in sorted(find_shard_folders(junit_root).items()):
        problems = []
        absent = [index for index in range(count) if index not in shards]
        if absent:
            problems.append(f"missing shard(s) {absent}, so their tests did not run")
        actual = []
        module_skips = set()
        for index in sorted(shards):
            if not shards[index]:
                problems.append(f"shard {index} uploaded no XML file")
            for path in shards[index]:
                actual.extend(read_testcases(path))
                module_skips |= read_module_skips(path)
        problems.extend(compare(expected, actual, frozenset(module_skips)))
        report[slug] = (problems, len(actual))
    return report


def run_shard(nodeids_path, index, junit_path, count=SHARD_COUNT):
    """Run the test files of one shard with pytest, writing JUnit XML to `junit_path`. Returns pytest's
    exit code. The shard's file list is printed first, so a failed run says which files it ran.
    """
    files = shard_files(read_nodeids(nodeids_path), index, count)
    print(f"shard {index} of {count} runs {len(files)} test files:")
    for path in files:
        print(f"  {path}")
    Path(junit_path).parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, "-m", "pytest", "--no-cov", "-n", "2", "--allow-missing-model-cache",
        f"--junitxml={junit_path}", *files,
    ]
    try:
        completed = subprocess.run(command, timeout=SHARD_TIMEOUT, check=False)
    except subprocess.TimeoutExpired:
        print(f"shard {index} did not finish in {SHARD_TIMEOUT} seconds, so it counts as failed")
        return 1
    return completed.returncode


def build_parser():
    parser = argparse.ArgumentParser(description="Shard the test suite and check that every test ran once.")
    commands = parser.add_subparsers(dest="command", required=True)

    listing = commands.add_parser("collect", help="write the collected nodeids")
    listing.add_argument("--out", required=True, type=Path)
    listing.add_argument("--root", type=Path, default=None, help="the repository folder to collect in")

    for name, help_text in (("shard", "print the files of one shard"), ("run", "run one shard")):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--nodeids", required=True, type=Path)
        sub.add_argument("--index", required=True, type=int)
        sub.add_argument("--count", type=int, default=SHARD_COUNT)
        if name == "run":
            sub.add_argument("--junit", required=True, type=Path)

    verdict = commands.add_parser("check", help="check every shard ran every test exactly once")
    verdict.add_argument("--nodeids", required=True, type=Path)
    verdict.add_argument("--junit-root", required=True, type=Path)
    verdict.add_argument("--count", type=int, default=SHARD_COUNT)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.command == "collect":
            nodeids = collect(args.out, root=args.root)
            print(f"collected {len(nodeids)} tests into {args.out}")
            return 0
        if args.command == "shard":
            for path in shard_files(read_nodeids(args.nodeids), args.index, args.count):
                print(path)
            return 0
        if args.command == "run":
            return run_shard(args.nodeids, args.index, args.junit, args.count)
        report = check(args.nodeids, args.junit_root, args.count)
    except (ShardError, CollectError, CheckError) as error:
        print(f"shard_tests: {error}")
        return 2
    failed = False
    for slug, (problems, reported) in report.items():
        if problems:
            failed = True
            print(f"{slug}: {len(problems)} problem(s) after {reported} testcases")
            for problem in problems:
                print(f"  {problem}")
        else:
            print(f"{slug}: every collected test ran exactly once ({reported} testcases)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
