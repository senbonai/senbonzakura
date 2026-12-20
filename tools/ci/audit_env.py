#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Audit an already-installed environment for known advisories, and refuse to look clean.

WHY THIS AUDITS THE ENVIRONMENT RATHER THAN A REQUIREMENTS FILE

The plan this comes from said "pip-audit against each of the three resolved environments", and
the obvious reading, a job that reconstructs each environment from its constraints file, does
not work. Measured 2026-10-01, all three ways:

    constraints/ci.txt      pins a `+cpu` torch (2.13.0 at the 2026-10-01 measurement, 2.15.0 now),
                            a local version segment that exists on the PyTorch CPU index and not on
                            PyPI, so the resolve fails outright.
    constraints/floors.txt  pins `pyarrow==14`, which has no cp314 wheel, so on a 3.14 runner pip
                            tries to build it from source and fails. It resolves on 3.10, which
                            is the interpreter the floor job already uses.
    the floating set        `pip install --dry-run` over `.[dev]` did not finish in five minutes.

Each failure is specific to the environment, and each environment ALREADY EXISTS, correctly
built, in the job that builds it. So this runs as a step inside those jobs and audits what was
installed, which costs nothing extra and is a stronger claim: it audits the environment rather
than a reconstruction of it that might differ.

WHY THE PACKAGE COUNT IS ASSERTED, WHICH IS THE PART THAT MATTERS

Measured 2026-10-01 on the development machine: `pip list` reported 206 installed packages,
`pip-audit --strict` audited 28 of them and printed "No known vulnerabilities found" with exit
status 0. The 28 were one `site-packages` tree and the 178 it skipped were another. **`--strict`
did not catch it**: that flag fails the audit when dependency COLLECTION fails, not when
collection quietly returns a subset.

So an audit that covered 14% of the environment and an audit that covered all of it both exit 0
with the same sentence. That is this project's recurring defect, and the count floor below is
the same assertion the lockfile job makes with `-eq 12` and the workflow lint makes with its file
count. A gate whose exit status cannot distinguish "clean" from "barely looked" is decoration.

THE THREE OUTCOMES, because two is how a check becomes decoration

    PASS         the advisory service answered, the expected surface was covered, nothing found
                 (or only entries the allowlist names, and the count of those is PRINTED).
    FAIL         advisories were found, or the covered surface was smaller than required, or
                 dependency collection failed under --strict.
    DID NOT RUN  the advisory service was unreachable. Loud, and NOT red by default, because a
                 gate that goes red on the network teaches people to re-run until it is green.
                 `--required` makes it red, for the day something other than a person reads the
                 conclusion: a required status check cannot tell green-and-did-not-look from
                 green-and-looked, so from that day the third outcome has to borrow failure
                 rather than success.

The caller probes reachability before invoking this, so by the time this runs the network is
known good and no failure here has to be guessed at from an error string.
"""

import argparse
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
from dataclasses import dataclass
from typing import NoReturn

try:
    import tomllib
except ModuleNotFoundError:   # Python 3.10, where `tomllib` is not yet in the standard library.
    # THE THIRD SPELLING OF THE SAME DEFECT, and `probe.py` predicted it in its own words: "a guard
    # that covers one spelling of a defect reports clean on the others." `tests/tomlread.py` was
    # written to fix it, `probe.py` then hit it again one file over, and this file still imported
    # the 3.11 name directly. `requires-python` is ">=3.10", CI runs a 3.10 job, and on that job
    # every dependency-advisory step died here before pip-audit was ever read, which the gate
    # correctly refused to report as clean.
    #
    # `tomli` is the same parser under its pre-adoption name. It is present here because the CI
    # step installs pip-audit, which depends on it below 3.11, and because the `dev` extra declares
    # it for that interpreter alone.
    import tomli as tomllib

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent


ACCEPTED_FIELDS = ("id", "package", "assessed_version", "reason", "mitigation", "revisit")


@dataclass(frozen=True)
class Accepted:
    """One advisory accepted for one exact version of one package.

    The version is part of the key because an acceptance is an assessment of one release. The
    same id against another release is a new question, so it is not silenced by this entry.
    """

    id: str
    package: str
    assessed_version: str
    reason: str
    mitigation: str
    revisit: str


def _refuse(message: str) -> NoReturn:
    sys.exit(f"::error::{message}")


def parse_accepted(entries: list, audit_ignore: list) -> list[Accepted]:
    """Validate the accepted_advisories table, refusing anything that would accept risk silently.

    Entries without a `reason` are refused rather than migrated. A reason written by a script
    would be an assessment nobody made, which is the thing this table exists to prevent. Expiry
    dates are refused because a date passes whether or not the advisory changed; the condition for
    looking again belongs in `revisit`.
    """
    parsed: list[Accepted] = []
    seen: set[tuple[str, str, str]] = set()
    for position, raw in enumerate(entries, start=1):
        if not isinstance(raw, dict):
            _refuse(f"accepted_advisories entry {position} is not a table. Each entry needs "
                    f"{', '.join(ACCEPTED_FIELDS)}.")
        name = str(raw.get("id", f"entry {position}"))
        expiry = sorted(str(key) for key in raw if "expir" in str(key).lower())
        if expiry:
            _refuse(f"{name} has {', '.join(expiry)}, but accepted advisories do not expire by date. "
                    f"Remove that field and say in `revisit` what should make someone look again.")
        if "reason" not in raw:
            _refuse(f"{name} has no `reason`. Entries written before the reason field existed are "
                    f"not migrated automatically, because a reason written by a script would be an "
                    f"assessment nobody made. Add a `reason` saying why this risk is accepted.")
        unknown = sorted(str(key) for key in raw if key not in ACCEPTED_FIELDS)
        if unknown:
            _refuse(f"{name} has unknown field(s) {', '.join(unknown)}. The fields are "
                    f"{', '.join(ACCEPTED_FIELDS)}.")
        blank = [field for field in ACCEPTED_FIELDS
                 if not isinstance(raw.get(field), str) or not raw[field].strip()]
        if blank:
            _refuse(f"{name} has no usable value for {', '.join(blank)}. Each needs a non-empty "
                    f"string.")
        entry = Accepted(
            id=raw["id"].strip(),
            package=_canonical(raw["package"]),
            assessed_version=raw["assessed_version"].strip(),
            reason=raw["reason"].strip(),
            mitigation=raw["mitigation"].strip(),
            revisit=raw["revisit"].strip(),
        )
        key = (entry.id, entry.package, entry.assessed_version)
        if key in seen:
            _refuse(f"{entry.id} for {entry.package} {entry.assessed_version} is recorded twice in "
                    f"accepted_advisories. One assessment per advisory and version.")
        seen.add(key)
        parsed.append(entry)

    # Every ignored id must carry its assessment. An id in `audit_ignore` with no entry beside it
    # is an accepted risk nobody wrote down, which is the shape that becomes permanent.
    undocumented = sorted(set(audit_ignore) - {entry.id for entry in parsed})
    if undocumented:
        _refuse(
            f"{', '.join(undocumented)} appear in [tool.invariant] audit_ignore with no matching "
            f"entry in [tool.senbonzakura.security] accepted_advisories. An ignored advisory with "
            f"no written assessment is a hole nobody is forced to revisit."
        )
    return parsed


def accepted_advisories() -> list[Accepted]:
    """The one allowlist, read from pyproject so CI and the pre-push gate cannot disagree.

    `[tool.senbonzakura.security] accepted_advisories` is the assessment, one entry per advisory
    and version. `[tool.invariant] audit_ignore` is the id-only list the pre-push gate reads; it is
    checked here to carry an assessment, but this script never passes it to pip-audit, because an
    id-only silence covers every version of the package.
    """
    data = tomllib.loads((ROOT / "pyproject.toml").read_bytes().decode("utf-8"))
    ignore = list(data.get("tool", {}).get("invariant", {}).get("audit_ignore", []))
    entries = (data.get("tool", {}).get("senbonzakura", {})
               .get("security", {}).get("accepted_advisories", []))
    return parse_accepted(entries, ignore)


@dataclass(frozen=True)
class Verdict:
    """Every finding, sorted by whether an assessment covers the exact installed version."""

    accepted: list
    needs_reassessment: list
    unaccepted: list


def evaluate(deps: list[dict], accepted: list[Accepted]) -> Verdict:
    """Match each finding to an assessment of the same package at the same installed version.

    An id alone accepts nothing. A finding whose id and package are assessed only at another
    version goes to `needs_reassessment`, which fails the gate exactly as an unaccepted finding
    does. The alias list is consulted so a GHSA spelling matches a PYSEC assessment.
    """
    verdict = Verdict(accepted=[], needs_reassessment=[], unaccepted=[])
    for dep in deps:
        package = _canonical(dep["name"])
        if "version" not in dep:
            # pip-audit reports a package it could not look up (an editable install, or one not
            # on PyPI) as `{"name", "skip_reason"}` with no version and no vulns. `main` reads the
            # skips back and refuses any that is not declared, so nothing is lost by passing over
            # it here. An entry with neither a version nor a reason is a report shape this script
            # does not understand, and that must stop rather than read as clean.
            if not dep.get("skip_reason"):
                raise ValueError(
                    f"pip-audit listed {dep['name']!r} with no version and no skip_reason, so the "
                    f"gate cannot tell what was checked. Run pip-audit by hand with --format json "
                    f"and look at that entry; the tool's report format may have changed.")
            continue
        version = dep["version"]
        for vuln in dep.get("vulns", []):
            ids = {vuln["id"], *(vuln.get("aliases") or [])}
            same = [entry for entry in accepted if entry.package == package and entry.id in ids]
            exact = [entry for entry in same if entry.assessed_version == version]
            row = (dep["name"], version, vuln)
            if exact:
                verdict.accepted.append((row, exact[0]))
            elif same:
                verdict.needs_reassessment.append((row, same))
            else:
                verdict.unaccepted.append(row)
    return verdict


def declared_unauditable() -> dict[str, dict]:
    """Packages the advisory service cannot match, each with a written reason.

    This is the half of `--strict` worth keeping. pip-audit marks a dependency it could not look
    up with a `skip_reason` and, under `--strict`, turns that into a hard error with no JSON at
    all, which reports nothing about the rest of the environment either. So the strictness lives
    here instead: every skip is read back, and a skip that is not declared below is refused by
    name.

    Keyed by the canonical package name, lowercased with underscores folded to hyphens, because a
    distribution is named either way in the wild and the two must not be a different entry.
    """
    data = tomllib.loads((ROOT / "pyproject.toml").read_bytes().decode("utf-8"))
    entries = (data.get("tool", {}).get("senbonzakura", {})
               .get("security", {}).get("unauditable_packages", []))
    return {_canonical(entry["package"]): entry for entry in entries}


def _canonical(name: str) -> str:
    return name.strip().lower().replace("_", "-")


def service_reachable(timeout: float = 20.0) -> bool:
    """Probe the advisory service before auditing, so no failure after this has to be guessed at.

    This is the pattern the lockfile job established and the reason it matters here: without a
    probe, telling "the index is down" from "the audit found something" means matching strings in
    pip-audit's stderr, and a gate whose verdict depends on an error message's wording breaks
    silently when the wording changes. Probing first makes every later failure a real one.

    It probes pypi.org because that is pip-audit's default vulnerability service. Switching the
    service with `-s osv` would need this endpoint changed to match, which is why the two are not
    separated.
    """
    import urllib.error
    import urllib.request

    try:
        with urllib.request.urlopen("https://pypi.org/simple/", timeout=timeout) as response:
            return 200 <= response.status < 400
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--label", required=True,
                    help="which resolved environment this is, for the report")
    ap.add_argument("--min-packages", type=int, required=True,
                    help="the floor on packages audited. A subset audit must not read as clean.")
    ap.add_argument("--report", action="store_true",
                    help="report without failing. The scheduled run uses this; the push path "
                         "never does, because an advisory published overnight should not turn a "
                         "green main red at 03:00 with nobody to act.")
    ap.add_argument("--skip-probe", action="store_true",
                    help="for testing this script's own guards offline")
    # A VALUE RATHER THAN A STORE-TRUE FLAG, and the reason is the shell rather than Python. The
    # workflow holds the decision in one env variable, and a bare flag would have to be spliced
    # in unquoted (`$AUDIT_REQUIRED`) so that an empty value disappears, which is the expansion
    # shellcheck refuses and actionlint reports. Taking `true` or `false` lets the call site
    # always quote it, and an unset variable then arrives as an empty string that argparse
    # refuses by name instead of silently selecting the permissive branch.
    ap.add_argument("--required", choices=("true", "false"), default="false",
                    help="'true' makes an unreachable advisory service FAIL rather than report "
                         "green. Flip it on the day required status checks land, because a "
                         "branch rule reads a green conclusion as 'verified' and cannot see the "
                         "annotation saying nothing was checked.")
    args = ap.parse_args(argv)
    required = args.required == "true"

    # DID NOT RUN, and deliberately not red. An unreachable advisory service is a network result,
    # and a gate that goes red on the network teaches people to re-run until it is green, which
    # is how red stops meaning anything. It is loud instead, and it says plainly that nothing was
    # checked rather than letting a green tick imply it was.
    if not args.skip_probe and not service_reachable():
        # The SENTENCE is identical either way and only the annotation level and the exit status
        # change, so a reader comparing two runs is never left wondering whether the wording
        # shifted or the finding did.
        sentence = (f"DID NOT RUN: pypi.org is unreachable, so '{args.label}' was NOT audited "
                    f"for advisories. This is a network result, not a pass.")
        level = "error" if required else "warning"
        print(f"::{level}::{sentence}")
        summary = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary:
            consequence = (
                "This **fails** the job, because --required is on and a branch rule would "
                "otherwise read the green tick as a verification that did not happen.\n"
                if required else
                "This job is **green and audited nothing**. Read the annotation rather than "
                "the tick.\n"
            )
            with open(summary, "a", encoding="utf-8") as handle:
                handle.write(
                    f"### Dependency audit DID NOT RUN: {args.label}\n"
                    f"`pypi.org` was unreachable, so no advisory check happened for this "
                    f"environment in this run.\n"
                    f"{consequence}"
                )
        return 1 if required else 0

    accepted = accepted_advisories()

    # The console script first, the module second. pip-audit installs as both and which one is
    # importable depends on how it was installed: a `pip install --user` puts the script on PATH
    # while leaving the module off a system interpreter's sys.path, which is the case on the
    # development machine. A missing tool is a loud failure naming it, never a silent green.
    import shutil
    executable = shutil.which("pip-audit")
    if executable:
        cmd = [executable]
    elif importlib.util.find_spec("pip_audit") is not None:
        cmd = [sys.executable, "-m", "pip_audit"]
    else:
        print(
            "::error::DID NOT RUN: pip-audit is neither on PATH nor importable, so no advisory "
            "check happened for this environment. Install it in the job before this step. An "
            "absent scanner must never be reported as a clean scan."
        )
        return 1
    # NO `--strict`, and the reason is in `[tool.senbonzakura.security] unauditable_packages`.
    # It made a package pip-audit could not look up into a hard error printing no JSON, so one
    # unmatchable package (the CPU torch build, whose `+cpu` local version is not on PyPI) meant
    # nothing was reported about the other sixty. The skip check below is the same strictness
    # applied where it can name which package it is talking about.
    # NO `--ignore-vuln`, and the reason is the version. pip-audit drops an id for every release of
    # its package, so an assessment made at 1.14.0 would silence the same advisory at 1.16.0.
    # Acceptance is decided below, per installed version, where the version is in hand.
    cmd += ["--format", "json", "--progress-spinner", "off"]

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)

    # pip-audit writes JSON to stdout and its diagnostics to stderr. An unparseable stdout means
    # the tool itself failed, which is DID NOT RUN and never a pass, whatever the exit status
    # was. This is the defect that bit me measuring actionlint: a wrong flag made it exit 2
    # printing usage, and a naive parse read that as zero findings and therefore as clean.
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError:
        print(proc.stderr.strip()[-2000:], file=sys.stderr)
        print(
            f"::error::DID NOT RUN: pip-audit produced no parseable JSON for '{args.label}' "
            f"(exit {proc.returncode}). The tool failed rather than finding the environment "
            f"clean, and an unparseable result must never read as a pass."
        )
        return 1

    deps = payload.get("dependencies", [])
    verdict = evaluate(deps, accepted)

    # THE SKIP CHECK, which is what `--strict` used to do and does it by name instead.
    #
    # A dependency pip-audit could not look up carries a `skip_reason` and NO vulns, so it would
    # otherwise sail through as clean. Refusing an undeclared skip is the whole point: an
    # unauditable package reported as audited is the shape this file exists to prevent.
    allowed = declared_unauditable()
    skipped = [d for d in deps if d.get("skip_reason")]
    undeclared = [d for d in skipped if _canonical(d["name"]) not in allowed]
    if undeclared:
        for d in undeclared:
            print(f"  {d['name']}: {d['skip_reason']}")
        print(
            f"::error::{len(undeclared)} package(s) in '{args.label}' could not be audited and are "
            f"not declared: {', '.join(sorted(d['name'] for d in undeclared))}. An unauditable "
            f"package counted as clean is a hole with nothing to find it. Either install it from "
            f"an index the advisory service knows, or record it in [tool.senbonzakura.security] "
            f"unauditable_packages with a reason and a condition for revisiting."
        )
        return 1

    print(f"environment: {args.label}")
    print(f"packages audited: {len(deps)} (floor {args.min_packages})")
    # Named rather than swallowed, so "audited" and "audited except these" read differently.
    if skipped:
        print(f"packages the advisory service cannot match: {len(skipped)}")
        for d in skipped:
            entry = allowed[_canonical(d["name"])]
            print(f"  {d['name']}  not advisory-scanned by this gate")
            print(f"      reason:  {entry['reason']}")
            print(f"      revisit: {entry['revisit']}")
    # The accepted count is printed rather than swallowed, so "clean" and "clean because we
    # accepted something" are different sentences.
    if verdict.accepted:
        print(f"advisories accepted for the installed version: {len(verdict.accepted)}")
        for (name, version, vuln), entry in verdict.accepted:
            print(f"  {name}=={version}  {vuln['id']}  assessed at {entry.assessed_version}")
            print(f"      reason:     {entry.reason}")
            print(f"      mitigation: {entry.mitigation}")
            print(f"      revisit:    {entry.revisit}")

    # THE COVERAGE FLOOR. See the module docstring: --strict does not catch a subset audit.
    if len(deps) < args.min_packages:
        print(
            f"::error::pip-audit covered {len(deps)} packages in '{args.label}' and the floor is "
            f"{args.min_packages}. An audit of part of an environment exits 0 with the same "
            f"sentence as an audit of all of it, so the count is the only thing that can tell "
            f"them apart. Either the environment is not installed yet, or pip-audit scoped itself "
            f"to a subset of it. This is NOT a clean result."
        )
        return 1

    for (name, version, vuln), same in verdict.needs_reassessment:
        assessed = ", ".join(sorted({entry.assessed_version for entry in same}))
        print(f"  {name}=={version}  {vuln['id']}  NEEDS REASSESSMENT: assessed only at {assessed}")
    for name, version, vuln in verdict.unaccepted:
        fix = ", ".join(vuln.get("fix_versions") or []) or "none published"
        print(f"  {name}=={version}  {vuln['id']}  fix: {fix}")
    problems = len(verdict.unaccepted) + len(verdict.needs_reassessment)
    if problems:
        verb = "::warning::" if args.report else "::error::"
        print(
            f"{verb}{problems} advisory finding(s) in '{args.label}' need an assessment for the "
            f"installed version. Upgrade, or mitigate and record it in "
            f"[tool.senbonzakura.security] accepted_advisories with this version as "
            f"assessed_version, or establish it does not apply. Do not add an id to audit_ignore "
            f"without the entry beside it."
        )
        return 0 if args.report else 1

    print(f"PASS: {len(deps)} packages audited, no advisories outside the allowlist.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
