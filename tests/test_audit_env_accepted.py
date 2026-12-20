# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The advisory gate accepts a finding for the exact version that was assessed, and no other.

WHAT WAS WRONG. `audit_env` keyed the assessments by advisory id alone, so a second entry for the
same id (one per version) overwrote the first. And it passed the id to pip-audit as
`--ignore-vuln`, which silences that advisory for every version of the package. An assessment made
at accelerate 1.14.0 therefore kept quiet about accelerate 1.16.0, which nobody had read.

WHAT THESE TESTS HOLD. The TOML is parsed for real, the pip-audit report is a real JSON file
served by a fake `pip-audit` on PATH, and no network is touched (`--skip-probe`).
"""
from __future__ import annotations

import json
import os
import pathlib
import shlex
import sys

import pytest
from tomlread import tomllib

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "ci"))
import audit_env  # noqa: E402

# A fake pip-audit serves a file, so the tests need a POSIX shell for the shebang.
pytestmark = pytest.mark.skipif(
    sys.platform == "win32",
    reason="the fake pip-audit is a POSIX shell script")

ID = "PYSEC-2026-3804"
GHSA = "GHSA-4j2p-28q2-5m79"


def _security(entries_toml: str, audit_ignore: str = f'["{ID}"]') -> dict:
    """Parse a real pyproject fragment with the same table layout the repository uses."""
    text = (
        f"[tool.invariant]\naudit_ignore = {audit_ignore}\n\n"
        f"[tool.senbonzakura.security]\naccepted_advisories = [\n{entries_toml}\n]\n"
    )
    return tomllib.loads(text)


def _parse(entries_toml: str, audit_ignore: str = f'["{ID}"]') -> list:
    data = _security(entries_toml, audit_ignore)
    ignore = data["tool"]["invariant"]["audit_ignore"]
    entries = data["tool"]["senbonzakura"]["security"]["accepted_advisories"]
    return audit_env.parse_accepted(entries, ignore)


TWO_VERSIONS = (
    f'  {{ id = "{ID}", package = "accelerate", assessed_version = "1.14.0", reason = "r one", '
    f'mitigation = "m", revisit = "v one" }},\n'
    f'  {{ id = "{ID}", package = "accelerate", assessed_version = "0.32.0", reason = "r two", '
    f'mitigation = "m", revisit = "v two" }},'
)


def _vuln(vuln_id=ID, aliases=(GHSA,)):
    return {"id": vuln_id, "aliases": list(aliases), "fix_versions": [], "description": "x"}


def _dep(name, version, *vulns):
    return {"name": name, "version": version, "vulns": list(vulns)}


def _accepted(entries_toml=TWO_VERSIONS):
    return _parse(entries_toml)


# ── parsing ────────────────────────────────────────────────────────────────────────────────────


def test_two_entries_for_one_id_at_two_versions_are_both_kept():
    entries = _accepted()
    assert len(entries) == 2, "the second version's assessment was dropped"
    assert {(e.id, e.package, e.assessed_version) for e in entries} == {
        (ID, "accelerate", "1.14.0"), (ID, "accelerate", "0.32.0")}
    assert {e.reason for e in entries} == {"r one", "r two"}


def test_the_same_id_package_and_version_twice_is_refused():
    with pytest.raises(SystemExit) as exc:
        _parse(TWO_VERSIONS.replace("0.32.0", "1.14.0"))
    assert "recorded twice" in str(exc.value.code)


def test_a_missing_reason_is_refused_as_an_old_format_entry():
    """Migrating automatically would invent a reason, so the old format is refused and named."""
    old = (f'  {{ id = "{ID}", package = "accelerate", assessed_version = "1.14.0", '
           f'mitigation = "m", revisit = "v" }},')
    with pytest.raises(SystemExit) as exc:
        _parse(old)
    message = str(exc.value.code)
    assert "has no `reason`" in message
    assert "not migrated automatically" in message


def test_a_blank_reason_is_refused():
    blank = (f'  {{ id = "{ID}", package = "accelerate", assessed_version = "1.14.0", '
             f'reason = "   ", mitigation = "m", revisit = "v" }},')
    with pytest.raises(SystemExit) as exc:
        _parse(blank)
    assert "no usable value for reason" in str(exc.value.code)


@pytest.mark.parametrize("expiry_key", ["expires", "expiry_date", "expires_on"])
def test_an_expiry_date_is_refused(expiry_key):
    dated = (f'  {{ id = "{ID}", package = "accelerate", assessed_version = "1.14.0", '
             f'reason = "r", mitigation = "m", revisit = "v", {expiry_key} = "2027-01-01" }},')
    with pytest.raises(SystemExit) as exc:
        _parse(dated)
    message = str(exc.value.code)
    assert expiry_key in message
    assert "do not expire by date" in message


def test_an_unknown_field_is_refused():
    typo = (f'  {{ id = "{ID}", package = "accelerate", assessed_version = "1.14.0", '
            f'reason = "r", mitigation = "m", revisit = "v", assessed = "1.14.0" }},')
    with pytest.raises(SystemExit) as exc:
        _parse(typo)
    assert "unknown field(s) assessed" in str(exc.value.code)


def test_an_entry_that_is_not_a_table_is_refused():
    with pytest.raises(SystemExit) as exc:
        _parse(f'  "{ID}",')
    assert "is not a table" in str(exc.value.code)


def test_an_audit_ignore_id_with_no_entry_is_refused():
    with pytest.raises(SystemExit) as exc:
        _parse(TWO_VERSIONS, audit_ignore='["PYSEC-2026-9999"]')
    assert "PYSEC-2026-9999" in str(exc.value.code)


# ── matching ───────────────────────────────────────────────────────────────────────────────────


def test_a_finding_at_the_assessed_version_is_accepted_by_that_entry():
    verdict = audit_env.evaluate([_dep("accelerate", "1.14.0", _vuln())], _accepted())
    assert verdict.unaccepted == [] and verdict.needs_reassessment == []
    (row, entry), = verdict.accepted
    assert entry.assessed_version == "1.14.0"
    assert row[1] == "1.14.0"


def test_the_floor_version_is_accepted_by_its_own_entry_only():
    verdict = audit_env.evaluate([_dep("accelerate", "0.32.0", _vuln())], _accepted())
    (_, entry), = verdict.accepted
    assert entry.assessed_version == "0.32.0"


def test_a_finding_at_an_unassessed_version_needs_reassessment_not_acceptance():
    """The defect this file exists for: a silence that carries forward to a release nobody read."""
    verdict = audit_env.evaluate([_dep("accelerate", "1.16.0", _vuln())], _accepted())
    assert verdict.accepted == []
    assert verdict.unaccepted == []
    (row, same), = verdict.needs_reassessment
    assert row[1] == "1.16.0"
    assert sorted(e.assessed_version for e in same) == ["0.32.0", "1.14.0"]


def test_an_alias_matches_the_assessment_so_the_ghsa_spelling_is_not_a_new_finding():
    verdict = audit_env.evaluate(
        [_dep("accelerate", "1.14.0", _vuln(vuln_id=GHSA, aliases=[ID]))], _accepted())
    assert len(verdict.accepted) == 1


def test_the_same_id_on_a_different_package_is_not_accepted():
    verdict = audit_env.evaluate([_dep("transformers", "1.14.0", _vuln())], _accepted())
    assert len(verdict.unaccepted) == 1
    assert verdict.accepted == []


def test_package_names_compare_canonically():
    verdict = audit_env.evaluate([_dep("Accelerate", "1.14.0", _vuln())], _accepted())
    assert len(verdict.accepted) == 1


def test_a_finding_with_no_assessment_at_all_is_unaccepted():
    verdict = audit_env.evaluate([_dep("aiohttp", "3.14.4", _vuln(vuln_id="PYSEC-2026-1"))],
                                 _accepted())
    assert len(verdict.unaccepted) == 1


# ── the gate itself, driven by a fake pip-audit that serves a JSON report ─────────────────────


@pytest.fixture
def gate(tmp_path, monkeypatch):
    """Run `audit_env.main` against a pyproject written here and a report written here."""
    monkeypatch.setattr(audit_env, "ROOT", tmp_path)

    def run(entries_toml, deps, *extra, declare_skipped=None):
        unauditable = ""
        if declare_skipped:
            unauditable = (f"unauditable_packages = [{{ package = \"{declare_skipped}\", "
                           f"reason = \"built from this tree\", revisit = \"never\" }}]\n")
        (tmp_path / "pyproject.toml").write_text(
            f"[tool.invariant]\naudit_ignore = [\"{ID}\"]\n\n"
            f"[tool.senbonzakura.security]\naccepted_advisories = [\n{entries_toml}\n]\n"
            f"{unauditable}",
            encoding="utf-8")
        report = tmp_path / "report.json"
        report.write_text(json.dumps({"dependencies": deps}), encoding="utf-8")
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir(exist_ok=True)
        fake = bin_dir / "pip-audit"
        fake.write_text(f"#!/bin/sh\ncat {shlex.quote(str(report))}\n", encoding="utf-8")
        fake.chmod(0o755)
        monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
        return audit_env.main(["--label", "test env", "--min-packages", "1", "--skip-probe",
                               *extra])

    return run


def test_the_gate_fails_a_version_that_was_never_assessed(gate, capsys):
    status = gate(TWO_VERSIONS, [_dep("accelerate", "1.16.0", _vuln())])
    out = capsys.readouterr().out
    assert status == 1, out
    assert "NEEDS REASSESSMENT" in out and "assessed only at 0.32.0, 1.14.0" in out, out


def test_report_mode_warns_about_a_version_that_was_never_assessed(gate, capsys):
    status = gate(TWO_VERSIONS, [_dep("accelerate", "1.16.0", _vuln())], "--report")
    assert status == 0
    assert "::warning::" in capsys.readouterr().out


def test_the_gate_passes_the_assessed_version_and_counts_the_acceptance(gate, capsys):
    status = gate(TWO_VERSIONS, [_dep("accelerate", "1.14.0", _vuln())])
    out = capsys.readouterr().out
    assert status == 0, out
    assert "advisories accepted for the installed version: 1" in out, out
    assert "PASS:" in out, out


def test_the_gate_fails_an_advisory_with_no_entry_at_all(gate, capsys):
    status = gate(TWO_VERSIONS, [_dep("aiohttp", "3.14.4", _vuln(vuln_id="PYSEC-2026-1"))])
    assert status == 1
    assert "need an assessment for the installed version" in capsys.readouterr().out


# ── a package pip-audit skipped carries a name and a reason, and no version ───────────────────


def _skipped(name):
    return {"name": name, "skip_reason": f"Dependency not found on PyPI and could not be audited: {name} (0.5.0)"}


def test_a_skipped_package_has_no_version_and_is_not_a_finding():
    verdict = audit_env.evaluate([_skipped("senbonzakura"), _dep("accelerate", "1.14.0", _vuln())],
                                 _accepted())
    assert len(verdict.accepted) == 1 and not verdict.unaccepted and not verdict.needs_reassessment


def test_an_entry_with_no_version_and_no_reason_is_refused_by_name():
    with pytest.raises(ValueError, match="'mystery' with no version and no skip_reason"):
        audit_env.evaluate([{"name": "mystery", "vulns": []}], _accepted())


def test_a_declared_skip_passes_the_gate_and_is_named(gate, capsys, tmp_path):
    entries = TWO_VERSIONS + "\n"
    status = gate(entries, [_dep("accelerate", "1.14.0"), _skipped("senbonzakura")],
                  declare_skipped="senbonzakura")
    out = capsys.readouterr().out
    assert status == 0, out
    assert "packages the advisory service cannot match: 1" in out, out


def test_an_undeclared_skip_fails_the_gate_and_names_the_package(gate, capsys):
    status = gate(TWO_VERSIONS, [_dep("accelerate", "1.14.0"), _skipped("mystery")])
    out = capsys.readouterr().out
    assert status == 1, out
    assert "mystery" in out and "could not be audited and are not declared" in out, out
