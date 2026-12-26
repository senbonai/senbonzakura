# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""A verdict file must say which engine wrote it, and must not invent the commit when it cannot know.

Full result artefacts carry a `provenance` block. The records that are not results of their own,
such as a judge's certification, the measure index and the gate's comparison history, did not, so
a file on disk could not be traced to the code that produced it. `engine_identity` gives them one
shared answer: the package version, plus the commit when a source knows it and the word "unknown"
when none does. These tests pin both halves, and that the three writers actually use it.
"""
import json

import pytest

from senbonzakura import __version__, baseline, crashsafe, gate, judge


@pytest.fixture
def no_git(monkeypatch):
    """Git cannot answer: the tests must not depend on whatever checkout encloses the temp folder."""
    def refuse(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr("subprocess.run", refuse)
    monkeypatch.setattr(crashsafe, "commit_from_this_build", lambda: None)


def test_the_engine_identity_names_the_version_and_the_declared_commit(tmp_path, no_git):
    """A declared commit is a source the code trusts, so it is named as the commit."""
    got = crashsafe.engine_identity(repo_root=tmp_path, env={crashsafe.COMMIT_ENV: "abc1234"})
    assert got == {"version": __version__, "commit": "abc1234"}


def test_the_engine_identity_says_unknown_when_no_source_knows_the_commit(tmp_path, no_git):
    """Absent, not guessed: the version is still there, and the commit is the plain word."""
    got = crashsafe.engine_identity(repo_root=tmp_path, env={})
    assert got == {"version": __version__, "commit": crashsafe.UNKNOWN_COMMIT}
    assert got["commit"] == "unknown"


def test_the_engine_identity_never_raises_when_git_cannot_run(tmp_path, no_git):
    """A machine with no git on its PATH is a normal install, not a crash."""
    got = crashsafe.engine_identity(repo_root=tmp_path, env={})
    assert got["version"] == __version__
    assert got["commit"] == crashsafe.UNKNOWN_COMMIT


def test_the_engine_identity_takes_the_commit_from_git_when_git_is_there(tmp_path, monkeypatch):
    """`git_commit` answers from git first; the identity reports whatever it found, shortened as it is."""
    monkeypatch.setattr(crashsafe, "git_commit",
                        lambda repo_root=None, env=None: {"commit": "f00ba12", "dirty": False,
                                                          "source": "git"})
    assert crashsafe.engine_identity() == {"version": __version__, "commit": "f00ba12"}


def _labels(path, labels):
    path.write_text("\n".join(json.dumps({"verdict": v}) for v in labels), encoding="utf-8")
    return path


def test_a_written_judge_verdict_carries_the_engine_it_came_from(tmp_path, monkeypatch):
    """The certification file names the engine, so a verdict can be traced to its code."""
    monkeypatch.setattr(crashsafe, "git_commit", lambda repo_root=None, env=None: None)
    monkeypatch.delenv(crashsafe.COMMIT_ENV, raising=False)
    j = _labels(tmp_path / "j.jsonl", ["correct"] * 100)
    r = _labels(tmp_path / "r.jsonl", ["correct"] * 90 + ["wrong"] * 10)
    out = tmp_path / "v.json"
    judge.main(["--judge", str(j), "--reference", str(r), "--out", str(out)])
    engine = json.loads(out.read_text(encoding="utf-8"))["engine"]
    assert engine["version"] == __version__
    assert engine["commit"] == crashsafe.UNKNOWN_COMMIT


def test_a_gate_comparison_record_carries_the_engine_that_made_it(tmp_path, monkeypatch):
    """The history entry names the engine in its body, so a re-judged verdict says what judged it."""
    monkeypatch.setattr(crashsafe, "git_commit", lambda repo_root=None, env=None: None)
    monkeypatch.delenv(crashsafe.COMMIT_ENV, raising=False)
    common = {
        "model": "Qwen/Qwen3-1.7B", "metric": "refusal_rate",
        "direction": baseline.LOWER_IS_BETTER, "input_digest": "sha256:aaa",
        "partition": "measure", "prompt_format": "renderer:v3", "tool_version": "0.4.1",
        "estimator": "senbonzakura-ruler", "precision": "bfloat16", "seeds": [42], "n": 200,
    }
    path = gate._write_history(tmp_path, recorded=dict(common), current=dict(common),
                               status=0, headline="h", detail="d", at="2026-12-26T00:00:00Z",
                               log=lambda *_: None)
    body = json.loads(path.read_text(encoding="utf-8"))
    assert body["engine"] == {"version": __version__, "commit": crashsafe.UNKNOWN_COMMIT}
