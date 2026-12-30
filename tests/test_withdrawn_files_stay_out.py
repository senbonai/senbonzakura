# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""`tools/hooks/refuse-withdrawn-paths.sh` refuses any history that holds a withdrawn file."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "hooks" / "refuse-withdrawn-paths.sh"
WITHDRAWN = "docs/guide/what-we-got-wrong.md"
ZERO = "0" * 40

pytestmark = pytest.mark.skipif(
    os.name == "nt" or not shutil.which("bash"), reason="the hook is a bash script for POSIX git"
)


def _env():
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_SYSTEM=os.devnull,
               GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.invalid",
               GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@example.invalid")
    return env


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], env=_env(), check=True,
                          capture_output=True, text=True, timeout=60).stdout.strip()


def commit(repo, name, content):
    path = repo / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if content is None:
        path.unlink()
    else:
        path.write_text(content, encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", name)
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()
    git(r, "init", "-q", "-b", "dev")
    commit(r, "a.txt", "a")
    return r


def run(repo, *args, stdin=""):
    return subprocess.run(["bash", str(SCRIPT), *args], cwd=repo, env=_env(), input=stdin,
                          capture_output=True, text=True, timeout=60, check=False)


def push_line(sha):
    return f"refs/heads/dev {sha} refs/heads/dev {ZERO}\n"


def test_a_clean_history_passes(repo):
    assert run(repo, "--head").returncode == 0
    assert run(repo, "origin", "url", stdin=push_line(git(repo, "rev-parse", "HEAD"))).returncode == 0


def test_a_file_deleted_later_is_still_refused(repo):
    commit(repo, WITHDRAWN, "x")
    head = commit(repo, WITHDRAWN, None)
    for result in (run(repo, "--head"), run(repo, stdin=push_line(head))):
        assert result.returncode == 1
        assert WITHDRAWN in result.stderr


def test_a_file_on_a_merged_side_branch_that_the_merge_dropped_is_refused(repo):
    git(repo, "switch", "-q", "-c", "side")
    commit(repo, WITHDRAWN, "x")
    commit(repo, WITHDRAWN, None)
    git(repo, "switch", "-q", "dev")
    commit(repo, "b.txt", "b")
    git(repo, "merge", "-q", "--no-ff", "-m", "m", "side")
    git(repo, "branch", "-q", "-D", "side")
    assert run(repo, "--head").returncode == 1


def test_an_old_branch_beside_a_clean_one_does_not_fail_the_clean_one(repo):
    clean = git(repo, "rev-parse", "HEAD")
    git(repo, "switch", "-q", "-c", "old")
    commit(repo, WITHDRAWN, "x")
    git(repo, "switch", "-q", "dev")
    assert run(repo, "--head").returncode == 0
    assert run(repo, stdin=push_line(clean)).returncode == 0


def test_an_annotated_tag_on_an_old_commit_is_refused(repo):
    git(repo, "switch", "-q", "-c", "old")
    commit(repo, WITHDRAWN, "x")
    git(repo, "tag", "-a", "-m", "t", "v1")
    assert run(repo, stdin=push_line(git(repo, "rev-parse", "v1"))).returncode == 1


def test_deleting_a_ref_passes(repo):
    assert run(repo, stdin=push_line(ZERO)).returncode == 0


def test_an_unreadable_commit_is_not_a_pass(repo):
    result = run(repo, stdin=push_line("1" * 40))
    assert result.returncode == 2
    assert "could not check" in result.stderr


def test_outside_a_repository_is_not_a_pass(tmp_path):
    assert run(tmp_path, "--head").returncode == 2


def test_a_shallow_clone_is_not_a_pass(repo, tmp_path):
    commit(repo, "b.txt", "b")
    shallow = tmp_path / "shallow"
    git(tmp_path, "clone", "-q", "--depth", "1", repo.as_uri(), str(shallow))
    assert run(shallow, "--head").returncode == 2


def test_this_repository_s_history_is_clean():
    if not (ROOT / ".git").exists() or git(ROOT, "rev-parse", "--is-shallow-repository") != "false":
        pytest.skip("needs a full git checkout")
    assert run(ROOT, stdin=push_line(git(ROOT, "rev-parse", "HEAD"))).returncode == 0


def test_ci_runs_the_check_on_the_full_history():
    text = (ROOT / ".github" / "workflows" / "supply-chain.yml").read_text(encoding="utf-8")
    job = text.split("\n  secrets:\n", 1)[1].split("\n  scheduled-audit:\n", 1)[0]
    assert "fetch-depth: 0" in job
    assert "bash tools/hooks/refuse-withdrawn-paths.sh --head" in job


def test_the_installer_wires_the_hook_for_every_worktree():
    text = (ROOT / "tools" / "hooks" / "install-local-hooks.sh").read_text(encoding="utf-8")
    assert "hook.withdrawn-files.event pre-push" in text
    assert "refuse-withdrawn-paths.sh" in text
