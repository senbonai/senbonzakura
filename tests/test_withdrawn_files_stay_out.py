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
OLD_MAIN = "6a1701dc898774654c1cf87f8a8eed18bccf587d"
JOIN = "e6898dfd15d3ade2d5ccce9d1b0a9217e4a50709"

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
    git(repo, "add", "-A", "--", name)
    git(repo, "commit", "-q", "-m", name)
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()
    git(r, "init", "-q", "-b", "dev")
    commit(r, "a.txt", "a")
    return r


def run(repo, *args, stdin="", script=SCRIPT):
    return subprocess.run(["bash", str(script), *args], cwd=repo, env=_env(), input=stdin,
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


def accepting(tmp_path, *entries):
    text = SCRIPT.read_text(encoding="utf-8")
    lines = "".join(f'    "{entry}"\n' for entry in entries)
    copy = tmp_path / "accepting.sh"
    copy.write_text(text.replace("ACCEPTED=(\n", "ACCEPTED=(\n" + lines, 1), encoding="utf-8")
    return copy


def test_an_accepted_commit_does_not_cover_an_older_or_a_newer_one(repo, tmp_path):
    added = commit(repo, WITHDRAWN, "x")
    removed = commit(repo, WITHDRAWN, None)
    both = accepting(tmp_path, f"{added} {WITHDRAWN}", f"{removed} {WITHDRAWN}")
    assert run(repo, "--head", script=both).returncode == 0
    for only in (added, removed):
        one = accepting(tmp_path, f"{only} {WITHDRAWN}")
        assert run(repo, "--head", script=one).returncode == 1
    again = commit(repo, WITHDRAWN, "y")
    result = run(repo, "--head", script=accepting(
        tmp_path, f"{added} {WITHDRAWN}", f"{removed} {WITHDRAWN}"))
    assert result.returncode == 1
    assert again in result.stderr


def test_a_commit_is_accepted_only_for_the_path_it_is_listed_with(repo, tmp_path):
    added = commit(repo, WITHDRAWN, "x")
    other = accepting(tmp_path, f"{added} docs/another.md")
    assert run(repo, "--head", script=other).returncode == 1


def only_on_path(tmp_path, *tools):
    folder = tmp_path / "only"
    folder.mkdir()
    for tool in tools:
        (folder / tool).symlink_to(shutil.which(tool))
    return folder


def run_on_path(repo, folder):
    return subprocess.run([shutil.which("bash"), str(SCRIPT), "--head"], cwd=repo, env={**_env(), "PATH": str(folder)},
                          capture_output=True, text=True, timeout=60, check=False)


def test_without_a_timeout_command_the_check_still_passes_and_refuses(repo, tmp_path):
    folder = only_on_path(tmp_path, "git", "perl")
    clean = run_on_path(repo, folder)
    assert clean.returncode == 0, clean.stderr
    commit(repo, WITHDRAWN, "x")
    refused = run_on_path(repo, folder)
    assert refused.returncode == 1, refused.stderr
    assert WITHDRAWN in refused.stderr


def test_gtimeout_is_given_the_deadline_where_there_is_no_timeout(repo, tmp_path):
    folder = only_on_path(tmp_path, "git")
    seen = tmp_path / "seen"
    fake = folder / "gtimeout"
    fake.write_text(f'#!{shutil.which("bash")}\necho "$1 $2 $3" > "{seen}"\nshift\nexec "$@"\n', encoding="utf-8")
    fake.chmod(0o755)
    assert run_on_path(repo, folder).returncode == 0
    assert seen.read_text(encoding="utf-8") == "300 git rev-list\n"


def test_no_way_to_set_a_deadline_is_not_a_pass(repo, tmp_path):
    result = run_on_path(repo, only_on_path(tmp_path, "git"))
    assert result.returncode == 2
    assert "could not check" in result.stderr


def test_the_perl_deadline_stops_a_command_that_outlives_it(tmp_path):
    text = SCRIPT.read_text(encoding="utf-8")
    function = text[text.index("deadline() {"):].split("\n}\n", 1)[0] + "\n}\n"
    script = tmp_path / "deadline.sh"
    script.write_text(function + "deadline 1 sleep 30\n", encoding="utf-8")
    folder = only_on_path(tmp_path, "perl", "sleep")
    result = subprocess.run([shutil.which("bash"), str(script)], env={**_env(), "PATH": str(folder)},
                            capture_output=True, text=True, timeout=20, check=False)
    assert result.returncode != 0
    assert "not found" not in result.stderr


def full_checkout():
    if not (ROOT / ".git").exists() or git(ROOT, "rev-parse", "--is-shallow-repository") != "false":
        pytest.skip("needs a full git checkout")


def test_only_the_history_already_public_and_the_join_are_accepted():
    full_checkout()
    listed = SCRIPT.read_text(encoding="utf-8").split("\nACCEPTED=(\n", 1)[1].split("\n)\n", 1)[0]
    public = git(ROOT, "rev-list", "--full-history", OLD_MAIN, "--", WITHDRAWN).split()
    expected = {f'"{sha} {WITHDRAWN}"' for sha in [*public, JOIN]}
    entries = [line.strip() for line in listed.splitlines()]
    assert sorted(entries) == sorted(expected)


def test_a_new_commit_on_this_repository_that_touches_the_file_is_refused(tmp_path):
    full_checkout()
    clone = tmp_path / "clone"
    git(tmp_path, "clone", "-q", "--shared", str(ROOT), str(clone))
    assert run(clone, "--head").returncode == 0
    added = commit(clone, WITHDRAWN, "x")
    for result in (run(clone, "--head"), run(clone, stdin=push_line(added))):
        assert result.returncode == 1
        assert added in result.stderr


def test_this_repository_s_history_is_clean():
    full_checkout()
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
