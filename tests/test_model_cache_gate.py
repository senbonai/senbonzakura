# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The model-cache gate: a missing model fails its test, the opt-out skips it with a reason, nothing else changes.

These tests use a temporary Hugging Face cache, never the real one, and no model is loaded.
"""

from types import SimpleNamespace

import fetch_fixture_models
import fixture_models
import huggingface_hub.constants
import model_cache_gate
import pytest

SMALL = "HuggingFaceTB/SmolLM2-135M-Instruct"
TINY = "sshleifer/tiny-gpt2"
DATASET = "mlabonne/harmful_behaviors"


@pytest.fixture
def empty_cache(tmp_path, monkeypatch):
    root = tmp_path / "hub"
    root.mkdir()
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(root))
    return root


def _cache(root, fixture, files=("config.json",)):
    snapshot = root / fixture.folder_name / "snapshots" / fixture.revision
    snapshot.mkdir(parents=True)
    for name in files:
        (snapshot / name).write_text("x", encoding="utf-8")
    return snapshot


class FakeItem:
    def __init__(self, nodeid, *repos, marker_name=model_cache_gate.MARKER):
        self.nodeid = nodeid
        self._markers = [SimpleNamespace(name=marker_name, args=repos)]
        self.added = []
        self.fixturenames = ["subject_under_test"]

    def iter_markers(self, name):
        return [m for m in self._markers if m.name == name]

    def add_marker(self, marker):
        self.added.append(marker)


class FakeConfig:
    def __init__(self, allow=False, allow_hub=False):
        self.allow = allow
        self.allow_hub = allow_hub

    def getoption(self, name):
        if name == model_cache_gate.OPT_OUT:
            return self.allow
        if name == model_cache_gate.HUB_OPT_OUT:
            return self.allow_hub
        raise AssertionError(f"the gate asked for an option it does not own: {name}")


def test_the_registry_pins_real_looking_commits_and_known_kinds():
    assert fixture_models.FIXTURES, "the fixture list must not be empty"
    for repo, fixture in fixture_models.FIXTURES.items():
        assert fixture.repo == repo
        assert fixture.kind in ("model", "dataset")
        assert len(fixture.revision) == 40 and set(fixture.revision) <= set("0123456789abcdef"), repo
        assert fixture.size_bytes > 0, repo
        assert fixture.folder_name.startswith(("models--", "datasets--"))
        assert "/" not in fixture.folder_name


def test_the_fixture_folder_names_follow_the_hub_cache_layout():
    assert fixture_models.FIXTURES[SMALL].folder_name == "models--HuggingFaceTB--SmolLM2-135M-Instruct"
    assert fixture_models.FIXTURES[DATASET].folder_name == "datasets--mlabonne--harmful_behaviors"


def test_the_cache_root_follows_the_value_huggingface_hub_resolves(tmp_path, monkeypatch):
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(tmp_path))
    assert fixture_models.cache_root() == tmp_path


def test_a_fixture_is_cached_only_when_its_pinned_snapshot_has_files(empty_cache):
    fixture = fixture_models.FIXTURES[TINY]
    assert not fixture_models.is_cached(fixture)
    snapshot = _cache(empty_cache, fixture, files=())
    assert not fixture_models.is_cached(fixture), "an empty snapshot folder is not a model"
    (snapshot / "config.json").write_text("x", encoding="utf-8")
    assert fixture_models.is_cached(fixture)


def test_a_different_commit_of_the_same_repository_does_not_count(empty_cache):
    fixture = fixture_models.FIXTURES[TINY]
    other = fixture_models.Fixture(fixture.repo, fixture.kind, "0" * 40, fixture.size_bytes, fixture.used_by)
    _cache(empty_cache, fixture)
    assert not fixture_models.is_cached(other)


def test_missing_names_only_the_absent_fixtures_in_the_order_given(empty_cache):
    _cache(empty_cache, fixture_models.FIXTURES[TINY])
    absent = fixture_models.missing([DATASET, TINY, SMALL])
    assert [f.repo for f in absent] == [DATASET, SMALL]


def test_snapshot_file_returns_the_file_when_present_and_none_when_not(empty_cache):
    fixture = fixture_models.FIXTURES[TINY]
    assert fixture_models.snapshot_file(TINY, "config.json") is None
    snapshot = _cache(empty_cache, fixture)
    assert fixture_models.snapshot_file(TINY, "config.json") == snapshot / "config.json"
    assert fixture_models.snapshot_file(TINY, "absent.gguf") is None


def test_describe_size_states_mebibytes_with_one_decimal():
    assert fixture_models.describe_size(fixture_models.MIB) == "1.0 MiB"
    assert fixture_models.describe_size(272_437_613) == "259.8 MiB"


def test_a_marker_naming_an_unknown_repository_is_a_usage_error(empty_cache):
    item = FakeItem("test_x.py::test_y", "nobody/not-a-model")
    with pytest.raises(pytest.UsageError, match=r"not in open/tests/fixture_models\.py"):
        model_cache_gate.enforce(FakeConfig(), [item])


def test_a_marker_argument_that_is_not_a_string_is_a_usage_error(empty_cache):
    item = FakeItem("test_x.py::test_y", 42)
    with pytest.raises(pytest.UsageError, match="takes repository ids as strings"):
        model_cache_gate.enforce(FakeConfig(), [item])


def test_nothing_marked_means_nothing_is_checked(empty_cache):
    items = [FakeItem("test_plain.py::test_a", marker_name="other")]
    model_cache_gate.enforce(FakeConfig(), items)
    assert items[0].added == []


def test_everything_present_lets_the_run_proceed_untouched(empty_cache):
    _cache(empty_cache, fixture_models.FIXTURES[TINY])
    item = FakeItem("test_x.py::test_y", TINY)
    model_cache_gate.enforce(FakeConfig(), [item])
    assert item.added == []


def test_a_missing_model_fails_its_test_in_setup_with_the_full_list(empty_cache):
    item = FakeItem("test_x.py::two", SMALL, DATASET)
    model_cache_gate.enforce(FakeConfig(), [item])
    assert item.fixturenames[0] == model_cache_gate.FAILURE_FIXTURE, "the check runs before any load"
    assert item.added == [], "nothing is skipped without the opt-out"
    with pytest.raises(pytest.fail.Exception) as caught:
        model_cache_gate.fail_if_missing(item)
    text = str(caught.value)
    assert SMALL in text and DATASET in text
    assert model_cache_gate.OPT_OUT in text
    assert "python open/tests/fetch_fixture_models.py" in text


def test_a_test_whose_models_are_all_present_is_left_alone_even_with_a_missing_sibling(empty_cache):
    _cache(empty_cache, fixture_models.FIXTURES[TINY])
    item = FakeItem("test_x.py::present", TINY)
    model_cache_gate.enforce(FakeConfig(), [item])
    assert item.fixturenames == ["subject_under_test"]
    model_cache_gate.fail_if_missing(item)


def test_the_setup_check_names_only_what_the_test_needs(empty_cache):
    _cache(empty_cache, fixture_models.FIXTURES[TINY])
    with pytest.raises(pytest.fail.Exception) as caught:
        model_cache_gate.fail_if_missing(FakeItem("test_x.py::mixed", TINY, DATASET))
    text = str(caught.value)
    assert DATASET in text and TINY not in text.split("\n", 1)[1]


def test_the_opt_out_skips_only_the_tests_that_need_a_missing_model(empty_cache):
    _cache(empty_cache, fixture_models.FIXTURES[TINY])
    needs_missing = FakeItem("test_x.py::missing", SMALL)
    needs_present = FakeItem("test_x.py::present", TINY)
    unmarked = FakeItem("test_x.py::unmarked", marker_name="other")
    model_cache_gate.enforce(FakeConfig(allow=True), [needs_missing, needs_present, unmarked])
    assert [m.name for m in needs_missing.added] == ["skip"]
    reason = needs_missing.added[0].kwargs["reason"]
    assert SMALL in reason and model_cache_gate.OPT_OUT in reason
    assert "fetch_fixture_models.py" in reason
    assert needs_present.added == [] and unmarked.added == []


def test_the_option_is_registered_as_a_store_true_flag():
    seen = {}

    class Parser:
        def addoption(self, name, **kwargs):
            seen[name] = kwargs

    model_cache_gate.add_option(Parser())
    assert seen[model_cache_gate.OPT_OUT]["action"] == "store_true"
    assert seen[model_cache_gate.OPT_OUT]["default"] is False
    assert seen[model_cache_gate.HUB_OPT_OUT]["action"] == "store_true"
    assert seen[model_cache_gate.HUB_OPT_OUT]["default"] is False


def test_an_unreachable_hub_fails_the_test_by_default_and_names_the_flag():
    with pytest.raises(pytest.fail.Exception) as raised:
        model_cache_gate.hub_unreachable(FakeConfig(), SMALL, "the probe got no answer: TimeoutError")
    text = str(raised.value)
    assert SMALL in text and "TimeoutError" in text
    assert model_cache_gate.HUB_OPT_OUT in text


def test_an_unreachable_hub_skips_with_the_reason_under_the_opt_out():
    with pytest.raises(pytest.skip.Exception) as raised:
        model_cache_gate.hub_unreachable(FakeConfig(allow_hub=True), SMALL, "the probe got no answer: TimeoutError")
    text = str(raised.value)
    assert SMALL in text and "TimeoutError" in text
    assert f"{model_cache_gate.HUB_OPT_OUT} was passed" in text


def test_the_hub_opt_out_does_not_excuse_a_missing_cache(empty_cache):
    item = FakeItem("test_x.py::missing", SMALL)
    model_cache_gate.enforce(FakeConfig(allow_hub=True), [item])
    assert item.added == [] and item.fixturenames[0] == model_cache_gate.FAILURE_FIXTURE


def test_the_cache_opt_out_does_not_excuse_an_unreachable_hub():
    with pytest.raises(pytest.fail.Exception):
        model_cache_gate.hub_unreachable(FakeConfig(allow=True), SMALL, "the probe got no answer: TimeoutError")


def test_pending_keeps_the_fixtures_the_predicate_reports_missing():
    fixtures = list(fixture_models.FIXTURES.values())[:3]
    assert fetch_fixture_models.pending(fixtures, lambda f: f is fixtures[0]) == fixtures[1:]


def test_the_space_check_refuses_when_the_disk_cannot_hold_the_rest():
    todo = [fixture_models.FIXTURES[SMALL]]
    with pytest.raises(SystemExit, match="not enough free disk"):
        fetch_fixture_models.check_space(todo, free_bytes=fixture_models.FIXTURES[SMALL].size_bytes)


def test_the_space_check_passes_with_headroom_to_spare():
    todo = [fixture_models.FIXTURES[SMALL]]
    fetch_fixture_models.check_space(todo, free_bytes=fixture_models.FIXTURES[SMALL].size_bytes
                                     + fetch_fixture_models.HEADROOM_BYTES)


def test_dry_run_lists_what_is_missing_and_downloads_nothing(empty_cache, capsys):
    assert fetch_fixture_models.main(["--dry-run"]) == 0
    out = capsys.readouterr().out
    assert f"missing: {SMALL}" in out
    assert empty_cache.is_dir() and not any(empty_cache.iterdir())


def test_nothing_to_fetch_says_so_and_returns_zero(monkeypatch, capsys):
    monkeypatch.setattr(fixture_models, "is_cached", lambda fixture: True)
    assert fetch_fixture_models.main([]) == 0
    assert "All" in capsys.readouterr().out


def test_a_fetch_that_leaves_the_pinned_commit_missing_fails_loudly(empty_cache, monkeypatch):
    import huggingface_hub

    calls = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        lambda **kwargs: calls.append(kwargs["repo_id"]))
    monkeypatch.setattr(fetch_fixture_models, "check_space", lambda todo, free: None)
    with pytest.raises(SystemExit, match="still missing, so the pinned commit"):
        fetch_fixture_models.main([])
    assert calls, "the download was attempted"


def test_a_fetch_that_lands_every_pinned_commit_reports_done(empty_cache, monkeypatch, capsys):
    import huggingface_hub

    by_repo = {f.repo: f for f in fixture_models.FIXTURES.values()}

    def land(repo_id, repo_type, revision, ignore_patterns=None):
        fixture = by_repo[repo_id]
        assert (repo_type, revision) == (fixture.kind, fixture.revision)
        assert ignore_patterns == (list(fixture.ignore) or None)
        snapshot = fixture_models.pinned_snapshot(fixture)
        snapshot.mkdir(parents=True)
        (snapshot / "config.json").write_text("x", encoding="utf-8")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", land)
    monkeypatch.setattr(fetch_fixture_models, "check_space", lambda todo, free: None)
    assert fetch_fixture_models.main([]) == 0
    assert f"Done: {len(fixture_models.FIXTURES)} fixture(s) fetched" in capsys.readouterr().out
    assert all(fixture_models.is_cached(f) for f in fixture_models.FIXTURES.values())


def test_a_failing_download_names_the_repository_and_the_error(empty_cache, monkeypatch):
    import huggingface_hub

    def refuse(**kwargs):
        raise OSError("connection refused")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", refuse)
    monkeypatch.setattr(fetch_fixture_models, "check_space", lambda todo, free: None)
    with pytest.raises(SystemExit, match=r"could not fetch .*: OSError: connection refused"):
        fetch_fixture_models.main([])
