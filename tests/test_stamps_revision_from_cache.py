# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
"""A Hub model's revision is the commit it was loaded from, even when transformers recorded none.

Found 2026-12-25: `abliteration.json` said `model_revision: null` for a base given as a Hub id with no
`--revision`, although the Hugging Face cache held the commit the load had resolved to.
"""

import types

import pytest
from huggingface_hub import constants as hf_constants

from senbonzakura import stamps

COMMIT = "f72dfe953f534820b0cbbbff63b003fd2d43ced5"


def _model(name, commit=None):
    return types.SimpleNamespace(config=types.SimpleNamespace(_name_or_path=name, _commit_hash=commit))


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """A Hugging Face cache holding `org/name` at COMMIT, laid out as the hub client lays it out."""
    root = tmp_path / "hub"
    repo = root / "models--org--name"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text(COMMIT)
    (repo / "snapshots" / COMMIT).mkdir(parents=True)
    (repo / "snapshots" / COMMIT / "config.json").write_text("{}")
    (repo / "refs" / "odd").write_text("not-a-commit")
    (repo / "snapshots" / "not-a-commit").mkdir()
    (repo / "snapshots" / "not-a-commit" / "config.json").write_text("{}")
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(root))
    return root


def test_a_hub_id_with_no_recorded_commit_takes_the_commit_the_cache_resolved(hub):
    model = _model("org/name")
    assert stamps.model_revision_of(model) == COMMIT
    assert stamps.model_identity(model, "org/name")["revision"] == COMMIT


def test_a_commit_transformers_recorded_is_used_as_it_is(hub):
    assert stamps.model_revision_of(_model("org/name", "a" * 40)) == "a" * 40


def test_a_local_directory_is_never_looked_up_in_the_cache(tmp_path, hub):
    assert stamps.model_revision_of(_model(str(tmp_path))) is None


def test_an_id_the_cache_does_not_hold_gives_no_revision(hub):
    assert stamps.model_revision_of(_model("other/repo")) is None


def test_a_cached_name_that_is_not_a_commit_gives_no_revision(hub):
    (hub / "models--org--name" / "refs" / "main").write_text("not-a-commit")
    assert stamps.model_revision_of(_model("org/name")) is None


def test_a_model_with_no_config_gives_no_revision():
    assert stamps.model_revision_of(object()) is None
