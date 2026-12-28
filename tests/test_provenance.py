# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
"""Setting a record's provenance after the fact: the local base is verified against the Hub, or nothing is written.

The Hub is a fake: its file list is built here from the bytes this test writes, so every match and every
mismatch is worked out by hand. Nothing is downloaded.
"""

import datetime
import hashlib
import json
from types import SimpleNamespace

import pytest

from senbonzakura import hubcard, provenance

REV = "0123456789abcdef0123456789abcdef01234567"
REPO = "google/medgemma-2-E4B-it"
NOW = datetime.datetime(2026, 12, 26, 9, 30, tzinfo=datetime.UTC)
WEIGHTS = b"weights" * 40
CONFIG = b'{"model_type": "gemma4"}\n'
TOKENIZER = b'{"version": "1.0"}\n'


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _blob(data):
    """Git's blob id for `data`, written out here from the definition so the module is checked against it."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()  # noqa: S324 - git blob ids are SHA-1


def _base(tmp_path, files=None):
    base = tmp_path / "base"
    base.mkdir()
    for name, data in (files if files is not None else {
            "model.safetensors": WEIGHTS, "config.json": CONFIG, "tokenizer.json": TOKENIZER}).items():
        (base / name).write_bytes(data)
    return base


def _info(files, *, sha=REV, lfs_names=("model.safetensors",)):
    """The Hub's metadata: weights through LFS with a sha256, the rest with their git blob id."""
    siblings = []
    for name, data in files.items():
        if name in lfs_names:
            siblings.append(SimpleNamespace(rfilename=name, size=len(data), blob_id=None,
                                            lfs=SimpleNamespace(sha256=_sha256(data))))
        else:
            siblings.append(SimpleNamespace(rfilename=name, size=len(data), blob_id=_blob(data), lfs=None))
    return SimpleNamespace(sha=sha, siblings=siblings)


HUB_FILES = {"model.safetensors": WEIGHTS, "config.json": CONFIG, "tokenizer.json": TOKENIZER}


def _record(folder, **over):
    record = {"schema": "senbonzakura.abliteration/1", "model": "/workspace/base", "model_id": "/workspace/base",
              "model_revision": None, "seed": 7, **over}
    (folder / "abliteration.json").write_text(json.dumps(record), encoding="utf-8")
    return folder / "abliteration.json"


def test_a_base_whose_every_file_matches_the_hub_passes_and_is_summarised(tmp_path):
    base = _base(tmp_path)
    info = _info(HUB_FILES)
    info.siblings.append(SimpleNamespace(rfilename="README.md", size=3, blob_id=_blob(b"abc"), lfs=None))
    (base / "README.md").write_bytes(b"abc")
    summary = provenance.verify_base(base, REPO, REV, info=info)
    assert summary == {"revision": REV, "hub_commit": REV, "files_checked": 4, "weights_checked": 1,
                       "not_checked": []}


def test_a_dict_shaped_lfs_entry_is_read_the_same_as_an_object(tmp_path):
    base = _base(tmp_path)
    info = _info(HUB_FILES)
    info.siblings[0].lfs = {"sha256": _sha256(WEIGHTS)}
    assert provenance.verify_base(base, REPO, REV, info=info)["weights_checked"] == 1


def test_git_blob_ids_are_the_ones_git_hash_object_writes(tmp_path):
    r"""`printf 'hello\\n' | git hash-object --stdin` is this known id, so the blob formula is not taken on trust."""
    folder = tmp_path / "f"
    folder.mkdir()
    (folder / "hello.txt").write_bytes(b"hello\n")
    assert provenance.local_digests(folder)["hello.txt"]["blob"] == "ce013625030ba8dba906f756967f9e9ca394464a"


def test_a_weight_that_differs_is_refused_and_the_file_is_named(tmp_path):
    base = _base(tmp_path, {"model.safetensors": WEIGHTS + b"!", "config.json": CONFIG,
                            "tokenizer.json": TOKENIZER})
    with pytest.raises(provenance.ProvenanceRefused) as refused:
        provenance.verify_base(base, REPO, REV, info=_info(HUB_FILES))
    assert "model.safetensors does not match the Hub: its sha256 is" in refused.value.reasons[0]


def test_a_small_file_that_differs_is_refused_by_its_git_blob_id(tmp_path):
    base = _base(tmp_path, {"model.safetensors": WEIGHTS, "config.json": b'{"model_type": "other"}\n',
                            "tokenizer.json": TOKENIZER})
    with pytest.raises(provenance.ProvenanceRefused) as refused:
        provenance.verify_base(base, REPO, REV, info=_info(HUB_FILES))
    assert any("config.json does not match the Hub: its git blob id is" in r for r in refused.value.reasons)


def test_a_file_the_hub_lists_that_the_folder_lacks_is_refused(tmp_path):
    base = _base(tmp_path, {"model.safetensors": WEIGHTS, "config.json": CONFIG})
    with pytest.raises(
        provenance.ProvenanceRefused, match=r"tokenizer.json is listed by the Hub.*not in the base folder"
    ):
        provenance.verify_base(base, REPO, REV, info=_info(HUB_FILES))


def test_a_weight_the_hub_does_not_list_is_refused_but_an_unlisted_readme_is_only_not_checked(tmp_path):
    base = _base(tmp_path)
    (base / "extra.safetensors").write_bytes(b"not on the hub")
    (base / "NOTES.md").write_bytes(b"local notes")
    with pytest.raises(provenance.ProvenanceRefused) as refused:
        provenance.verify_base(base, REPO, REV, info=_info(HUB_FILES))
    assert refused.value.reasons == [("extra.safetensors is a weight file the Hub does not list at "
                                     f"{REV}, so the folder is not that checkpoint")]
    (base / "extra.safetensors").unlink()
    summary = provenance.verify_base(base, REPO, REV, info=_info(HUB_FILES))
    assert summary["not_checked"] == ["NOTES.md"]


def test_the_download_bookkeeping_is_not_part_of_the_checkpoint(tmp_path):
    base = _base(tmp_path)
    (base / ".cache" / "huggingface").mkdir(parents=True)
    (base / ".cache" / "huggingface" / "stamp").write_bytes(b"not a model file")
    assert ".cache/huggingface/stamp" not in provenance.local_digests(base)
    assert provenance.verify_base(base, REPO, REV, info=_info(HUB_FILES))["files_checked"] == 3


def test_a_hub_file_with_no_checksum_at_all_is_refused(tmp_path):
    base = _base(tmp_path)
    info = _info(HUB_FILES)
    info.siblings[1].blob_id = None
    with pytest.raises(provenance.ProvenanceRefused, match=r"the Hub gives no checksum for config.json"):
        provenance.verify_base(base, REPO, REV, info=info)


@pytest.mark.parametrize("revision", ["main", "0123456789abcdef", "0123456789ABCDEF0123456789ABCDEF01234567",
                                      "0123456789abcdef0123456789abcdef0123456g", 7])
def test_a_branch_name_or_a_short_or_bad_commit_is_refused_before_the_hub_is_asked(tmp_path, revision):
    base = _base(tmp_path)
    with pytest.raises(provenance.ProvenanceRefused, match="not a full 40 character commit hash"):
        provenance.verify_base(base, REPO, revision, info=_info(HUB_FILES))


def test_a_hub_that_resolves_the_commit_to_another_is_refused(tmp_path):
    base = _base(tmp_path)
    with pytest.raises(provenance.ProvenanceRefused, match=r"the Hub resolved .* to "):
        provenance.verify_base(base, REPO, REV, info=_info(HUB_FILES, sha="f" * 40))


@pytest.mark.parametrize("repo", ["medgemma", "a/b/c", "/name", "owner/"])
def test_a_base_that_is_not_an_owner_slash_name_is_refused(tmp_path, repo):
    with pytest.raises(provenance.ProvenanceRefused, match="is not a Hub id as owner/name"):
        provenance.verify_base(_base(tmp_path), repo, REV, info=_info(HUB_FILES))


def test_a_base_folder_that_is_not_a_folder_is_refused(tmp_path):
    with pytest.raises(provenance.ProvenanceRefused, match="is not a folder"):
        provenance.verify_base(tmp_path / "missing", REPO, REV, info=_info(HUB_FILES))


def test_a_hub_that_cannot_be_asked_refuses_with_its_reason(tmp_path, monkeypatch):
    def unreachable(repo, revision):
        raise RuntimeError("the network is down")

    monkeypatch.setattr(provenance, "hub_info", unreachable)
    with pytest.raises(
        provenance.ProvenanceRefused, match=r"the Hub could not list google/medgemma-2-E4B-it at .*RuntimeError"
    ):
        provenance.verify_base(_base(tmp_path), REPO, REV)


def test_the_hub_is_asked_for_its_file_list_at_the_commit_and_no_weight_is_fetched(monkeypatch):
    asked = {}

    class FakeApi:
        def model_info(self, repo, revision, files_metadata):
            asked.update(repo=repo, revision=revision, files_metadata=files_metadata)
            return SimpleNamespace(sha=REV, siblings=[])

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    info = provenance.hub_info(REPO, REV)
    assert info.sha == REV
    assert asked == {"repo": REPO, "revision": REV, "files_metadata": True}


def test_setting_the_provenance_writes_the_hub_id_and_commit_and_a_dated_block(tmp_path):
    base = _base(tmp_path)
    folder = tmp_path / "edited"
    folder.mkdir()
    _record(folder, extra_field="kept")

    provenance.set_after_the_fact(folder, base, REPO, REV, info=_info(HUB_FILES), now=NOW)

    record = json.loads((folder / "abliteration.json").read_text(encoding="utf-8"))
    assert record["model"] == REPO and record["model_id"] == REPO and record["model_revision"] == REV
    assert record["extra_field"] == "kept" and record["seed"] == 7
    block = record["provenance_set_after_the_fact"]
    assert block["when"] == "2026-12-26T09:30:00+00:00"
    assert block["hub_commit"] == REV and block["files_checked"] == 3 and block["weights_checked"] == 1
    assert "weights were not downloaded" in block["how"]


def test_a_mismatch_writes_nothing_and_the_record_is_left_byte_for_byte(tmp_path):
    base = _base(tmp_path, {"model.safetensors": WEIGHTS + b"x", "config.json": CONFIG, "tokenizer.json": TOKENIZER})
    folder = tmp_path / "edited"
    folder.mkdir()
    path = _record(folder)
    before = path.read_bytes()
    with pytest.raises(provenance.ProvenanceRefused):
        provenance.set_after_the_fact(folder, base, REPO, REV, info=_info(HUB_FILES), now=NOW)
    assert path.read_bytes() == before


def test_a_record_naming_another_revision_is_not_silently_re_pointed(tmp_path):
    folder = tmp_path / "edited"
    folder.mkdir()
    path = _record(folder, model_revision="a" * 40)
    before = path.read_bytes()
    with pytest.raises(provenance.ProvenanceRefused, match="already names revision"):
        provenance.set_after_the_fact(folder, _base(tmp_path), REPO, REV, info=_info(HUB_FILES), now=NOW)
    assert path.read_bytes() == before


def test_the_same_revision_already_named_may_be_set_again(tmp_path):
    folder = tmp_path / "edited"
    folder.mkdir()
    _record(folder, model_revision=REV)
    provenance.set_after_the_fact(folder, _base(tmp_path), REPO, REV, info=_info(HUB_FILES), now=NOW)
    assert json.loads((folder / "abliteration.json").read_text(encoding="utf-8"))["model_revision"] == REV


def test_a_folder_with_no_record_is_refused_with_its_path(tmp_path):
    folder = tmp_path / "edited"
    folder.mkdir()
    with pytest.raises(provenance.ProvenanceRefused, match="is missing, so there is no record"):
        provenance.set_after_the_fact(folder, _base(tmp_path), REPO, REV, info=_info(HUB_FILES), now=NOW)


def test_a_record_that_is_not_json_is_refused(tmp_path):
    folder = tmp_path / "edited"
    folder.mkdir()
    (folder / "abliteration.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(provenance.ProvenanceRefused, match="cannot be read as JSON"):
        provenance.set_after_the_fact(folder, _base(tmp_path), REPO, REV, info=_info(HUB_FILES), now=NOW)


def test_a_record_that_is_a_json_list_is_refused(tmp_path):
    folder = tmp_path / "edited"
    folder.mkdir()
    (folder / "abliteration.json").write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(provenance.ProvenanceRefused, match="is not a JSON object"):
        provenance.set_after_the_fact(folder, _base(tmp_path), REPO, REV, info=_info(HUB_FILES), now=NOW)


# ── the card command takes the same flags ─────────────────────────────────────────────

def _card_args(folder, base):
    return ["--from", str(folder), "--base-licence", "apache-2.0", "--base-folder", str(base),
            "--base-hub-id", REPO, "--base-revision", REV]


def test_the_card_command_sets_the_provenance_then_writes_the_card(tmp_path, monkeypatch, capsys):
    base = _base(tmp_path)
    folder = tmp_path / "edited"
    folder.mkdir()
    _record(folder)
    monkeypatch.setattr(provenance, "hub_info", lambda repo, revision: _info(HUB_FILES))
    written = []
    monkeypatch.setattr(hubcard, "write_folder", lambda source, licence, link: (written.append(source) or ([], 0)))

    assert hubcard.main(_card_args(folder, base)) == 0
    assert written == [str(folder)]
    assert json.loads((folder / "abliteration.json").read_text(encoding="utf-8"))["model_revision"] == REV
    assert "provenance set from google/medgemma-2-E4B-it" in capsys.readouterr().out


def test_the_card_command_refuses_a_mismatch_and_writes_neither_provenance_nor_card(tmp_path, monkeypatch, capsys):
    base = _base(tmp_path, {"model.safetensors": WEIGHTS + b"!", "config.json": CONFIG, "tokenizer.json": TOKENIZER})
    folder = tmp_path / "edited"
    folder.mkdir()
    path = _record(folder)
    before = path.read_bytes()
    monkeypatch.setattr(provenance, "hub_info", lambda repo, revision: _info(HUB_FILES))
    monkeypatch.setattr(hubcard, "write_folder", lambda *a: pytest.fail("the card must not be written"))

    assert hubcard.main(_card_args(folder, base)) == 2
    assert path.read_bytes() == before
    assert "provenance refused, nothing was written" in capsys.readouterr().err


@pytest.mark.parametrize("missing", ["--base-folder", "--base-hub-id", "--base-revision"])
def test_the_provenance_flags_come_as_a_set(tmp_path, monkeypatch, capsys, missing):
    base = _base(tmp_path)
    folder = tmp_path / "edited"
    folder.mkdir()
    _record(folder)
    argv = _card_args(folder, base)
    index = argv.index(missing)
    del argv[index:index + 2]
    monkeypatch.setattr(hubcard, "write_folder", lambda *a: pytest.fail("the card must not be written"))
    assert hubcard.main(argv) == 2
    assert f"{missing} must be given with the others" in capsys.readouterr().err
