# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The GGUF card's digests from the Hub: `--gguf-hub REPO@REVISION` reads each LFS record, and checks local copies.

The Hub is stubbed everywhere: `hubcard.hub_model_info` answers with a fake file list, or raises the error it is given,
so no test touches the network.
"""

import hashlib
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from senbonzakura import hubcard
from senbonzakura.hubcard import CardRefused, Facts, Quant

FIXTURES = Path(__file__).parent / "fixtures" / "hubcard"
REPO = "senbonzakura-ai/Qwen3-1.7B-Senbonzakura-Abliterated-GGUF"
REV = "1f2e3d4c5b6a79880123456789abcdef01234567"
Q4 = "Model-Senbonzakura-Abliterated-Q4_K_M.gguf"
Q8 = "Model-Senbonzakura-Abliterated-Q8_0.gguf"
Q4_BYTES = b"four bit stand-in"
Q8_BYTES = b"eight bit stand-in"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sibling(name, size, sha256, *, lfs=True):
    record = SimpleNamespace(size=size, sha256=sha256) if lfs else None
    return SimpleNamespace(rfilename=name, size=size, lfs=record)


def file_list(*siblings):
    return SimpleNamespace(siblings=list(siblings))


def stub_hub(monkeypatch, answer):
    """Make the Hub answer with `answer`, or raise it when it is an exception. Returns the calls it received."""
    calls = []

    def fake(repo, revision):
        calls.append((repo, revision))
        if isinstance(answer, BaseException):
            raise answer
        return answer

    monkeypatch.setattr(hubcard, "hub_model_info", fake)
    return calls


def honest_list():
    """A Hub file list that matches the two stand-in files exactly."""
    return file_list(
        sibling("README.md", 10, None, lfs=False),
        sibling(Q4, len(Q4_BYTES), digest(Q4_BYTES)),
        sibling(Q8, len(Q8_BYTES), digest(Q8_BYTES)),
    )


def write(folder, name, data):
    """A GGUF stand-in, with its 200 prompt refusal check in the folder's checks file."""
    (folder / name).write_bytes(data)
    named = hubcard.QUANT_NAME.match(name)
    if named is not None:
        checks = folder / hubcard.REFUSAL_CHECKS_FILE
        record = json.loads(checks.read_text(encoding="utf-8")) if checks.is_file() else {}
        record.setdefault(
            named.group("quant"),
            {"n": 200, "rate": 0.02, "interval": [0.006, 0.065], "route": "llama.cpp", "build": "b13171"},
        )
        checks.write_text(json.dumps(record), encoding="utf-8")


# ---------------------------------------------------------------- the revision and the repo


@pytest.mark.parametrize(
    "value", ["main", "dev", "", REV[:7], REV.upper(), REV + "0", "not-a-commit-at-all-xxxxxxxxxxxxxx"]
)
def test_a_branch_or_short_or_malformed_revision_is_refused_before_the_hub_is_asked(monkeypatch, value):
    calls = stub_hub(monkeypatch, honest_list())
    with pytest.raises(CardRefused, match="is not a full 40 character commit hash"):
        hubcard.parse_gguf_hub(f"{REPO}@{value}")
    assert calls == []


@pytest.mark.parametrize("value", [REPO, f"no-owner@{REV}", f"a/b/c@{REV}", f"a b/c@{REV}"])
def test_a_value_without_an_owner_and_name_or_a_revision_is_refused_with_its_form(value):
    with pytest.raises(CardRefused, match="takes REPO@REVISION"):
        hubcard.parse_gguf_hub(value)


def test_a_full_revision_is_parsed_into_the_repo_and_the_commit():
    assert hubcard.parse_gguf_hub(f"{REPO}@{REV}") == (REPO, REV)


# ---------------------------------------------------------------- reading the Hub's records


def test_the_hub_is_asked_once_for_the_file_list_with_its_metadata_and_a_timeout(monkeypatch):
    seen = {}

    class FakeApi:
        def model_info(self, repo, revision, files_metadata, timeout):
            seen.update(repo=repo, revision=revision, files_metadata=files_metadata, timeout=timeout)
            return honest_list()

    monkeypatch.setattr("huggingface_hub.HfApi", FakeApi)
    records = hubcard.hub_gguf_records(REPO, REV)
    assert seen == {"repo": REPO, "revision": REV, "files_metadata": True, "timeout": hubcard.HUB_TIMEOUT}
    assert records == {Q4: (len(Q4_BYTES), digest(Q4_BYTES)), Q8: (len(Q8_BYTES), digest(Q8_BYTES))}


@pytest.mark.parametrize(
    "error",
    [
        OSError("connection reset by peer"),
        OSError("401 Unauthorized"),
        ValueError("malformed repo"),
        ImportError("no module named huggingface_hub"),
    ],
)
def test_a_hub_that_cannot_be_read_refuses_the_card_with_a_plain_reason(monkeypatch, error):
    stub_hub(monkeypatch, error)
    with pytest.raises(CardRefused, match=f"the Hub did not give the file list for {REPO} at {REV}") as caught:
        hubcard.hub_gguf_records(REPO, REV)
    assert f"({type(error).__name__}: {error})" in str(caught.value)
    assert "check the network, and that the token can read" in str(caught.value)


def test_a_missing_huggingface_hub_module_is_a_plain_refusal(monkeypatch):
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    with pytest.raises(CardRefused, match="the Hub did not give the file list"):
        hubcard.hub_gguf_records(REPO, REV)


def test_the_hub_without_any_gguf_file_refuses_the_card(monkeypatch):
    stub_hub(monkeypatch, file_list(sibling("README.md", 1, None, lfs=False)))
    with pytest.raises(CardRefused, match=r"holds no \.gguf files on the Hub"):
        hubcard.hub_gguf_records(REPO, REV)


def test_a_gguf_with_no_lfs_record_refuses_the_card(monkeypatch):
    stub_hub(monkeypatch, file_list(sibling(Q4, 3, None, lfs=False)))
    with pytest.raises(CardRefused, match=f"{Q4} has no LFS record at {REV}, so its digest cannot be read"):
        hubcard.hub_gguf_records(REPO, REV)


@pytest.mark.parametrize("sha256", ["A" * 64, "a" * 63, "g" * 64, None])
def test_an_lfs_record_without_a_64_hex_sha256_refuses_the_card(monkeypatch, sha256):
    stub_hub(monkeypatch, file_list(sibling(Q4, 3, sha256)))
    with pytest.raises(CardRefused, match=f"{Q4} has no 64 hex sha256 in its LFS record at {REV}"):
        hubcard.hub_gguf_records(REPO, REV)


@pytest.mark.parametrize("size", [None, "3", True, -1])
def test_an_lfs_record_without_a_size_refuses_the_card(monkeypatch, size):
    stub_hub(monkeypatch, file_list(sibling(Q4, size, "a" * 64)))
    with pytest.raises(CardRefused, match=f"{Q4} has no size in its LFS record at {REV}"):
        hubcard.hub_gguf_records(REPO, REV)


def test_every_problem_in_the_file_list_is_named_in_one_refusal(monkeypatch):
    stub_hub(monkeypatch, file_list(sibling(Q4, 3, None, lfs=False), sibling(Q8, 3, "x" * 64)))
    with pytest.raises(CardRefused) as caught:
        hubcard.hub_gguf_records(REPO, REV)
    assert f"{Q4} has no LFS record" in str(caught.value) and f"{Q8} has no 64 hex sha256" in str(caught.value)


def test_a_lfs_record_read_from_a_plain_mapping_is_accepted(monkeypatch):
    entry = SimpleNamespace(rfilename=Q4, size=3, lfs={"size": 3, "sha256": "a" * 64})
    stub_hub(monkeypatch, file_list(entry))
    assert hubcard.hub_gguf_records(REPO, REV) == {Q4: (3, "a" * 64)}


def test_gguf_files_in_a_subfolder_are_not_part_of_the_flat_folder_the_card_describes(monkeypatch):
    stub_hub(monkeypatch, file_list(sibling(f"old/{Q4}", 3, None, lfs=False), sibling(Q8, 3, "a" * 64)))
    assert hubcard.hub_gguf_records(REPO, REV) == {Q8: (3, "a" * 64)}


# ---------------------------------------------------------------- the quantisations from the Hub


def test_with_every_file_on_the_hub_the_digests_come_from_its_records_and_nothing_is_hashed(tmp_path, monkeypatch):
    stub_hub(monkeypatch, honest_list())
    quants = hubcard.gguf_quants(tmp_path, hub=(REPO, REV))
    assert [(q.name, q.quant, q.bytes, q.sha256, q.digest_source) for q in quants] == [
        (Q4, "Q4_K_M", len(Q4_BYTES), digest(Q4_BYTES), REV),
        (Q8, "Q8_0", len(Q8_BYTES), digest(Q8_BYTES), REV),
    ]


def test_a_file_held_locally_is_hashed_and_its_digest_says_so(tmp_path, monkeypatch):
    write(tmp_path, Q4, Q4_BYTES)
    stub_hub(monkeypatch, honest_list())
    quants = {q.name: q for q in hubcard.gguf_quants(tmp_path, hub=(REPO, REV))}
    assert quants[Q4].digest_source == "hashed here" and quants[Q4].sha256 == digest(Q4_BYTES)
    assert quants[Q8].digest_source == REV and quants[Q8].sha256 == digest(Q8_BYTES)


def test_a_mixed_folder_takes_each_file_from_its_own_source(tmp_path, monkeypatch):
    write(tmp_path, Q8, Q8_BYTES)
    stub_hub(monkeypatch, honest_list())
    quants = hubcard.gguf_quants(tmp_path, hub=(REPO, REV))
    assert [(q.name, q.digest_source) for q in quants] == [(Q4, REV), (Q8, "hashed here")]


def test_a_local_file_whose_sha256_differs_from_the_hub_refuses_with_both_digests(tmp_path, monkeypatch):
    other = b"x" * len(Q4_BYTES)
    write(tmp_path, Q4, other)
    stub_hub(monkeypatch, honest_list())
    with pytest.raises(CardRefused) as caught:
        hubcard.gguf_quants(tmp_path, hub=(REPO, REV))
    assert str(caught.value) == (
        f"{Q4} on disk hashes to {digest(other)}, the Hub record at {REV} says {digest(Q4_BYTES)}"
    )


def test_a_local_file_whose_size_differs_from_the_hub_refuses_with_both_sizes(tmp_path, monkeypatch):
    write(tmp_path, Q4, Q4_BYTES + b"!")
    stub_hub(monkeypatch, file_list(sibling(Q4, len(Q4_BYTES), digest(Q4_BYTES + b"!"))))
    with pytest.raises(
        CardRefused, match=f"{Q4} on disk is {len(Q4_BYTES) + 1} bytes, the Hub record at {REV} says {len(Q4_BYTES)}"
    ):
        hubcard.gguf_quants(tmp_path, hub=(REPO, REV))


def test_a_local_file_the_hub_does_not_list_refuses_the_card(tmp_path, monkeypatch):
    write(tmp_path, "Other-Senbonzakura-Q4_K_M.gguf", Q4_BYTES)
    stub_hub(monkeypatch, honest_list())
    with pytest.raises(
        CardRefused,
        match=r"is in .* but not in the Hub record for .* so the card would describe a "
        r"different repo",
    ):
        hubcard.gguf_quants(tmp_path, hub=(REPO, REV))


def test_a_hub_file_with_a_name_that_is_not_a_quantisation_refuses_the_card(monkeypatch):
    stub_hub(monkeypatch, file_list(sibling("model.gguf", 3, "a" * 64)))
    with pytest.raises(CardRefused, match=r"model\.gguf does not end in its quantisation"):
        hubcard.gguf_quants("unused", hub=(REPO, REV))


def test_two_hub_files_with_one_quantisation_refuse_the_card(monkeypatch):
    stub_hub(monkeypatch, file_list(sibling("a-Q4_K_M.gguf", 3, "a" * 64), sibling("b-Q4_K_M.gguf", 3, "b" * 64)))
    with pytest.raises(CardRefused, match="two files with the quantisation Q4_K_M"):
        hubcard.gguf_quants("unused", hub=(REPO, REV))


def test_without_the_hub_the_folder_is_hashed_and_the_hub_is_never_asked(tmp_path, monkeypatch):
    write(tmp_path, Q4, Q4_BYTES)
    calls = stub_hub(monkeypatch, honest_list())
    quants = hubcard.gguf_quants(tmp_path)
    assert quants == (Quant(Q4, "Q4_K_M", len(Q4_BYTES), digest(Q4_BYTES), "hashed here"),)
    assert calls == []


# ---------------------------------------------------------------- the Files table


def _facts(quants, hub_revision=None):
    return Facts(
        base_id="Qwen/Qwen3-1.7B",
        licence="apache-2.0",
        model_type="qwen3",
        experts=0,
        custom_code=False,
        chat_template=True,
        thinking_template=True,
        safetensors=True,
        quants=quants,
        hub_repo=REPO if hub_revision else None,
        hub_revision=hub_revision,
    )


def test_without_the_hub_the_files_table_is_the_table_it_always_was():
    quant = Quant(Q4, "Q4_K_M", 1_107_409_536, "a" * 64)
    assert hubcard._gguf_files_lines(_facts((quant,))) == [
        "## Files",
        "",
        "| File | Quantisation | Size | SHA-256 |",
        "|---|---|---:|---|",
        f"| `{Q4}` | Q4_K_M | 1.11 GB | `{'a' * 64}` |",
        "",
    ]


def test_a_table_with_every_digest_hashed_here_names_the_file_as_the_source_and_has_no_hub_sentence():
    quant = Quant(Q4, "Q4_K_M", 1_107_409_536, "a" * 64, "hashed here")
    lines = hubcard._gguf_files_lines(_facts((quant,), hub_revision=REV))
    assert lines[2] == "| File | Quantisation | Size | SHA-256 | SHA-256 from |"
    assert lines[4] == f"| `{Q4}` | Q4_K_M | 1.11 GB | `{'a' * 64}` | hashed from the file |"
    assert not any("These digests are" in line for line in lines)


def test_a_table_with_every_digest_from_the_hub_names_the_short_revision_and_says_what_the_digests_are():
    quants = (Quant(Q4, "Q4_K_M", 1_107_409_536, "a" * 64, REV), Quant(Q8, "Q8_0", 1_834_426_752, "b" * 64, REV))
    lines = hubcard._gguf_files_lines(_facts(quants, hub_revision=REV))
    assert lines[4] == f"| `{Q4}` | Q4_K_M | 1.11 GB | `{'a' * 64}` | the Hub's LFS record at {REV[:7]} |"
    sentence = (
        f"These digests are the Hub's LFS record for revision {REV[:7]}, not hashed when this card was built; "
        "check a download with sha256sum against this table."
    )
    assert sentence in lines


def test_a_mixed_table_names_each_source_and_has_no_hub_sentence():
    quants = (Quant(Q4, "Q4_K_M", 1, "a" * 64, REV), Quant(Q8, "Q8_0", 1, "b" * 64, "hashed here"))
    lines = hubcard._gguf_files_lines(_facts(quants, hub_revision=REV))
    assert f"| the Hub's LFS record at {REV[:7]} |" in lines[4]
    assert lines[5].endswith("| hashed from the file |")
    assert not any("These digests are" in line for line in lines)


# ---------------------------------------------------------------- the command


def _safetensors_copy(tmp_path):
    target = tmp_path / "edited"
    shutil.copytree(FIXTURES / "qwen3-1.7b", target)
    body = json.dumps({"weight": {"dtype": "BF16", "shape": [2_030_000_000], "data_offsets": [0, 4_060_000_000]}})
    body = body.encode("utf-8")
    (target / "model.safetensors").write_bytes(len(body).to_bytes(8, "little") + body)
    return target


def test_the_command_builds_a_card_from_the_hub_alone_and_writes_the_audit_record(tmp_path, monkeypatch, capsys):
    source = _safetensors_copy(tmp_path)
    gguf = tmp_path / "gguf"
    gguf.mkdir()
    check = {
        "n": 200,
        "rate": 0.02,
        "interval": [0.006, 0.065],
        "route": "llama.cpp",
        "build": "b13171",
        "rendered_sha256": "9ac0847d0c0a943d",
    }
    (gguf / hubcard.REFUSAL_CHECKS_FILE).write_text(json.dumps({"Q4_K_M": check, "Q8_0": check}), encoding="utf-8")
    stub_hub(monkeypatch, honest_list())
    code = hubcard.main(
        ["--from", str(source), "--base-licence", "apache-2.0", "--gguf", str(gguf), "--gguf-hub", f"{REPO}@{REV}"]
    )
    assert code == 0
    text = (gguf / "README.md").read_text(encoding="utf-8")
    assert "| SHA-256 from |" in text and "the Hub's LFS record at 1f2e3d4" in text
    assert "These digests are the Hub's LFS record for revision 1f2e3d4, not hashed when this card was built" in text
    record = json.loads((gguf / hubcard.DIGEST_RECORD_FILE).read_text(encoding="utf-8"))
    assert record["repo"] == REPO and record["revision"] == REV
    assert [(entry["name"], entry["source"]) for entry in record["files"]] == [(Q4, REV), (Q8, REV)]
    out = capsys.readouterr().out
    assert f"wrote {gguf / 'README.md'}" in out and f"wrote {gguf / hubcard.DIGEST_RECORD_FILE}" in out


def test_the_command_refuses_a_local_file_that_differs_from_the_hub_with_exit_two(tmp_path, monkeypatch, capsys):
    source = _safetensors_copy(tmp_path)
    gguf = tmp_path / "gguf"
    gguf.mkdir()
    write(gguf, Q4, b"not the published file")
    stub_hub(monkeypatch, honest_list())
    code = hubcard.main(
        ["--from", str(source), "--base-licence", "apache-2.0", "--gguf", str(gguf), "--gguf-hub", f"{REPO}@{REV}"]
    )
    assert code == 2
    assert "card refused: " + f"{Q4} on disk hashes to" in capsys.readouterr().err
    assert not (gguf / "README.md").exists() and not (gguf / hubcard.DIGEST_RECORD_FILE).exists()


def test_the_command_refuses_a_branch_name_with_exit_two_before_the_hub_is_asked(tmp_path, monkeypatch, capsys):
    source = _safetensors_copy(tmp_path)
    gguf = tmp_path / "gguf"
    gguf.mkdir()
    calls = stub_hub(monkeypatch, honest_list())
    code = hubcard.main(
        ["--from", str(source), "--base-licence", "apache-2.0", "--gguf", str(gguf), "--gguf-hub", f"{REPO}@main"]
    )
    assert code == 2
    assert "card refused: 'main' is not a full 40 character commit hash" in capsys.readouterr().err
    assert calls == []


def test_the_hub_flag_without_the_gguf_folder_refuses_rather_than_writing_the_plain_card(tmp_path, capsys):
    source = _safetensors_copy(tmp_path)
    code = hubcard.main(["--from", str(source), "--base-licence", "apache-2.0", "--gguf-hub", f"{REPO}@{REV}"])
    assert code == 2
    assert "card refused: --gguf-hub names the GGUF files' digests, so it needs --gguf" in capsys.readouterr().err
