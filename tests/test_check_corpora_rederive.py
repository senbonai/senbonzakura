# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Tests for tools/ci/check_corpora_rederive.py, offline.

Nothing here touches the network. A fake opener stands in for the pinned host, and a folder of
fixture sources stands in for the upstream files. The registry and the extractor are replaced with a
two-source toy, so the tests exercise the real verification, derivation, packing and comparison code
without depending on the real corpora. One test runs against the real pinned sources in the local
build cache and fails, with the reason, where that cache is absent.
"""
import hashlib
import importlib.util
import io
import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import artefacts
import pytest

from senbonzakura import bundled, corpora, corporabuild

_CHECK = Path(__file__).resolve().parents[1] / "tools" / "ci" / "check_corpora_rederive.py"
_SPEC = importlib.util.spec_from_file_location("check_corpora_rederive", _CHECK)
rd = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(rd)


@dataclass
class FakeCorpus:
    key: str
    upstream: str
    commit: str
    path: str
    rows: int
    keep_where: str = "fixture"


S1_BYTES = b"p1\np2\n"
S2_BYTES = b"q1\nq2\nq3\n"
S1 = ("org/repo", "aaaaaaaaaaaa1111", "data/one.csv")
S2 = ("org/other", "bbbbbbbbbbbb2222", "x/three.csv")
URL_S1 = "https://raw.githubusercontent.com/org/repo/aaaaaaaaaaaa1111/data/one.csv"
URL_S2 = "https://raw.githubusercontent.com/org/other/bbbbbbbbbbbb2222/x/three.csv"


def _corpora(three_rows=3):
    return {
        "one": FakeCorpus("one", *S1, rows=2),
        "two": FakeCorpus("two", *S1, rows=1),
        "three": FakeCorpus("three", *S2, rows=three_rows),
    }


def _key(src):
    upstream, commit, path = src
    return f"{upstream}@{commit}:{path}"


def _pin(data):
    return {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def _payload_pin(raw):
    return {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}


def _expected_raw():
    return corporabuild.assemble({"one": ["p1", "p2"], "two": ["p1"], "three": ["q1", "q2", "q3"]})


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A registry of two sources, their folder copies, and pins and a blob that agree with them."""
    monkeypatch.setattr(corpora, "CORPORA", _corpora())
    monkeypatch.setattr(corpora, "extract", lambda raw, c: raw.decode("utf-8").splitlines()[: c.rows])
    monkeypatch.setattr(corpora, "notices", lambda: "fixture notices")
    sources = tmp_path / "sources"
    sources.mkdir()
    (sources / "aaaaaaaaaaaa-one.csv").write_bytes(S1_BYTES)
    (sources / "bbbbbbbbbbbb-three.csv").write_bytes(S2_BYTES)
    raw = _expected_raw()
    pins = {"schema": "senbonzakura-corpora-pins/1",
            "files": {_key(S1): _pin(S1_BYTES), _key(S2): _pin(S2_BYTES)},
            "payload": _payload_pin(raw)}
    blob = tmp_path / "corpora.bin"
    blob.write_bytes(bundled.pack(raw))
    return {"sources": sources, "pins": pins, "blob": blob, "raw": raw, "tmp": tmp_path}


def _fake_opener(served):
    """An opener that serves `served[url]` and records every URL it was asked for."""
    calls = []

    def opener(url, timeout=None):
        calls.append((url, timeout))
        if url not in served:
            raise urllib.error.URLError(f"no such fixture {url}")
        return io.BytesIO(served[url])

    opener.calls = calls
    return opener


# ── the pass path ────────────────────────────────────────────────────────────────

def test_a_clean_world_reproduces_its_blob_byte_for_byte(world):
    assert rd.problems(world["pins"], world["blob"], sources_dir=world["sources"]) == []


def test_fetching_from_the_pinned_urls_reproduces_the_blob(world):
    opener = _fake_opener({URL_S1: S1_BYTES, URL_S2: S2_BYTES})
    assert rd.problems(world["pins"], world["blob"], opener=opener) == []
    assert [url for url, _ in opener.calls] == [URL_S1, URL_S2], "one fetch per distinct source"


def require_real_sources(cache, names, allow_missing=False):
    """Fails loudly, with the reason, unless every pinned source is in the cache.

    A missing cache is a failure and never a skip. A skip let a gate pass without checking the corpora
    against its pinned bytes, and whether that happened depended on what an earlier run had left in the cache.

    The one way to skip is the `--allow-missing-model-cache` flag, the same opt-out the real-model proofs take.
    The workflow rows that have no network pass it on their command line, so what they leave unproved is named
    there and not hidden in an empty cache. Only a cache with nothing in it is skipped under the flag: a
    cache holding some of the sources is a broken fetch, and that still fails.
    """
    state, missing = artefacts.rederive_sources(cache, names)
    if state == artefacts.ABSENT and allow_missing:
        pytest.skip(f"none of the {len(names)} pinned corpus sources is in the build cache at {cache}; skipped "
                    f"because --allow-missing-model-cache was passed. Fetch them with `senbonzakura corpora`.")
    if state == artefacts.ABSENT:
        pytest.fail(f"none of the {len(names)} pinned corpus sources is in the local build cache at {cache}, so "
                    f"the corpora cannot be re-derived here. Fetch them with `python -m senbonzakura corpora` (it needs "
                    f"the GitHub CLI and network access), then run this test again.", pytrace=False)
    if state == artefacts.PARTIAL:
        pytest.fail(f"the local build cache at {cache} holds some pinned sources but not {len(missing)} of "
                    f"{len(names)}: {', '.join(missing)}. A partial cache cannot prove the blob; rebuild it "
                    f"with `senbonzakura corpora`.", pytrace=False)


def test_the_real_pinned_sources_reproduce_the_pinned_payload_and_the_supplied_blob(request):
    """The one test against the real corpus. It needs every pinned source in the build cache, and fails without them.

    The blob is not committed any more: the desktop app carries it. So this re-derives the payload and compares it
    with the committed pins, and compares the fresh pack byte for byte with the blob in the folder the engine reads,
    which is the app's copy when SENBONZAKURA_DATA_DIR supplies it, whenever one is there.
    """
    cache = corporabuild.CACHE
    names = sorted({f"{c.commit[:12]}-{Path(c.path).name}" for c in corpora.CORPORA.values()})
    require_real_sources(cache, names, request.config.getoption("--allow-missing-model-cache"))
    found = Path(bundled.data_path()).parent / corpora.CORPORA_BLOB
    pins = json.loads(corporabuild.PINS.read_text(encoding="utf-8"))
    # The blob is compared only where one is present: it is not in this repository.
    assert rd.problems(pins, found if found.is_file() else None, sources_dir=cache) == []


def test_a_missing_cache_fails_with_the_reason_and_never_skips(tmp_path):
    names = ["000000000000-example.csv", "111111111111-other.csv"]
    with pytest.raises(pytest.fail.Exception) as info:
        require_real_sources(tmp_path, names)
    message = str(info.value)
    assert "none of the 2 pinned corpus sources" in message
    assert "senbonzakura corpora" in message
    assert "skip" not in message.lower()


def test_the_opt_out_skips_an_empty_cache_and_says_so(tmp_path):
    with pytest.raises(pytest.skip.Exception) as info:
        require_real_sources(tmp_path, ["000000000000-example.csv"], allow_missing=True)
    assert "--allow-missing-model-cache" in str(info.value)


def test_the_opt_out_still_fails_a_cache_holding_only_some_sources(tmp_path):
    (tmp_path / "000000000000-example.csv").write_bytes(b"x")
    with pytest.raises(pytest.fail.Exception) as info:
        require_real_sources(tmp_path, ["000000000000-example.csv", "111111111111-other.csv"], allow_missing=True)
    assert "holds some pinned sources" in str(info.value)


# ── the blob and the pins do not describe the sources ─────────────────────────────

def test_a_blob_packed_from_other_prompts_is_refused_by_its_bytes(world):
    world["blob"].write_bytes(bundled.pack(b"some other payload"))
    reasons = rd.problems(world["pins"], world["blob"], sources_dir=world["sources"])
    assert len(reasons) == 1 and "was not built from these sources" in reasons[0]


def test_a_stale_payload_pin_is_refused(world):
    world["pins"]["payload"] = {"sha256": "0" * 64, "bytes": 1}
    reasons = rd.problems(world["pins"], world["blob"], sources_dir=world["sources"])
    assert any("a fresh build gives payload sha256" in r for r in reasons)


def test_pins_without_a_payload_hash_are_refused(world):
    del world["pins"]["payload"]
    reasons = rd.problems(world["pins"], world["blob"], sources_dir=world["sources"])
    assert any("record no payload hash" in r for r in reasons)


def test_with_no_blob_the_payload_is_compared_with_its_pin_alone(world):
    assert rd.problems(world["pins"], None, sources_dir=world["sources"]) == []
    world["pins"]["payload"] = {"sha256": "0" * 64, "bytes": 1}
    reasons = rd.problems(world["pins"], None, sources_dir=world["sources"])
    assert len(reasons) == 1 and "a fresh build gives payload sha256" in reasons[0]


def test_main_with_no_blob_says_it_compared_the_pin_alone(world, monkeypatch, capsys):
    pins_file = world["tmp"] / "pins.json"
    pins_file.write_text(json.dumps(world["pins"]), encoding="utf-8")
    monkeypatch.setattr(corporabuild, "PINS", pins_file)
    empty = world["tmp"] / "empty"
    empty.mkdir()
    monkeypatch.setattr(bundled, "data_path", lambda: empty / "default-track.bin")
    assert rd.main(["--sources", str(world["sources"])]) == 0
    assert "no packed blob" in capsys.readouterr().out


def test_a_missing_blob_is_reported_and_not_silently_passed(world):
    reasons = rd.problems(world["pins"], world["tmp"] / "absent.bin", sources_dir=world["sources"])
    assert len(reasons) == 1 and "could not be read" in reasons[0]


def test_a_source_whose_bytes_drifted_fails_closed_before_any_derivation(world, monkeypatch):
    (world["sources"] / "aaaaaaaaaaaa-one.csv").write_bytes(b"tampered\n")
    monkeypatch.setattr(corpora, "extract", lambda raw, c: pytest.fail("derived from an unverified source"))
    reasons = rd.problems(world["pins"], world["blob"], sources_dir=world["sources"])
    assert len(reasons) == 1 and "sha256 is" in reasons[0] and "investigate" in reasons[0]


def test_a_source_with_no_pin_fails_closed(world):
    del world["pins"]["files"][_key(S2)]
    reasons = rd.problems(world["pins"], world["blob"], sources_dir=world["sources"])
    assert len(reasons) == 1 and "has no pinned sha256" in reasons[0]


def test_a_registry_asking_for_more_rows_than_the_source_has_fails_the_count(world, monkeypatch):
    monkeypatch.setattr(corpora, "CORPORA", _corpora(three_rows=5))
    reasons = rd.problems(world["pins"], world["blob"], sources_dir=world["sources"])
    assert len(reasons) == 1 and "extracted 3 prompts" in reasons[0]


# ── fetching: only the pinned host, bounded in time and size ──────────────────────

def test_fetch_refuses_any_host_other_than_the_pinned_one_without_opening_it(monkeypatch):
    opener = _fake_opener({})
    with pytest.raises(rd.SourceError, match="the only source host"):
        rd.fetch("https://example.org/x.csv", opener=opener)
    assert opener.calls == [], "a refused URL must never be opened"


def test_fetch_refuses_plain_http_even_on_the_pinned_host():
    with pytest.raises(rd.SourceError, match="the only source host"):
        rd.fetch(URL_S1.replace("https://", "http://"), opener=_fake_opener({}))


def test_a_redirect_to_another_host_is_refused():
    handler = rd._PinnedHostsOnly()
    req = urllib.request.Request(URL_S1)
    with pytest.raises(rd.SourceError, match="not a pinned source host"):
        handler.redirect_request(req, None, 302, "Found", {}, "https://evil.example/x.csv")


def test_a_redirect_within_the_pinned_host_is_followed():
    handler = rd._PinnedHostsOnly()
    req = urllib.request.Request(URL_S1)
    follow = handler.redirect_request(req, None, 302, "Found", {}, URL_S2)
    assert follow is not None and follow.full_url == URL_S2


def test_fetch_passes_the_timeout_through_and_returns_the_bytes():
    opener = _fake_opener({URL_S1: S1_BYTES})
    assert rd.fetch(URL_S1, timeout=7.5, opener=opener) == S1_BYTES
    assert opener.calls == [(URL_S1, 7.5)]


def test_fetch_stops_at_the_size_cap_and_says_why():
    opener = _fake_opener({URL_S1: b"x" * 200})
    with pytest.raises(rd.SourceError, match="larger than 100 bytes"):
        rd.fetch(URL_S1, max_bytes=100, opener=opener)


def test_fetch_reports_a_network_failure_as_a_source_error():
    def failing(url, timeout=None):
        raise urllib.error.URLError("name resolution failed")

    with pytest.raises(rd.SourceError, match="could not fetch"):
        rd.fetch(URL_S1, opener=failing)


def test_a_timeout_is_reported_as_a_source_error():
    def slow(url, timeout=None):
        raise TimeoutError("timed out")

    with pytest.raises(rd.SourceError, match="could not fetch"):
        rd.fetch(URL_S1, opener=slow)


# ── verifying and loading a source ────────────────────────────────────────────────

def test_verify_accepts_bytes_that_match_their_pin():
    files = {"k": _pin(b"abc")}
    assert rd.verify(b"abc", "k", files) == b"abc"


def test_verify_refuses_bytes_whose_length_disagrees_with_a_matching_hash():
    files = {"k": {"sha256": hashlib.sha256(b"abc").hexdigest(), "bytes": 99}}
    with pytest.raises(rd.SourceError, match="investigate"):
        rd.verify(b"abc", "k", files)


def test_verify_refuses_a_pin_that_is_not_an_object():
    with pytest.raises(rd.SourceError, match="has no pinned sha256"):
        rd.verify(b"abc", "k", {"k": "not a pin"})


def test_a_local_source_over_the_cap_is_refused(world):
    with pytest.raises(rd.SourceError, match="larger than 4 bytes"):
        rd.load_source(_corpora()["one"], world["pins"]["files"], sources_dir=world["sources"],
                       max_bytes=4)


def test_a_missing_local_source_says_which_file_it_wanted(world):
    with pytest.raises(rd.SourceError, match="could not read"):
        rd.load_source(_corpora()["one"], world["pins"]["files"], sources_dir=world["tmp"] / "empty")


# ── the command line ──────────────────────────────────────────────────────────────

def test_main_passes_on_a_fixture_folder_and_fails_on_a_tampered_blob(world, monkeypatch, capsys):
    pins_file = world["tmp"] / "pins.json"
    pins_file.write_text(json.dumps(world["pins"]), encoding="utf-8")
    monkeypatch.setattr(corporabuild, "PINS", pins_file)
    monkeypatch.setattr(bundled, "data_path", lambda: world["tmp"] / "default-track.bin")
    blob_name = world["tmp"] / corpora.CORPORA_BLOB
    blob_name.write_bytes(world["blob"].read_bytes())

    assert rd.main(["--sources", str(world["sources"])]) == 0
    assert "and the blob at" in capsys.readouterr().out

    blob_name.write_bytes(bundled.pack(b"tampered"))
    assert rd.main(["--sources", str(world["sources"])]) == 1
    assert "check_corpora_rederive: a fresh pack" in capsys.readouterr().err


def test_main_fails_when_the_pins_file_cannot_be_read(monkeypatch, tmp_path, capsys):
    bad = tmp_path / "pins.json"
    bad.write_text("{not json", encoding="utf-8")
    monkeypatch.setattr(corporabuild, "PINS", bad)
    assert rd.main(["--sources", str(tmp_path)]) == 1
    assert "the pins file could not be read" in capsys.readouterr().err
