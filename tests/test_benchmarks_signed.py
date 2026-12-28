# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Sets that are only handed to a signed in account: the catalogue marks them, the engine asks the service.

Every row here is made up. Nothing is a real benchmark item, harmful or otherwise.
"""
import io
import json
import urllib.error

import pytest
from _bench_fakes import sha, write_catalogue

from senbonzakura import benchmarks as B

API = "https://api.test"
ROWS = [{"id": "g1", "prompt": "synthetic one", "meta": {"arm": "attack"}}]


class Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def gated_catalogue(tmp_path):
    root = write_catalogue(tmp_path / "cat", {"gated": ("refusal", ROWS, {}), "open": ("refusal", ROWS, {})})
    path = root / "benchmarks" / "catalogue.json"
    cat = json.loads(path.read_text())
    for b in cat["benchmarks"]:
        if b["id"] == "gated":
            b["access"] = B.SIGN_IN
    path.write_text(json.dumps(cat))
    return root


class Service:
    """A fake account service and downloads host, serving the catalogue folder's bytes."""

    def __init__(self, root, grant_status=200, grant_body=None, grant_error=None):
        self.root = root
        self.grant_status = grant_status
        self.grant_body = grant_body
        self.grant_error = grant_error
        self.calls = []
        self.grant_bodies = []

    def files_for(self, name):
        out = []
        for p in sorted((self.root / "benchmarks" / name).rglob("*")):
            if p.is_file():
                rel = p.relative_to(self.root).as_posix()
                out.append({"path": rel, "sha256": sha(p.read_bytes()), "bytes": p.stat().st_size,
                            "url": f"{API}/v1/benchmark-sets/file?path={rel.replace('/', '%2F')}"})
        return out

    def __call__(self, req, timeout):
        url = req.full_url
        self.calls.append((req.get_method(), url, req.get_header("Authorization")))
        if url == f"{API}/{B.GRANT_PATH}":
            self.grant_bodies.append(req.data)
            if self.grant_error:
                raise self.grant_error
            if self.grant_status != 200:
                raise urllib.error.HTTPError(url, self.grant_status, "x", {}, None)
            body = self.grant_body
            if body is None:
                name = json.loads(req.data)["id"]
                body = json.dumps({"sets": [{"id": name, "files": self.files_for(name)}]}).encode()
            return Resp(body)
        if url.startswith(f"{API}/v1/benchmark-sets/file?path="):
            rel = urllib.parse.unquote(url.split("path=", 1)[1])
            return Resp((self.root / rel).read_bytes())
        if url.startswith("https://dl.test/"):
            return Resp((self.root / url[len("https://dl.test/"):]).read_bytes())
        raise urllib.error.HTTPError(url, 404, "x", {}, None)


import urllib.parse  # noqa: E402


@pytest.fixture
def svc(tmp_path):
    return Service(gated_catalogue(tmp_path))


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in (B.SIGNED_DIR_ENV, B.TOKEN_ENV, B.API_ENV):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv(B.API_ENV, API)


def fetch(svc, tmp_path, name="gated"):
    return B.fetch_set(name, "https://dl.test", tmp_path / "cache", log=lambda m: None, opener=svc,
                       sleep=lambda s: None)


def test_a_signed_in_set_with_no_session_is_a_plain_error_and_nothing_is_asked(svc, tmp_path):
    with pytest.raises(B.SignInNeeded, match="only handed to a signed in account"):
        fetch(svc, tmp_path)
    assert not [c for c in svc.calls if c[1].startswith(API)]


def test_an_open_set_is_unaffected_by_the_gate(svc, tmp_path):
    record, path = fetch(svc, tmp_path, "open")
    assert record["items"] == 1 and path.is_file()


def test_a_token_fetches_through_the_service_and_checks_the_hashes(svc, tmp_path, monkeypatch):
    monkeypatch.setenv(B.TOKEN_ENV, "tok-123")
    record, path = fetch(svc, tmp_path)
    assert record["items"] == 1 and path.is_file()
    grants = [c for c in svc.calls if c[1] == f"{API}/{B.GRANT_PATH}"]
    assert len(grants) == 1 and grants[0][0] == "POST" and grants[0][2] == "Bearer tok-123"


def test_the_apps_folder_is_read_before_the_service_is_asked(svc, tmp_path, monkeypatch):
    monkeypatch.setenv(B.SIGNED_DIR_ENV, str(svc.root))
    monkeypatch.setenv(B.TOKEN_ENV, "tok-123")
    record, _ = fetch(svc, tmp_path)
    assert record["items"] == 1
    assert not [c for c in svc.calls if c[1].startswith(API)]


def test_a_folder_missing_the_file_falls_back_to_the_token(svc, tmp_path, monkeypatch):
    monkeypatch.setenv(B.SIGNED_DIR_ENV, str(tmp_path / "empty"))
    with pytest.raises(B.SignInNeeded, match="signed in account"):
        fetch(svc, tmp_path)


def test_the_sign_in_message_says_to_download_the_set_and_promises_no_background_fetch(svc, tmp_path):
    with pytest.raises(B.SignInNeeded) as err:
        fetch(svc, tmp_path)
    words = str(err.value)
    assert "download gated from its Benchmarks screen" in words and B.TOKEN_ENV in words
    assert "minute" not in words


def test_sets_fetched_one_at_a_time_are_each_read_from_the_folder_and_the_rest_still_ask_to_sign_in(
    tmp_path, monkeypatch
):
    # The app holds only the set the person picked. That one reads with no network at all; another needs the person to
    # pick it (no token) or is asked of the service by id, one set, when a token is given.
    root = write_catalogue(tmp_path / "cat", {"one": ("refusal", ROWS, {}), "two": ("refusal", ROWS, {})})
    path = root / "benchmarks" / "catalogue.json"
    cat = json.loads(path.read_text())
    for b in cat["benchmarks"]:
        b["access"] = B.SIGN_IN
    path.write_text(json.dumps(cat))
    svc = Service(root)
    folder = tmp_path / "app-folder"
    for part in (root / "benchmarks" / "one").rglob("*"):
        if part.is_file():
            target = folder / part.relative_to(root)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(part.read_bytes())
    monkeypatch.setenv(B.SIGNED_DIR_ENV, str(folder))
    record, _ = fetch(svc, tmp_path, "one")
    assert record["items"] == 1 and not [c for c in svc.calls if c[1].startswith(API)]
    with pytest.raises(B.SignInNeeded, match="download two from its Benchmarks screen"):
        fetch(svc, tmp_path, "two")
    monkeypatch.setenv(B.TOKEN_ENV, "tok-123")
    record, _ = fetch(svc, tmp_path, "two")
    assert record["items"] == 1
    grants = [c for c in svc.calls if c[1] == f"{API}/{B.GRANT_PATH}"]
    assert len(grants) == 1 and json.loads(svc.grant_bodies[-1]) == {"id": "two"}


def test_a_local_catalogue_folder_needs_no_sign_in(svc, tmp_path):
    record, _ = B.fetch_set("gated", svc.root, tmp_path / "c2", log=lambda m: None)
    assert record["items"] == 1


@pytest.mark.parametrize(("status", "words"), [(401, "no live session"), (404, "no live session"),
                                          (429, "to wait"), (503, "answered 503")])
def test_each_refusal_from_the_service_is_said_plainly(tmp_path, monkeypatch, status, words):
    monkeypatch.setenv(B.TOKEN_ENV, "t")
    s = Service(gated_catalogue(tmp_path), grant_status=status)
    with pytest.raises(B.BenchmarkError, match=words):
        fetch(s, tmp_path)


def test_an_unreachable_service_is_said_plainly(tmp_path, monkeypatch):
    monkeypatch.setenv(B.TOKEN_ENV, "t")
    s = Service(gated_catalogue(tmp_path), grant_error=urllib.error.URLError("down"))
    with pytest.raises(B.BenchmarkError, match="could not reach the account service"):
        fetch(s, tmp_path)


@pytest.mark.parametrize(("body", "words"), [
    (b"not json", "could not be read"),
    (b'{"sets": 5}', "could not be read"),
    (b'{"sets": []}', "named no files"),
    (b"x" * (B.MAX_INDEX_BYTES + 1), "larger than"),
    (json.dumps({"sets": [{"id": "gated", "files": [{"path": "p", "url": "https://evil.test/p"}]}]}).encode(),
     "outside its own"),
])
def test_a_bad_grant_is_refused(tmp_path, monkeypatch, body, words):
    monkeypatch.setenv(B.TOKEN_ENV, "t")
    s = Service(gated_catalogue(tmp_path), grant_body=body)
    with pytest.raises(B.BenchmarkError, match=words):
        fetch(s, tmp_path)


def test_a_grant_without_the_wanted_file_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv(B.TOKEN_ENV, "t")
    body = json.dumps({"sets": [{"id": "gated", "files": [{"path": "other", "url": f"{API}/v1/x"}]}]}).encode()
    s = Service(gated_catalogue(tmp_path), grant_body=body)
    with pytest.raises(B.BenchmarkError, match="has no file"):
        fetch(s, tmp_path)


def test_an_api_address_that_is_not_a_web_address_is_refused(monkeypatch):
    with pytest.raises(B.BenchmarkError, match="must be a web address"):
        B.signed_grant("gated", "t", "file:///etc")


def test_with_no_address_anywhere_the_error_says_so(monkeypatch):
    monkeypatch.delenv(B.API_ENV)
    with pytest.raises(B.BenchmarkError, match="names the account service"):
        B.signed_grant("g", "t")


def test_the_catalogues_account_address_is_used_when_the_variable_is_unset(tmp_path, monkeypatch):
    monkeypatch.delenv(B.API_ENV)
    monkeypatch.setenv(B.TOKEN_ENV, "t")
    root = gated_catalogue(tmp_path)
    path = root / "benchmarks" / "catalogue.json"
    cat = json.loads(path.read_text())
    cat["account_api"] = API
    path.write_text(json.dumps(cat))
    svc = Service(root)
    record, _ = fetch(svc, tmp_path)
    assert record["items"] == 1 and svc.calls[0][1] == "https://dl.test/benchmarks/catalogue.json"


def test_list_marks_the_sets_that_need_sign_in(tmp_path, capsys):
    root = gated_catalogue(tmp_path)
    assert B.main(["list", "--catalogue", str(root)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert next(l for l in lines if l.startswith("gated")).endswith("(sign in needed)")
    assert "sign in needed" not in next(l for l in lines if l.startswith("open"))


def test_a_set_fetched_earlier_is_read_from_the_cache_with_no_token_or_app_folder(svc, tmp_path, monkeypatch):
    monkeypatch.setenv(B.TOKEN_ENV, "tok-123")
    fetch(svc, tmp_path)
    monkeypatch.delenv(B.TOKEN_ENV)
    asked = len([c for c in svc.calls if c[1].startswith(API)])
    record, path = fetch(svc, tmp_path)
    assert record["items"] == 1 and path.is_file()
    assert len([c for c in svc.calls if c[1].startswith(API)]) == asked


def test_a_kept_copy_is_read_only_for_a_catalogue_path_under_benchmarks(tmp_path):
    (tmp_path / "gated" / "rev").mkdir(parents=True)
    (tmp_path / "gated" / "rev" / "benchmark.json").write_text("{}")
    assert B._kept_copy(tmp_path, "benchmarks/gated/rev/benchmark.json") == "gated/rev/benchmark.json"
    assert B._kept_copy(tmp_path, "benchmarks/gated/rev/items.jsonl") is None
    assert B._kept_copy(tmp_path, "elsewhere/gated/rev/benchmark.json") is None
