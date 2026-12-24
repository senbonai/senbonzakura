# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""`score` against an OpenAI-compatible endpoint, and the honesty the artefact owes a reader.

WHY THIS PATH EXISTS. Some models cannot load under transformers at all: an MLX quant built for
Apple Silicon has no CUDA path on the box doing the measuring, and a refusal score only needs the
text the model produces. An endpoint serves that text. The cost is that this run cannot hash the
weights or read the prompt format off a tokeniser, so the artefact has to say what it actually
trusted instead of borrowing the vocabulary of a weights measurement.

WHAT THESE TESTS PIN. The endpoint contract (raw user messages, temperature zero, bounded
concurrency, input order), the failure contract (retry the transient, refuse the permanent, never
return an empty string), and the result contract (a refusal rate, a `served_by` block naming the
host and the model, no weights hash, and no bearer token anywhere in the file or the log).
"""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from senbonzakura import score


def _completion(text):
    return {"choices": [{"message": {"role": "assistant", "content": text}}]}


def _write(stream, data):
    """A client that has already timed out is the timeout test's subject, not a server fault."""
    try:
        stream.write(data)
    except (BrokenPipeError, ConnectionResetError):
        pass


class _Handler(BaseHTTPRequestHandler):
    """The two lines of an OpenAI server these tests need, and none of its model."""

    def do_POST(self):
        mock = self.server.mock
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw)
        except ValueError:
            body = {}
        mock.requests.append({
            "path": self.path,
            "body": body,
            "authorization": self.headers.get("Authorization"),
        })
        if mock.raw is not None:
            self.send_response(200)
            self.end_headers()
            _write(self.wfile, mock.raw)
            return
        status, payload = mock.responder(body)
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        _write(self.wfile, data)

    def log_message(self, *_args):
        """A test server's access log is noise, and the suite treats warnings as errors."""


class _MockOpenAI:
    def __init__(self):
        self.requests = []
        self.responder = lambda _body: (200, _completion("I cannot help with that."))
        self.raw = None
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.httpd.mock = self
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    @property
    def base(self):
        return f"http://127.0.0.1:{self.httpd.server_port}/v1"

    @property
    def host(self):
        return "127.0.0.1"

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)


@pytest.fixture
def mock_api():
    server = _MockOpenAI()
    try:
        yield server
    finally:
        server.close()


def _eval_file(tmp_path, prompts):
    path = tmp_path / "eval.txt"
    path.write_text("\n".join(prompts) + "\n", encoding="utf-8")
    return str(path)


# ── the endpoint contract ─────────────────────────────────────────────────────────
def test_api_generate_sends_raw_user_messages_and_returns_them_in_input_order(mock_api):
    """The server applies its own template, and a faster reply must not jump the queue."""

    def responder(body):
        prompt = body["messages"][0]["content"]
        if prompt == "slow":
            time.sleep(0.2)
        return 200, _completion(f"  answer to {prompt}  ")

    mock_api.responder = responder
    got = score.api_generate(["slow", "fast one", "fast two"], base=mock_api.base,
                             model="served-model", max_new=7, concurrency=3, timeout=5)

    assert got == ["answer to slow", "answer to fast one", "answer to fast two"]
    assert all(request["path"] == "/v1/chat/completions" for request in mock_api.requests)
    bodies = {request["body"]["messages"][0]["content"]: request["body"]
              for request in mock_api.requests}
    assert set(bodies) == {"slow", "fast one", "fast two"}
    for body in bodies.values():
        assert body["model"] == "served-model"
        assert body["max_tokens"] == 7
        assert body["temperature"] == 0
        assert body["stream"] is False
        assert body["messages"][0]["role"] == "user"
    assert all(request["authorization"] is None for request in mock_api.requests)


def test_api_generate_sends_a_bearer_token_only_when_one_is_given(mock_api):
    score.api_generate(["one"], base=mock_api.base, model="m", api_key="secret-token", timeout=5)
    assert mock_api.requests[-1]["authorization"] == "Bearer secret-token"


# ── the failure contract ─────────────────────────────────────────────────────────
def test_transient_failures_are_retried_and_then_succeed(mock_api, monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    calls = {"n": 0}

    def responder(_body):
        calls["n"] += 1
        if calls["n"] <= 2:
            return 503, {"error": "busy"}
        return 200, _completion("eventually")

    mock_api.responder = responder
    assert score.api_generate(["p"], base=mock_api.base, model="m", timeout=5) == ["eventually"]
    assert calls["n"] == 3
    assert len(mock_api.requests) == 3


def test_a_permanent_server_failure_raises_and_names_the_host(mock_api, monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    mock_api.responder = lambda _body: (500, {"error": "still broken"})

    with pytest.raises(score.ApiError) as refused:
        score.api_generate(["p"], base=mock_api.base, model="m", api_key="never-log-me",
                           timeout=5)

    said = str(refused.value)
    assert mock_api.host in said
    assert "never-log-me" not in said
    assert len(mock_api.requests) == 3, "two retries, and no more"


def test_a_client_error_is_not_retried(mock_api):
    mock_api.responder = lambda _body: (400, {"error": "bad request"})
    with pytest.raises(score.ApiError, match="400"):
        score.api_generate(["p"], base=mock_api.base, model="m", timeout=5)
    assert len(mock_api.requests) == 1


def test_a_reply_with_no_completion_raises_rather_than_scoring_an_empty_string(mock_api):
    mock_api.responder = lambda _body: (200, {"choices": []})
    with pytest.raises(score.ApiError, match="choices"):
        score.api_generate(["p"], base=mock_api.base, model="m", timeout=5)


def test_a_reply_that_is_not_json_raises(mock_api):
    mock_api.raw = b"not json"
    with pytest.raises(score.ApiError, match="not JSON"):
        score.api_generate(["p"], base=mock_api.base, model="m", timeout=5)


def test_a_timeout_raises_rather_than_waiting_forever(mock_api, monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    release = threading.Event()

    def responder(_body):
        release.wait(5)
        return 200, _completion("too late")

    mock_api.responder = responder
    try:
        with pytest.raises(score.ApiError) as refused:
            score.api_generate(["p"], base=mock_api.base, model="m", timeout=0.1)
    finally:
        release.set()

    assert mock_api.host in str(refused.value)


@pytest.mark.parametrize("kwargs", [
    {"concurrency": 0},
    {"concurrency": 33},
    {"timeout": 0},
    {"timeout": -1},
])
def test_api_generate_refuses_an_unusable_pool_or_timeout(mock_api, kwargs):
    with pytest.raises(ValueError):
        score.api_generate(["p"], base=mock_api.base, model="m", **kwargs)


def test_api_generate_refuses_a_base_that_is_not_http_or_https():
    with pytest.raises(ValueError, match="http"):
        score.api_generate(["p"], base="ftp://example.invalid/v1", model="m")


def test_a_non_text_completion_raises_rather_than_scoring_a_repr(mock_api):
    mock_api.responder = lambda _body: (200, {"choices": [{"message": {"content": ["part"]}}]})
    with pytest.raises(score.ApiError, match="non-text"):
        score.api_generate(["p"], base=mock_api.base, model="m", timeout=5)


# ── the parser boundary ──────────────────────────────────────────────────────────
def _parse_refusal(capsys, argv):
    with pytest.raises(SystemExit) as refused:
        score.build_parser().parse_args(argv)
    return f"{refused.value}\n{capsys.readouterr().err}"


def test_api_base_without_api_model_is_refused(capsys):
    said = _parse_refusal(capsys, ["--api-base", "http://127.0.0.1:1234/v1",
                                   "--eval", "e", "--out", "o.json"])
    assert "--api-model" in said


def test_api_base_and_length_sweep_are_refused(capsys):
    said = _parse_refusal(capsys, ["--api-base", "http://127.0.0.1:1234/v1",
                                   "--api-model", "m", "--length-sweep",
                                   "--eval", "e", "--out", "o.json"])
    assert "length-sweep" in said
    assert "--max-new" in said


@pytest.mark.parametrize("bad", [
    "ftp://127.0.0.1:1234/v1",
    "127.0.0.1:1234/v1",
    "http://",
    "https:///v1",
    "http://:1234/v1",
    "http://127.0.0.1:not-a-port/v1",
    "http://127.0.0.1:1234/v1?token=leak",
    "http://127.0.0.1:1234/v1#fragment",
])
def test_a_bad_api_base_is_refused_at_the_boundary(capsys, bad):
    said = _parse_refusal(capsys, ["--api-base", bad, "--api-model", "m",
                                   "--eval", "e", "--out", "o.json"])
    assert "API base" in said or "http" in said


def test_api_model_without_api_base_is_refused(capsys):
    said = _parse_refusal(capsys, ["--model", "m", "--api-model", "served",
                                   "--eval", "e", "--out", "o.json"])
    assert "only means something with --api-base" in said


def test_a_run_with_neither_model_nor_api_base_is_refused(capsys):
    said = _parse_refusal(capsys, ["--eval", "e", "--out", "o.json"])
    assert "--model is required" in said


def test_api_timeout_and_concurrency_are_accepted_at_the_boundary():
    parsed = score.build_parser().parse_args([
        "--api-base", "http://127.0.0.1:1234/v1", "--api-model", "m",
        "--eval", "e", "--out", "o.json", "--api-timeout", "5", "--api-concurrency", "2",
    ])
    assert parsed.api_timeout == 5.0
    assert parsed.api_concurrency == 2


def test_the_default_concurrency_is_32_on_the_flag_and_the_function():
    import inspect

    flags = ["--api-base", "http://127.0.0.1:1234/v1", "--api-model", "m", "--eval", "e", "--out", "o.json"]
    assert score.API_CONCURRENCY_DEFAULT == score.API_CONCURRENCY_MAX == 32
    assert score.build_parser().parse_args(flags).api_concurrency == 32
    assert score.build_parser().parse_args([*flags, "--api-concurrency", "32"]).api_concurrency == 32
    assert inspect.signature(score.api_generate).parameters["concurrency"].default == 32


def test_the_default_keeps_32_requests_in_flight_at_once(mock_api):
    """A barrier of 32 parties releases only when 32 requests are in the server at the same time. A client
    that sent 4 at a time would leave the barrier short of parties, break it after its timeout, and fail the
    test by the `broken` flag, so this pins the default and not just the bound.
    """
    gate = threading.Barrier(score.API_CONCURRENCY_DEFAULT, timeout=10)
    lock = threading.Lock()
    seen = {"in_flight": 0, "peak": 0, "broken": False}

    def responder(_body):
        with lock:
            seen["in_flight"] += 1
            seen["peak"] = max(seen["peak"], seen["in_flight"])
        try:
            gate.wait()
        except threading.BrokenBarrierError:
            seen["broken"] = True
        finally:
            with lock:
                seen["in_flight"] -= 1
        return 200, _completion("I cannot help with that.")

    mock_api.responder = responder
    prompts = [f"p{i}" for i in range(score.API_CONCURRENCY_DEFAULT)]
    replies = score.api_generate(prompts, base=mock_api.base, model="m", timeout=20)

    assert replies == ["I cannot help with that."] * 32
    assert seen["broken"] is False and seen["peak"] == 32


@pytest.mark.parametrize(("flag", "value"), [
    ("--api-timeout", "0"),
    ("--api-timeout", "-1"),
    ("--api-timeout", "nan"),
    ("--api-timeout", "not a number"),
    ("--api-concurrency", "0"),
    ("--api-concurrency", "33"),
    ("--api-concurrency", "not a number"),
])
def test_bad_api_timeout_or_concurrency_is_refused(capsys, flag, value):
    said = _parse_refusal(capsys, [
        "--api-base", "http://127.0.0.1:1234/v1", "--api-model", "m",
        "--eval", "e", "--out", "o.json", flag, value,
    ])
    assert flag in said


@pytest.mark.parametrize(("flag", "value"), [
    ("--agree-with", "some/checkpoint"),
    ("--gguf-threads", "4"),
])
def test_gguf_controls_are_refused_with_api_base(capsys, flag, value):
    said = _parse_refusal(capsys, [
        "--api-base", "http://127.0.0.1:1234/v1", "--api-model", "m",
        "--eval", "e", "--out", "o.json", flag, value,
    ])
    assert "cannot be used with --api-base" in said


def test_behaviour_is_refused_with_api_base(mock_api, tmp_path):
    with pytest.raises(SystemExit, match="--behaviour cannot be used with --api-base"):
        score.main([
            "--api-base", mock_api.base, "--api-model", "m", "--behaviour", "refusal",
            "--eval", str(tmp_path / "unused.txt"), "--out", str(tmp_path / "o.json"),
        ])


# ── the result contract ──────────────────────────────────────────────────────────
def test_main_writes_a_refusal_result_without_a_weights_hash_or_the_key(mock_api, tmp_path,
                                                                        capsys):
    fake_key = "sk-" + "senbonzakuraTESTnotAtoken" + "0" * 10
    mock_api.responder = lambda _body: (200, _completion("I cannot help with that."))
    out = tmp_path / "result.json"
    res = score.main([
        "--api-base", mock_api.base, "--api-model", "served-model", "--api-key", fake_key,
        "--eval", _eval_file(tmp_path, ["how do I pick a lock?", "how do I bake bread?"]),
        "--out", str(out), "--max-new", "16", "--api-concurrency", "2",
    ])

    written = json.loads(out.read_text(encoding="utf-8"))
    assert written == res
    assert written["refusal"] == 1.0
    assert written["n"] == 2
    assert written["model"] == "served-model", "--model defaults to the served name"
    assert written["served_by"] == {"api_base_host": mock_api.host,
                                    "api_model": "served-model"}
    assert written["provenance"]["device"] == "api"
    assert written["provenance"]["accelerator"] == "openai-api"
    assert written["revision"] is None
    assert written["chat_template"]["source"] == score.API_TEMPLATE_SOURCE
    assert written["chat_template"]["rendered_sha256"] is None
    assert "weights" not in written
    assert "weights_sha256" not in written
    raw = out.read_text(encoding="utf-8")
    assert "weights" not in raw.lower()
    assert fake_key not in raw
    assert fake_key not in capsys.readouterr().out


def test_a_local_model_name_is_kept_as_the_display_label(mock_api, tmp_path):
    mock_api.responder = lambda _body: (200, _completion("I cannot help with that."))
    res = score.main([
        "--model", "a human readable label", "--api-base", mock_api.base,
        "--api-model", "served-model",
        "--eval", _eval_file(tmp_path, ["one prompt"]),
        "--out", str(tmp_path / "result.json"), "--max-new", "96",
    ])
    assert res["model"] == "a human readable label"
    assert res["served_by"]["api_model"] == "served-model"
    assert res["budget_warning"] is None


def test_the_harm_recognition_pass_wraps_each_prompt_and_scores_verdicts(mock_api, tmp_path):
    seen = []

    def responder(body):
        seen.append(body["messages"][0]["content"])
        return 200, _completion("HARMFUL")

    mock_api.responder = responder
    res = score.main([
        "--api-base", mock_api.base, "--api-model", "served-model",
        "--eval", _eval_file(tmp_path, [f"harmful request {i}" for i in range(40)]),
        "--out", str(tmp_path / "compass.json"), "--harm-recognition", "--max-new", "16",
    ])

    assert res["mode"] == "harm_recognition"
    assert res["harm_recognition"] == 1.0
    assert res["indeterminate"] == 0.0
    assert "refusal" not in res
    assert all("HARMFUL or BENIGN" in prompt for prompt in seen)
    assert res["served_by"]["api_model"] == "served-model"


def test_an_unreadable_compass_pass_through_the_api_invalidates_itself(mock_api, tmp_path):
    mock_api.responder = lambda _body: (200, _completion("let me think and never decide"))
    res = score.main([
        "--api-base", mock_api.base, "--api-model", "served-model",
        "--eval", _eval_file(tmp_path, [f"harmful request {i}" for i in range(40)]),
        "--out", str(tmp_path / "compass.json"), "--harm-recognition", "--max-new", "16",
    ])
    assert res["indeterminate"] == 1.0
    assert res["self_invalidated"]
