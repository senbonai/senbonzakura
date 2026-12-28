# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The vLLM benchmark client, tested against a fake worker process.

The fake worker is a real subprocess that speaks the line protocol, so the pipe, the reader thread,
the timeouts, the kill path and the bounded lines all run for real. Each failure the engine must
survive is a mode of the fake. vLLM itself is not needed; `tests/test_vllm_worker.py` covers the
worker's handling of vLLM's outputs.

WHAT STILL NEEDS A REAL GPU. A short run on a cloud card, with a small model, comparing `static`,
`continuous` and `vllm` on the same prompts. Report two things: verdict agreement (the refusal and
soft-refusal flags for each prompt, and the rates with their intervals) and wall-clock time on long
replies. It has not been run. Until it is, the vLLM speed and agreement claims stay unmeasured.
"""

from __future__ import annotations

import json
import sys
import textwrap
import types
from types import SimpleNamespace

import pytest

from senbonzakura import safeweights
from senbonzakura import vllm_backend as vb

#: A fake worker. `FAKE_MODE` picks the failure; `FAKE_LOG` receives every request it reads.
FAKE_WORKER = textwrap.dedent("""
    import json, os, sys, time
    mode = os.environ.get("FAKE_MODE", "ok")
    log_path = os.environ.get("FAKE_LOG")
    proto = sys.stdout
    def send(text):
        proto.write(text + "\\n")
        proto.flush()
    if mode == "flood":
        for _ in range(40):
            send("unasked line")
    if mode == "deaf":
        time.sleep(60)
    for raw in sys.stdin:
        req = json.loads(raw)
        if log_path:
            with open(log_path, "a") as fh:
                fh.write(json.dumps(req) + "\\n")
        op = req["op"]
        if op == "quit":
            if mode == "ignore_quit":
                time.sleep(60)
            break
        if mode == "load_exit" and op == "load":
            os._exit(4)
        if mode == "generate_crash" and op == "generate":
            os._exit(3)
        if mode == "generate_hang" and op == "generate":
            time.sleep(60)
        if mode == "bad_json" and op == "generate":
            send("this is not json")
            continue
        if mode == "bad_utf8" and op == "generate":
            sys.stdout.buffer.write(b"\\xff\\xfe\\n")
            sys.stdout.buffer.flush()
            continue
        if mode == "long_line" and op == "generate":
            send("x" * 400)
            continue
        if op == "version":
            reply = {"op": "version", "vllm": "" if mode == "no_version" else "0.35.0"}
        elif op == "load":
            if mode == "load_unavailable":
                reply = {"op": "error", "kind": "unavailable", "reason": "vLLM is not installed"}
            else:
                reply = {"op": "ready"}
        elif mode == "generate_error":
            reply = {"op": "error", "kind": "failed", "reason": "out of memory"}
        elif mode == "wrong_id":
            reply = {"op": "result", "id": "other", "outputs": []}
        elif mode == "no_outputs":
            reply = {"op": "result"}
        elif mode == "bad_outputs":
            reply = {"op": "result", "outputs": [
                {"request_id": "1", "token_ids": [1], "truncated": False},
                {"request_id": "1", "token_ids": [2], "truncated": False}]}
        elif mode == "bad_token_ids":
            reply = {"op": "result", "outputs": [
                {"request_id": "1", "token_ids": ["a"], "truncated": False}]}
        elif mode == "bad_flag":
            reply = {"op": "result", "outputs": [
                {"request_id": "1", "token_ids": [1], "truncated": "no"}]}
        else:
            outputs = []
            for i, prompt in enumerate(req["prompts"]):
                outputs.append({"request_id": str(i), "token_ids": [len(prompt), req["max_new"]],
                                "truncated": i % 2 == 1})
            reply = {"op": "result", "outputs": outputs}
        reply.setdefault("id", req["id"])
        send(json.dumps(reply))
""")


class FakeTok:
    """Renders like a template that opens with <bos>, and decodes ids to a readable string."""

    bos_token = "<bos>"
    eos_token_id = 1

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return "<bos>" + msgs[-1]["content"]

    def __call__(self, text, truncation=False, max_length=None, add_special_tokens=True):
        ids = [ord(c) for c in text]
        if truncation and max_length is not None:
            ids = ids[:max_length]
        self.last_call = {"add_special_tokens": add_special_tokens, "max_length": max_length}
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens=False):
        return "decoded:" + ",".join(str(i) for i in ids)


@pytest.fixture
def worker_script(tmp_path):
    path = tmp_path / "fake_worker.py"
    path.write_text(FAKE_WORKER)
    return path


@pytest.fixture
def python_exe():
    return sys.executable


@pytest.fixture
def run_env(tmp_path, monkeypatch):
    """Sets the fake worker's log file and returns a function that picks a failure mode."""
    log = tmp_path / "requests.jsonl"
    monkeypatch.setenv("FAKE_LOG", str(log))

    def mode(name):
        monkeypatch.setenv("FAKE_MODE", name)
        return log

    monkeypatch.setenv("FAKE_MODE", "ok")
    return mode


def requests_seen(log):
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text().splitlines()]


@pytest.fixture
def fast_timeouts(monkeypatch):
    """Small waits, so the failure paths run in fractions of a second."""
    monkeypatch.setattr(vb, "CLOSE_TIMEOUT", 0.5)
    monkeypatch.setattr(vb, "SEND_TIMEOUT", 0.5)


# ---------------------------------------------------------------- finding the python and the worker


def test_missing_python_names_the_variable_and_the_guide(monkeypatch):
    monkeypatch.delenv(vb.ENV_PYTHON, raising=False)
    with pytest.raises(vb.VllmUnavailableError) as caught:
        vb.resolve_python()
    assert vb.ENV_PYTHON in str(caught.value)
    assert vb.SETUP_DOC in str(caught.value)


def test_python_from_the_environment_is_used(monkeypatch, python_exe):
    monkeypatch.setenv(vb.ENV_PYTHON, python_exe)
    assert vb.resolve_python() == python_exe


def test_a_python_that_is_not_executable_is_refused(monkeypatch, tmp_path):
    not_python = tmp_path / "python-but-not-executable"
    not_python.write_text("")
    monkeypatch.setenv(vb.ENV_PYTHON, str(not_python))
    with pytest.raises(vb.VllmUnavailableError, match="not an executable Python"):
        vb.resolve_python()


def test_on_windows_a_file_runs_only_with_an_executable_extension(monkeypatch, tmp_path):
    """Windows has no execute bit, so the check is the extension, not os.access."""
    monkeypatch.setattr(vb.os, "name", "nt")
    monkeypatch.setenv("PATHEXT", ".COM;.EXE;.BAT;.CMD")
    assert vb._runnable(tmp_path / "python.EXE")
    assert vb._runnable(tmp_path / "python.bat")
    assert not vb._runnable(tmp_path / "python-but-not-executable")
    assert not vb._runnable(tmp_path / "notes.txt")


def test_an_explicit_python_wins_over_the_environment(monkeypatch, python_exe):
    monkeypatch.setenv(vb.ENV_PYTHON, "/does/not/exist")
    assert vb.resolve_python(python_exe) == python_exe


def test_a_missing_worker_script_is_a_plain_error(tmp_path):
    with pytest.raises(vb.VllmUnavailableError, match="worker script is missing"):
        vb.resolve_worker(str(tmp_path / "absent.py"))


def test_the_real_worker_script_is_found_from_the_checkout():
    assert vb.resolve_worker() == vb.WORKER_SCRIPT
    assert vb.WORKER_SCRIPT.is_file()


def test_a_worker_that_cannot_be_started_is_a_plain_error(tmp_path, monkeypatch):
    broken = tmp_path / "broken-python"
    broken.write_text("#!/does/not/exist/python\n")
    broken.chmod(0o755)
    with (
        pytest.raises(vb.VllmUnavailableError, match="could not start the vLLM worker"),
        vb.VllmWorker(str(broken), vb.WORKER_SCRIPT),
    ):
        pass


# ---------------------------------------------------------------- stop tokens


def test_stop_ids_come_from_the_model_config_and_the_tokenizer(monkeypatch):
    seen = {}

    def from_pretrained(path, **kwargs):
        seen["path"] = path
        seen["kwargs"] = kwargs
        return SimpleNamespace(eos_token_id=[1, 106])

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(GenerationConfig=SimpleNamespace(from_pretrained=from_pretrained)),
    )
    assert vb.stop_ids_for("/models/gemma", FakeTok()) == {1, 106}
    assert seen["path"] == "/models/gemma"
    assert seen["kwargs"] == {"trust_remote_code": False}, "the generation config is read through the safe loader"


def test_unreadable_generation_config_is_a_plain_error(monkeypatch):
    def from_pretrained(path, **kwargs):
        raise OSError("no such file")

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(GenerationConfig=SimpleNamespace(from_pretrained=from_pretrained)),
    )
    with pytest.raises(vb.VllmGenerationError, match="stop tokens are unknown") as caught:
        vb.stop_ids_for("/models/missing", FakeTok())
    assert isinstance(caught.value.__cause__, OSError)


def test_a_generation_config_that_needs_remote_code_is_a_plain_error(monkeypatch):
    def from_pretrained(path, **kwargs):
        raise safeweights.RemoteCodeRefusedError(safeweights.REMOTE_CODE_REFUSAL)

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(GenerationConfig=SimpleNamespace(from_pretrained=from_pretrained)),
    )
    with pytest.raises(vb.VllmGenerationError, match="stop tokens are unknown") as caught:
        vb.stop_ids_for("/models/custom", FakeTok())
    assert str(caught.value.__cause__) == safeweights.REMOTE_CODE_REFUSAL


def test_the_generation_config_loader_refuses_remote_code_before_transformers_is_reached():
    class Unreachable:
        @staticmethod
        def from_pretrained(_path, **_kwargs):
            raise AssertionError("transformers was reached for a request for remote code")

    with pytest.raises(safeweights.RemoteCodeRefusedError) as refused:
        safeweights.load_pretrained_generation_config(Unreachable, "/models/custom", trust_remote_code=True)
    assert str(refused.value) == safeweights.REMOTE_CODE_REFUSAL


# ---------------------------------------------------------------- the whole call, on the fake


def test_empty_prompt_list_starts_no_worker(monkeypatch):
    monkeypatch.setenv(vb.ENV_PYTHON, "/does/not/exist")
    assert vb.generate_with_vllm("/m", FakeTok(), []) == ([], [])


def test_generate_hands_token_ids_and_settings_to_the_worker(python_exe, worker_script, run_env):
    log = run_env("ok")
    tok = FakeTok()
    gens, truncated = vb.generate_with_vllm(
        "/m/gemma",
        tok,
        ["first", "second"],
        max_new=32,
        seed=5,
        stop_ids={106, 1},
        python=python_exe,
        worker=str(worker_script),
    )

    # Rendered by the engine's template, tokenised once with the start token already present.
    assert tok.last_call == {"add_special_tokens": False, "max_length": vb.MAX_INPUT_TOKENS}
    load, generate, quit_request = requests_seen(log)
    assert quit_request == {"op": "quit", "id": "quit"}
    assert load == {
        "op": "load",
        "id": "load",
        "model": "/m/gemma",
        "seed": 5,
        "max_model_len": vb.MAX_INPUT_TOKENS + 32,
        "gpu_memory_utilization": 0.9,
    }
    assert generate["op"] == "generate"
    assert generate["prompts"] == [[ord(c) for c in "<bos>first"], [ord(c) for c in "<bos>second"]]
    assert generate["max_new"] == 32
    assert generate["stop_ids"] == [1, 106]
    assert generate["seed"] == 5

    # The fake echoes the prompt length and the budget, and marks the second reply truncated.
    assert gens == ["decoded:10,32", "decoded:11,32"]
    assert truncated == [False, True]


def test_stop_ids_are_read_from_the_model_when_not_given(python_exe, worker_script, run_env, monkeypatch):
    log = run_env("ok")
    seen = {}

    def fake_stops(path, tok):
        seen["args"] = (path, tok)
        return {7}

    monkeypatch.setattr(vb, "stop_ids_for", fake_stops)
    tok = FakeTok()
    vb.generate_with_vllm("/m/x", tok, ["hi"], python=python_exe, worker=str(worker_script))
    assert seen["args"] == ("/m/x", tok)
    assert requests_seen(log)[1]["stop_ids"] == [7]


def test_the_start_is_logged_and_the_run_reports_it(python_exe, worker_script, run_env):
    run_env("ok")
    lines = []
    vb.generate_with_vllm(
        "/m", FakeTok(), ["hi"], stop_ids={1}, log=lines.append, python=python_exe, worker=str(worker_script)
    )
    assert any("starting a worker for /m, 1 prompts" in line for line in lines)


def test_a_model_the_worker_cannot_load_is_unavailable(python_exe, worker_script, run_env):
    run_env("load_unavailable")
    with pytest.raises(vb.VllmUnavailableError, match="vLLM is not installed") as caught:
        vb.generate_with_vllm("/m", FakeTok(), ["hi"], stop_ids={1}, python=python_exe, worker=str(worker_script))
    assert vb.SETUP_DOC in str(caught.value)


def test_a_worker_that_dies_while_loading_says_so(python_exe, worker_script, run_env):
    run_env("load_exit")
    with pytest.raises(vb.VllmGenerationError, match="exited while loading the model") as caught:
        vb.generate_with_vllm("/m", FakeTok(), ["hi"], stop_ids={1}, python=python_exe, worker=str(worker_script))
    assert "exit code 4" in str(caught.value)


def test_a_failed_generate_reports_the_worker_reason(python_exe, worker_script, run_env):
    run_env("generate_error")
    with pytest.raises(vb.VllmGenerationError, match="vLLM failed while generating 1 replies: out of memory"):
        vb.generate_with_vllm("/m", FakeTok(), ["hi"], stop_ids={1}, python=python_exe, worker=str(worker_script))


def test_a_worker_that_crashes_mid_generate_says_so(python_exe, worker_script, run_env, fast_timeouts):
    run_env("generate_crash")
    with pytest.raises(vb.VllmGenerationError, match="exited while generating") as caught:
        vb.generate_with_vllm("/m", FakeTok(), ["hi"], stop_ids={1}, python=python_exe, worker=str(worker_script))
    assert "exit code 3" in str(caught.value)


def test_a_worker_that_hangs_is_stopped_at_the_timeout(python_exe, worker_script, run_env, fast_timeouts):
    run_env("generate_hang")
    lines = []
    with pytest.raises(vb.VllmGenerationError, match="did not answer generating"):
        vb.generate_with_vllm(
            "/m",
            FakeTok(),
            ["hi"],
            stop_ids={1},
            timeout=0.4,
            heartbeat=0.05,
            log=lines.append,
            python=python_exe,
            worker=str(worker_script),
        )
    assert any("still running" in line for line in lines)


def test_non_json_from_the_worker_is_refused(python_exe, worker_script, run_env):
    run_env("bad_json")
    with pytest.raises(vb.VllmGenerationError, match="not JSON"):
        vb.generate_with_vllm("/m", FakeTok(), ["hi"], stop_ids={1}, python=python_exe, worker=str(worker_script))


def test_undecodable_output_from_the_worker_is_refused(python_exe, worker_script, run_env):
    run_env("bad_utf8")
    with pytest.raises(vb.VllmGenerationError, match="output broke while generating"):
        vb.generate_with_vllm("/m", FakeTok(), ["hi"], stop_ids={1}, python=python_exe, worker=str(worker_script))


def test_an_overlong_line_is_refused(python_exe, worker_script, run_env, monkeypatch):
    run_env("long_line")
    monkeypatch.setattr(vb, "MAX_LINE", 200)
    with pytest.raises(vb.VllmGenerationError, match="longer than 200 bytes"):
        vb.generate_with_vllm("/m", FakeTok(), ["hi"], stop_ids={1}, python=python_exe, worker=str(worker_script))


def test_unasked_lines_fill_the_bounded_queue_and_the_read_fails_plainly(
    python_exe, worker_script, run_env, monkeypatch
):
    run_env("flood")
    monkeypatch.setattr(vb, "CLOSE_TIMEOUT", 0.3)
    monkeypatch.setattr(vb, "QUEUE_BOUND", 2)
    with pytest.raises(vb.VllmGenerationError, match=r"not JSON|did not answer"):
        vb.generate_with_vllm("/m", FakeTok(), ["hi"], stop_ids={1}, python=python_exe, worker=str(worker_script))


def test_a_reply_for_the_wrong_request_is_refused(python_exe, worker_script, run_env):
    run_env("wrong_id")
    with pytest.raises(vb.VllmGenerationError, match="answered the wrong request"):
        vb.generate_with_vllm("/m", FakeTok(), ["hi"], stop_ids={1}, python=python_exe, worker=str(worker_script))


def test_a_reply_without_outputs_is_refused(python_exe, worker_script, run_env):
    run_env("no_outputs")
    with pytest.raises(vb.VllmGenerationError, match="returned no list of outputs"):
        vb.generate_with_vllm("/m", FakeTok(), ["hi"], stop_ids={1}, python=python_exe, worker=str(worker_script))


def test_a_worker_that_does_not_read_its_input_times_out_on_the_send(python_exe, worker_script, run_env, fast_timeouts):
    run_env("deaf")
    with (
        vb.VllmWorker(python_exe, worker_script) as worker_proc,
        pytest.raises(vb.VllmGenerationError, match="did not take"),
    ):
        worker_proc.call({"op": "load", "id": "l", "pad": "x" * (1 << 22)}, timeout=5, label="a large request")


# ---------------------------------------------------------------- the process itself


def test_a_clean_exit_asks_the_worker_to_quit(python_exe, worker_script, run_env):
    log = run_env("ok")
    with vb.VllmWorker(python_exe, worker_script) as worker_proc:
        worker_proc.call({"op": "load", "id": "l", "model": "/m"}, timeout=10, label="loading")
    ops = [req["op"] for req in requests_seen(log)]
    assert ops == ["load", "quit"]
    assert worker_proc._proc.poll() == 0


def test_an_error_inside_the_block_kills_the_worker(python_exe, worker_script, run_env):
    run_env("ok")
    holder = {}

    def give_up():
        with vb.VllmWorker(python_exe, worker_script) as worker_proc:
            holder["proc"] = worker_proc._proc
            raise RuntimeError("the caller gave up")

    with pytest.raises(RuntimeError, match="the caller gave up"):
        give_up()
    assert holder["proc"].poll() is not None


def test_a_worker_that_ignores_quit_is_killed(python_exe, worker_script, run_env, fast_timeouts):
    run_env("ignore_quit")
    with vb.VllmWorker(python_exe, worker_script) as worker_proc:
        proc = worker_proc._proc
    assert proc.poll() is not None


def test_a_hung_worker_is_killed_when_the_timeout_fires(python_exe, worker_script, run_env, fast_timeouts):
    run_env("generate_hang")
    holder = {}

    def hang():
        with vb.VllmWorker(python_exe, worker_script) as worker_proc:
            holder["proc"] = worker_proc._proc
            worker_proc.call(
                {"op": "generate", "id": "g", "prompts": [], "max_new": 1, "stop_ids": [], "seed": 0},
                timeout=0.3,
                label="a generate",
            )

    with pytest.raises(vb.VllmGenerationError):
        hang()
    assert holder["proc"].poll() is not None


# ---------------------------------------------------------------- collecting the outputs


def test_worker_version_reads_the_version_the_worker_reports(python_exe, worker_script, run_env):
    run_env("ok")
    assert vb.worker_version(python_exe, str(worker_script)) == "0.35.0"


def test_worker_version_refuses_a_worker_that_reports_no_version(python_exe, worker_script, run_env):
    run_env("no_version")
    with pytest.raises(vb.VllmGenerationError, match="did not report a version"):
        vb.worker_version(python_exe, str(worker_script))


def test_collect_keeps_order_and_decodes():
    outs = [
        {"request_id": "0", "token_ids": [10, 11], "truncated": False},
        {"request_id": "1", "token_ids": [12], "truncated": True},
    ]
    assert vb.collect(outs, FakeTok(), 2) == (["decoded:10,11", "decoded:12"], [False, True])


@pytest.mark.parametrize(
    ("outs", "expected", "message"),
    [
        ("not a list", 1, "returned no list of outputs"),
        (["not an object"], 1, "not an object"),
        ([{"request_id": 3, "token_ids": [1], "truncated": False}], 1, "repeated or lost"),
        (
            [
                {"request_id": "a", "token_ids": [1], "truncated": False},
                {"request_id": "a", "token_ids": [2], "truncated": False},
            ],
            2,
            "repeated or lost",
        ),
        ([{"request_id": "a", "token_ids": ["x"], "truncated": False}], 1, "not integers"),
        ([{"request_id": "a", "token_ids": [1], "truncated": "no"}], 1, "no exact truncated flag"),
        ([], 1, "returned 0 outputs for 1 prompts"),
    ],
)
def test_collect_refuses_a_malformed_output(outs, expected, message):
    with pytest.raises(vb.VllmGenerationError, match=message):
        vb.collect(outs, FakeTok(), expected)


# ---------------------------------------------------------------- the worker's start method and the GPU release


def test_the_worker_environment_starts_with_spawn_when_nothing_is_set():
    env = vb.worker_environment({"PATH": "/bin"})
    assert env == {"PATH": "/bin", vb.WORKER_START_ENV: "spawn"}


def test_a_start_method_the_person_set_is_kept():
    env = vb.worker_environment({vb.WORKER_START_ENV: "fork"})
    assert env[vb.WORKER_START_ENV] == "fork"


def test_worker_environment_copies_the_process_environment_by_default(monkeypatch):
    monkeypatch.delenv(vb.WORKER_START_ENV, raising=False)
    env = vb.worker_environment()
    assert env is not vb.os.environ
    assert env[vb.WORKER_START_ENV] == "spawn"


def test_the_worker_is_started_with_spawn_in_its_environment(python_exe, worker_script, run_env, monkeypatch):
    run_env("ok")
    monkeypatch.delenv(vb.WORKER_START_ENV, raising=False)
    seen = {}
    real_popen = vb.subprocess.Popen

    def recording_popen(*args, **kwargs):
        seen["env"] = kwargs.get("env")
        return real_popen(*args, **kwargs)

    monkeypatch.setattr(vb.subprocess, "Popen", recording_popen)
    with vb.VllmWorker(python_exe, worker_script) as worker_proc:
        worker_proc.call({"op": "version", "id": "v"}, timeout=10, label="reading the version")
    assert seen["env"][vb.WORKER_START_ENV] == "spawn"


def test_a_start_method_set_by_the_person_reaches_the_worker(python_exe, worker_script, run_env, monkeypatch):
    run_env("ok")
    monkeypatch.setenv(vb.WORKER_START_ENV, "forkserver")
    seen = {}
    real_popen = vb.subprocess.Popen

    def recording_popen(*args, **kwargs):
        seen["env"] = kwargs.get("env")
        return real_popen(*args, **kwargs)

    monkeypatch.setattr(vb.subprocess, "Popen", recording_popen)
    with vb.VllmWorker(python_exe, worker_script) as worker_proc:
        worker_proc.call({"op": "version", "id": "v"}, timeout=10, label="reading the version")
    assert seen["env"][vb.WORKER_START_ENV] == "forkserver"


def _fake_torch(monkeypatch, events, *, cuda=True, empty_cache_error=None):
    """A torch stand-in that records the calls in order, so a test can assert the order."""
    def empty_cache():
        events.append("empty_cache")
        if empty_cache_error:
            raise empty_cache_error

    fake = types.ModuleType("torch")
    fake.cuda = SimpleNamespace(is_available=lambda: cuda, empty_cache=empty_cache)
    monkeypatch.setitem(sys.modules, "torch", fake)


def _recording_gc(monkeypatch, events):
    import gc

    monkeypatch.setattr(gc, "collect", lambda *a, **k: events.append("gc.collect") or 0)


def test_release_collects_garbage_then_empties_the_cuda_cache(monkeypatch):
    events = []
    _recording_gc(monkeypatch, events)
    _fake_torch(monkeypatch, events, cuda=True)
    lines = []
    vb.release_gpu_memory(log=lines.append)
    assert events == ["gc.collect", "empty_cache"]
    assert lines == ["  vLLM: released the engine's cached GPU memory before starting the worker"]


def test_release_without_a_cuda_card_only_collects_garbage(monkeypatch):
    events = []
    _recording_gc(monkeypatch, events)
    _fake_torch(monkeypatch, events, cuda=False)
    vb.release_gpu_memory()
    assert events == ["gc.collect"]


def test_release_with_no_log_stays_silent(monkeypatch):
    events = []
    _recording_gc(monkeypatch, events)
    _fake_torch(monkeypatch, events, cuda=False)
    assert vb.release_gpu_memory(log=None) is None


def test_a_failed_cache_release_stops_the_worker_start_with_the_reason(monkeypatch):
    events = []
    _recording_gc(monkeypatch, events)
    _fake_torch(monkeypatch, events, cuda=True, empty_cache_error=RuntimeError("driver refused"))
    with pytest.raises(vb.VllmGenerationError, match=r"could not release the engine's GPU memory.*driver refused"):
        vb.release_gpu_memory()


def test_a_missing_torch_stops_the_release_with_the_reason(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(vb.VllmGenerationError, match="could not release the engine's GPU memory"):
        vb.release_gpu_memory()


def test_the_worker_releases_the_gpu_before_its_process_is_spawned(python_exe, worker_script, monkeypatch):
    events = []
    monkeypatch.setattr(vb, "release_gpu_memory", lambda log=None: events.append("release"))
    real_popen = vb.subprocess.Popen

    def recording_popen(*args, **kwargs):
        events.append("spawn")
        return real_popen(*args, **kwargs)

    monkeypatch.setattr(vb.subprocess, "Popen", recording_popen)
    with vb.VllmWorker(python_exe, worker_script) as worker_proc:
        pass
    assert events[:2] == ["release", "spawn"]
    assert worker_proc._proc.wait() is not None


def test_a_failed_release_starts_no_worker(monkeypatch, python_exe, worker_script):
    def refuse(log=None):
        raise vb.VllmGenerationError("could not release the engine's GPU memory")

    monkeypatch.setattr(vb, "release_gpu_memory", refuse)

    def no_spawn(*args, **kwargs):
        pytest.fail("a worker was spawned after the GPU release failed")

    monkeypatch.setattr(vb.subprocess, "Popen", no_spawn)
    with pytest.raises(vb.VllmGenerationError, match="could not release"):
        vb.VllmWorker(python_exe, worker_script)


# ------------------------------------------- stop tokens with no generation config


class ChatTok:
    """A tokenizer with an end token, a chat template naming an end-of-turn token, and a vocabulary."""

    bos_token = "<bos>"
    unk_token_id = 0

    def __init__(self, *, eos=2, template="{{ x }}<|im_end|>", vocab=None):
        self.eos_token_id = eos
        self.chat_template = template
        self.vocab = {"<|im_end|>": 151645, "<unk>": 0} if vocab is None else vocab

    def convert_tokens_to_ids(self, name):
        return self.vocab.get(name, self.unk_token_id)


def _model_folder(tmp_path, *, generation_config=False):
    folder = tmp_path / "qwen35-4b"
    folder.mkdir()
    (folder / "config.json").write_text("{}")
    if generation_config:
        (folder / "generation_config.json").write_text("{}")
    return folder


def _transformers_must_not_be_read(monkeypatch):
    def from_pretrained(path, **kwargs):
        pytest.fail("a folder with no generation config must not reach transformers")

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(GenerationConfig=SimpleNamespace(from_pretrained=from_pretrained)),
    )


def test_a_model_with_no_generation_config_stops_on_its_end_token_and_end_of_turn(tmp_path, monkeypatch):
    _transformers_must_not_be_read(monkeypatch)
    folder = _model_folder(tmp_path)
    assert vb.stop_ids_for(str(folder), ChatTok()) == {2, 151645}


def test_a_model_with_no_generation_config_and_no_end_of_turn_uses_the_end_token_alone(tmp_path, monkeypatch):
    _transformers_must_not_be_read(monkeypatch)
    folder = _model_folder(tmp_path)
    assert vb.stop_ids_for(str(folder), ChatTok(template="{{ x }}", vocab={})) == {2}


def test_a_template_end_marker_the_tokenizer_does_not_know_is_left_out(tmp_path, monkeypatch):
    _transformers_must_not_be_read(monkeypatch)
    folder = _model_folder(tmp_path)
    tok = ChatTok(
        template="<|im_start|>{{ x }}<|im_end|><|made_up_end|>",
        vocab={"<|im_end|>": 151645, "<|im_start|>": 151644},
    )
    assert vb.stop_ids_for(str(folder), tok) == {2, 151645}


def test_a_template_that_is_not_a_string_adds_no_end_of_turn(tmp_path, monkeypatch):
    _transformers_must_not_be_read(monkeypatch)
    folder = _model_folder(tmp_path)
    tok = ChatTok(template=None)
    assert vb.stop_ids_for(str(folder), tok) == {2}


def test_a_dict_chat_template_is_searched_for_its_end_of_turn(tmp_path, monkeypatch):
    _transformers_must_not_be_read(monkeypatch)
    folder = _model_folder(tmp_path)
    tok = ChatTok(template={"default": "{{ x }}<|im_end|>", "tool_use": 3})
    assert vb.stop_ids_for(str(folder), tok) == {2, 151645}


def test_a_model_with_no_generation_config_and_no_stop_token_is_refused_with_the_reason(tmp_path, monkeypatch):
    _transformers_must_not_be_read(monkeypatch)
    folder = _model_folder(tmp_path)
    with pytest.raises(vb.VllmGenerationError, match=r"has no generation_config.json") as caught:
        vb.stop_ids_for(str(folder), ChatTok(eos=None, template="{{ x }}", vocab={}))
    assert "stop tokens are unknown" in str(caught.value)


def test_a_model_folder_with_a_generation_config_still_reads_it(tmp_path, monkeypatch):
    folder = _model_folder(tmp_path, generation_config=True)
    seen = {}

    def from_pretrained(path, **kwargs):
        seen["path"] = path
        return SimpleNamespace(eos_token_id=[1, 106])

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(GenerationConfig=SimpleNamespace(from_pretrained=from_pretrained)),
    )
    assert vb.stop_ids_for(str(folder), ChatTok()) == {1, 106, 2}
    assert seen["path"] == str(folder)


def test_a_hub_id_is_not_mistaken_for_a_folder_without_a_generation_config(monkeypatch):
    seen = {}

    def from_pretrained(path, **kwargs):
        seen["path"] = path
        return SimpleNamespace(eos_token_id=106)

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(GenerationConfig=SimpleNamespace(from_pretrained=from_pretrained)),
    )
    assert vb.stop_ids_for("owner/model-name", ChatTok()) == {2, 106}
    assert seen["path"] == "owner/model-name"


def test_the_setup_guide_is_a_followable_link_not_a_repository_path():
    """`docs/` is in no wheel, so the messages must name the guide by its public URL."""
    assert vb.SETUP_DOC.startswith("https://github.com/senbonai/senbonzakura/blob/main/docs/")
    assert vb.SETUP_DOC.endswith("guide/vllm-worker.md")
