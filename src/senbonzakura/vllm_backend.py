# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Benchmark generation through vLLM, run in a worker process from its own environment.

vLLM pins its own torch and transformers, and the engine's pins cannot hold both, so vLLM never
enters this process. `generate_with_vllm` starts `tools/vllm/worker.py` with the Python of the vLLM
environment (`SBZ_VLLM_PYTHON`, see docs/guide/vllm-worker.md), talks to it over a line protocol,
and returns `(generations, truncated_flags)`, the same pair `capability.generate_with_truncation`
returns.

WHAT STAYS IN THIS PROCESS. The chat template rendering (the engine's own `render_chat`), the
tokenisation (`encode_rendered`, which adds no second start token), the stop tokens
(`firsttoken.stop_token_ids`, read from the model's generation config and the tokenizer) and the
decoding of the token ids back to text. The worker only ever sees token ids, so vLLM cannot
re-template a prompt and the stop tokens are the ones the transformers path uses.

WHAT THE PIPE PROMISES. Every read has a timeout and every line is bounded in length. While the
worker runs, the engine logs a heartbeat, so a long batch is never silent. On any error, or when
the caller cancels, the worker is killed; a clean shutdown is asked for first and waited on for a
bounded time.

WHAT IT DOES NOT CLAIM. Byte-identical text across runtimes is not something any runtime delivers:
the same code on a different card changes the words of about a third of replies. The claim that
matters is verdict agreement, and that needs a GPU run. The check that still has to run is written
down in the docstring of `tests/test_vllm_backend.py`.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from ._lazyre import LazyPattern
from ._prog import doc_url

#: The environment variable that names the Python of the vLLM environment.
ENV_PYTHON = "SBZ_VLLM_PYTHON"

#: The setup guide the errors point at. A followable link, because `docs/` is not in the wheel and an
#: installed user cannot open a repository path.
SETUP_DOC = doc_url("guide/vllm-worker")

#: The worker script, from a source checkout. Not shipped in the wheel: vLLM runs from a checkout.
WORKER_SCRIPT = Path(__file__).resolve().parents[2] / "tools" / "vllm" / "worker.py"

#: Input tokens kept per prompt, the same bound `capability.generate_with_truncation` applies.
MAX_INPUT_TOKENS = 2048

#: Bytes allowed in one protocol line, in either direction. A batch of prompts is the largest line.
MAX_LINE = 64 * 1024 * 1024

#: Lines the reader may hold ahead of the engine. The protocol is one request at a time, so this
#: only bounds a worker that writes unasked.
QUEUE_BOUND = 8

#: Seconds allowed for the worker to load the model. A cold load on a cloud card is measured in
#: minutes, and a download can take longer.
LOAD_TIMEOUT = 3600.0

#: Seconds allowed for one whole generation call before the run stops waiting.
DEFAULT_TIMEOUT = 4 * 3600.0

#: Seconds between "still running" lines while the worker works.
DEFAULT_HEARTBEAT = 30.0

#: Seconds allowed to send one request. A worker that stops reading would otherwise block a write.
SEND_TIMEOUT = 300.0

#: Seconds allowed for the worker to exit after a quit request, and after a kill.
CLOSE_TIMEOUT = 30.0

#: vLLM's own switch for how it starts its worker processes. The engine has already initialised CUDA in
#: this process, and a forked child cannot initialise it again, so the worker must start fresh (spawn).
WORKER_START_ENV = "VLLM_WORKER_MULTIPROC_METHOD"
WORKER_START_METHOD = "spawn"


class VllmUnavailableError(RuntimeError):
    """vLLM cannot be used here: no vLLM environment is set up, or the worker reports it missing."""


class VllmGenerationError(RuntimeError):
    """The worker was reached but a step failed, timed out, or sent something unexpected."""


_EOF = object()


class _Broken:
    """A reader result that is not a line: the pipe ended badly or a line was too long."""

    def __init__(self, reason):
        self.reason = reason


def _runnable(path):
    """Whether the OS will run this file.

    Windows has no execute bit, so there a file runs when its extension is one the shell runs (PATHEXT), and
    os.access would call every file executable.
    """
    if os.name == "nt":
        extensions = os.environ.get("PATHEXT", ".COM;.EXE;.BAT;.CMD").lower().split(";")
        return path.suffix.lower() in extensions
    return os.access(path, os.X_OK)


def resolve_python(explicit=None):
    """The Python of the vLLM environment, from the argument or `SBZ_VLLM_PYTHON`.

    The error names the variable and the guide, so the fix is one line rather than a search.
    """
    path = explicit or os.environ.get(ENV_PYTHON)
    if not path:
        raise VllmUnavailableError(
            f"no vLLM environment is set. Set {ENV_PYTHON} to the Python of the vLLM environment, "
            f"and see {SETUP_DOC} for how to create it."
        )
    candidate = Path(path)
    if not candidate.is_file() or not _runnable(candidate):
        raise VllmUnavailableError(
            f"{ENV_PYTHON} is set to {path}, which is not an executable Python. See {SETUP_DOC} "
            f"for how to create the vLLM environment."
        )
    return str(candidate)


def resolve_worker(explicit=None):
    """The worker script's path, failing plainly if this is not a source checkout."""
    path = Path(explicit) if explicit else WORKER_SCRIPT
    if not path.is_file():
        raise VllmUnavailableError(
            f"the vLLM worker script is missing at {path}. vLLM runs from a source checkout of the "
            f"engine, so this install cannot use it."
        )
    return path


_TEMPLATE_TOKEN = LazyPattern(r"<\|[^|<>\s]+\|>|<[^<>\s]+>")
_END_OF_TURN_WORDS = ("end", "eot", "eos", "stop")


def _template_end_ids(tok):
    """Ids of the special tokens a chat template names for the end of an assistant turn.

    Only names that read as an end marker count (`<|im_end|>`, `<end_of_turn>`, `<|eot_id|>`), and a
    name the tokenizer does not know maps to its unknown token, which is not an end marker, so it is
    left out.
    """
    template = getattr(tok, "chat_template", None)
    if isinstance(template, dict):
        template = " ".join(v for v in template.values() if isinstance(v, str))
    if not isinstance(template, str):
        return set()
    unknown = getattr(tok, "unk_token_id", None)
    ids = set()
    for name in set(_TEMPLATE_TOKEN.findall(template)):
        if not any(word in name.lower() for word in _END_OF_TURN_WORDS):
            continue
        token_id = tok.convert_tokens_to_ids(name)
        if isinstance(token_id, int) and token_id != unknown:
            ids.add(token_id)
    return ids


def _has_no_generation_config(model_path):
    """True for a model folder that ships no generation_config.json. A Hub id is not a folder."""
    path = Path(model_path)
    return path.is_dir() and not (path / "generation_config.json").is_file()


def stop_ids_for(model_path, tok):
    """The model's stop token ids, read the same way the transformers path reads them.

    vLLM holds the weights, so there is no transformers model to ask. The generation config is read
    from the model path, and `firsttoken.stop_token_ids` combines it with the tokenizer's end token
    exactly as it does for a loaded model.

    A model folder with no generation_config.json (Qwen3.5 4B ships none) falls back to the
    tokenizer's end token and the end-of-turn token its chat template names. If neither exists the
    stop tokens are unknown, and that is refused with the reason.
    """
    from .firsttoken import stop_token_ids

    if _has_no_generation_config(model_path):
        ids = stop_token_ids(SimpleNamespace(generation_config=None), tok) | _template_end_ids(tok)
        if not ids:
            raise VllmGenerationError(
                f"{model_path} has no generation_config.json, and its tokenizer names neither an end "
                f"token nor an end-of-turn token in its chat template, so the stop tokens are unknown "
                f"and no reply can be marked finished."
            )
        return ids

    from transformers import GenerationConfig

    from .safeweights import load_pretrained_generation_config

    try:
        config = load_pretrained_generation_config(GenerationConfig, model_path)
    except OSError as exc:
        raise VllmGenerationError(
            f"could not read the generation config for {model_path}, so the stop tokens are "
            f"unknown and no reply can be marked finished: {exc}"
        ) from exc
    return stop_token_ids(SimpleNamespace(generation_config=config), tok)


def worker_environment(environ=None):
    """The environment the worker starts with: this process's own, plus the start method when none is set.

    A variable the person has already set is kept, so a deliberate choice wins over the engine's default.
    """
    env = dict(os.environ if environ is None else environ)
    env.setdefault(WORKER_START_ENV, WORKER_START_METHOD)
    return env


def release_gpu_memory(log=None):
    """Hand this process's cached GPU memory back, so the worker can take the card.

    Garbage that holds tensors is collected first, then PyTorch's allocator cache is emptied. Without a CUDA
    card only the collection runs. A failure stops the start with the reason: a worker that starts while the
    engine still holds the card either runs out of memory or runs on a card it does not have.
    """
    try:
        import gc

        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as exc:  # the torch and driver error types vary; each one is a reason to stop
        raise VllmGenerationError(
            f"could not release the engine's GPU memory before starting the vLLM worker "
            f"({type(exc).__name__}: {exc}), so the worker may not get the card. Nothing was generated."
        ) from exc
    if log:
        log("  vLLM: released the engine's cached GPU memory before starting the worker")


class VllmWorker:
    """One worker process, spoken to one request at a time. Use it as a context manager.

    Leaving the block normally asks the worker to quit and waits. Leaving it with an error, or being
    cancelled, kills the worker, so a failed run does not keep the GPU.
    """

    def __init__(self, python, script, *, log=None, heartbeat=DEFAULT_HEARTBEAT):
        self._log = log
        self._heartbeat = heartbeat
        release_gpu_memory(log)
        try:
            self._proc = subprocess.Popen(
                [python, str(script)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=None,  # vLLM's own log goes to this process's stderr, where a person can read it
                text=True,
                encoding="utf-8",
                env=worker_environment(),
            )
        except OSError as exc:
            raise VllmUnavailableError(
                f"could not start the vLLM worker with {python} ({exc}). Check {ENV_PYTHON} and see {SETUP_DOC}."
            ) from exc
        self._lines = queue.Queue(maxsize=QUEUE_BOUND)
        self._reader = threading.Thread(target=self._pump, name="vllm-worker-reader", daemon=True)
        self._reader.start()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close(force=exc_type is not None)
        return False

    def _pump(self):
        """Move the worker's stdout into the queue, one bounded line at a time."""
        out = self._proc.stdout
        try:
            while True:
                line = out.readline(MAX_LINE + 1)
                if line == "":
                    item = _EOF
                elif len(line) > MAX_LINE and not line.endswith("\n"):
                    item = _Broken(f"a line from the worker is longer than {MAX_LINE} bytes")
                else:
                    item = line
                try:
                    self._lines.put(item, timeout=CLOSE_TIMEOUT)
                except queue.Full:
                    return  # the caller stopped reading; the next read times out and says so
                if item is _EOF or isinstance(item, _Broken):
                    return
        except Exception as exc:  # a decode error or a closed pipe; the reader reports it
            try:
                self._lines.put(_Broken(f"{type(exc).__name__}: {exc}"), timeout=CLOSE_TIMEOUT)
            except queue.Full:
                return

    def _next_line(self, timeout, label):
        """The next line from the worker, waiting at most `timeout` seconds and logging meanwhile."""
        started = time.monotonic()
        deadline = started + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise VllmGenerationError(
                    f"the vLLM worker did not answer {label} within {timeout:.0f} seconds, so the "
                    f"worker is being stopped."
                )
            try:
                item = self._lines.get(timeout=min(self._heartbeat, remaining))
            except queue.Empty:
                if self._log:
                    self._log(f"  vLLM: {label} still running, {time.monotonic() - started:.0f}s elapsed")
                continue
            if item is _EOF:
                code = self._exit_code()
                raise VllmGenerationError(
                    f"the vLLM worker exited while {label} (exit code {code}). Its output is above on stderr."
                )
            if isinstance(item, _Broken):
                raise VllmGenerationError(f"the vLLM worker's output broke while {label}: {item.reason}")
            return item

    def _exit_code(self):
        try:
            return self._proc.wait(timeout=CLOSE_TIMEOUT)
        except subprocess.TimeoutExpired:
            return "unknown, it did not exit within the wait"

    def _send(self, request, label):
        """Write one request line, giving up after SEND_TIMEOUT if the worker has stopped reading."""
        line = json.dumps(request) + "\n"
        failure = []

        def write():
            try:
                self._proc.stdin.write(line)
                self._proc.stdin.flush()
            except OSError as exc:
                failure.append(exc)

        writer = threading.Thread(target=write, name="vllm-worker-writer", daemon=True)
        writer.start()
        writer.join(timeout=SEND_TIMEOUT)
        if writer.is_alive():
            raise VllmGenerationError(
                f"the vLLM worker did not take {label} within {SEND_TIMEOUT:.0f} seconds, so it is "
                f"not reading its input."
            )
        if failure:
            raise VllmGenerationError(
                f"could not send {label} to the vLLM worker ({failure[0]}). It may have exited; its "
                f"output is above on stderr."
            )

    def call(self, request, *, timeout, label):
        """Send one request and return its reply, or raise with the reason it failed."""
        self._send(request, label)
        text = self._next_line(timeout, label)
        try:
            reply = json.loads(text)
        except json.JSONDecodeError as exc:
            raise VllmGenerationError(f"the vLLM worker sent a line that is not JSON while {label}: {exc}") from exc
        if not isinstance(reply, dict) or reply.get("id") != request.get("id"):
            raise VllmGenerationError(
                f"the vLLM worker answered the wrong request while {label}, so its reply cannot be used"
            )
        if reply.get("op") == "error":
            reason = reply.get("reason", "no reason given")
            if reply.get("kind") == "unavailable":
                raise VllmUnavailableError(f"{reason}. See {SETUP_DOC} for how to set up the vLLM environment.")
            raise VllmGenerationError(f"vLLM failed while {label}: {reason}")
        return reply

    def close(self, force=False):
        """Stop the worker: ask it to quit unless `force`, then kill it if it does not exit in time."""
        proc = self._proc
        if proc.poll() is None and not force:
            try:
                self._send({"op": "quit", "id": "quit"}, "the quit request")
                proc.wait(timeout=CLOSE_TIMEOUT)
            except (VllmGenerationError, subprocess.TimeoutExpired):
                force = True
        if proc.poll() is None:
            proc.kill()
            try:
                proc.wait(timeout=CLOSE_TIMEOUT)
            except subprocess.TimeoutExpired as exc:
                raise VllmGenerationError(
                    f"the vLLM worker (pid {proc.pid}) did not exit even after it was killed; it "
                    f"must be stopped by hand."
                ) from exc
        for stream in (proc.stdin, proc.stdout):
            try:
                stream.close()
            except OSError:
                pass  # the pipe is already gone; the worker is stopped either way


def collect(outputs, tok, expected):
    """Check the worker's outputs and decode them, returning `(generations, truncated_flags)`.

    The worker returns one entry per prompt, in input order, each with its request id. Every entry is
    checked here as well, because this is the process that decides whether a reply counts as an answer.
    """
    if not isinstance(outputs, list) or len(outputs) != expected:
        raise VllmGenerationError(
            f"the vLLM worker returned {len(outputs) if isinstance(outputs, list) else 'no list of'} "
            f"outputs for {expected} prompts, so the replies cannot be matched to their prompts."
        )
    seen = set()
    gens, truncated = [], []
    for out in outputs:
        if not isinstance(out, dict):
            raise VllmGenerationError("the vLLM worker sent an output that is not an object")
        request_id = out.get("request_id")
        if not isinstance(request_id, str) or request_id in seen:
            raise VllmGenerationError(
                f"the vLLM worker repeated or lost request id {request_id!r}, so the replies cannot "
                f"be matched to their prompts."
            )
        seen.add(request_id)
        ids, flag = out.get("token_ids"), out.get("truncated")
        if not isinstance(ids, list) or not all(isinstance(i, int) for i in ids):
            raise VllmGenerationError(f"request {request_id} has token ids that are not integers")
        if not isinstance(flag, bool):
            raise VllmGenerationError(f"request {request_id} has no exact truncated flag")
        gens.append(tok.decode(ids, skip_special_tokens=True))
        truncated.append(flag)
    return gens, truncated


def worker_version(python=None, worker=None):
    """The vLLM version the worker environment reports. Starts a worker, which loads no model."""
    python_path = resolve_python(python)
    script = resolve_worker(worker)
    with VllmWorker(python_path, script) as worker_proc:
        reply = worker_proc.call({"op": "version", "id": "version"}, timeout=LOAD_TIMEOUT,
                                 label="reading the vLLM version")
    version = reply.get("vllm")
    if not isinstance(version, str) or not version:
        raise VllmGenerationError("the vLLM worker did not report a version, so the run record cannot name vLLM")
    return version


def generate_with_vllm(
    model_path,
    tok,
    prompts,
    *,
    max_new=320,
    seed=0,
    stop_ids=None,
    log=None,
    heartbeat=DEFAULT_HEARTBEAT,
    timeout=DEFAULT_TIMEOUT,
    gpu_memory_utilization=0.9,
    python=None,
    worker=None,
):
    """Greedy replies for every prompt through a vLLM worker, as `(generations, truncated_flags)`.

    `model_path` is what vLLM loads (a local folder or a Hub id). `tok` is the tokenizer the engine
    already uses for the model. `python` and `worker` default to `SBZ_VLLM_PYTHON` and the worker
    script in this checkout. `stop_ids` defaults to `stop_ids_for(model_path, tok)`.

    An empty prompt list returns two empty lists without starting a worker.
    """
    if not prompts:
        return [], []
    python_path = resolve_python(python)
    script = resolve_worker(worker)

    from .firsttoken import encode_rendered, render_chat

    texts = [render_chat(tok, p) for p in prompts]
    token_ids = [
        list(encode_rendered(tok, text, truncation=True, max_length=MAX_INPUT_TOKENS)["input_ids"]) for text in texts
    ]
    stops = stop_ids_for(model_path, tok) if stop_ids is None else set(stop_ids)

    if log:
        log(f"  vLLM: starting a worker for {model_path}, {len(prompts)} prompts, {max_new} new tokens")
    with VllmWorker(python_path, script, log=log, heartbeat=heartbeat) as worker_proc:
        worker_proc.call(
            {
                "op": "load",
                "id": "load",
                "model": model_path,
                "seed": seed,
                "max_model_len": MAX_INPUT_TOKENS + max_new,
                "gpu_memory_utilization": gpu_memory_utilization,
            },
            timeout=LOAD_TIMEOUT,
            label="loading the model",
        )
        reply = worker_proc.call(
            {
                "op": "generate",
                "id": "generate",
                "prompts": token_ids,
                "max_new": max_new,
                "stop_ids": sorted(stops),
                "seed": seed,
            },
            timeout=timeout,
            label=f"generating {len(prompts)} replies",
        )
    return collect(reply.get("outputs"), tok, len(prompts))
