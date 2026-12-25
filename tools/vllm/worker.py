# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The vLLM worker: the one process that imports vLLM.

The engine runs this script with the Python of a separate environment (see docs/guide/vllm-worker.md),
because vLLM pins its own torch and transformers, and the engine's pins cannot hold both. The worker
imports nothing from the engine and nothing outside the standard library, so the two environments
share no code except the protocol below.

PROTOCOL. One JSON object per line on stdin, one per line on stdout, one request at a time. Every
request carries an `id`, and the reply echoes it.

    {"op": "load", "id": ..., "model": ..., "seed": ..., "max_model_len": ...,
     "gpu_memory_utilization": ...}                    -> {"op": "ready", "id": ...}
    {"op": "generate", "id": ..., "prompts": [[token ids], ...], "max_new": ...,
     "stop_ids": [...], "seed": ...}                   -> {"op": "result", "id": ..., "outputs": [...]}
    {"op": "version", "id": ...}                       -> {"op": "version", "id": ..., "vllm": "x.y.z"}
    {"op": "quit", "id": ...}                          -> exits, no reply

Each output is `{"request_id": str, "token_ids": [...], "truncated": bool}`, in the order the prompts
were sent. A failure is `{"op": "error", "id": ..., "kind": ..., "reason": ...}`, where `kind` is
`unavailable` (vLLM, torch or CUDA is missing here) or `failed` (anything else).

WHY THE PROTOCOL IS ON ITS OWN DESCRIPTOR. vLLM prints to standard output. Before anything else runs,
`main` gives the protocol a duplicate of the original standard output and points standard output at
standard error, so a stray print from vLLM cannot be read as a reply.

WHAT IT DOES TO THE OUTPUT. Greedy decoding (temperature 0) on the model's own generation config, the
same base the transformers path uses. Truncation is exact: an output is truncated when vLLM reports
finish reason `length`, and any other reason is a failure rather than a guess.
"""

from __future__ import annotations

import json
import os
import sys


class WorkerError(Exception):
    """A request that failed, with the kind the engine uses to pick its error type."""

    def __init__(self, kind, reason):
        super().__init__(reason)
        self.kind = kind
        self.reason = reason


def import_vllm():
    """The vLLM package, or a `WorkerError` that says it is missing or broken."""
    try:
        import vllm
    except ImportError as exc:
        raise WorkerError("unavailable", "vLLM is not installed in the vLLM environment") from exc
    except Exception as exc:
        raise WorkerError(
            "unavailable", f"vLLM is installed but failed to import ({type(exc).__name__}: {exc})"
        ) from exc
    return vllm


def vllm_version():
    """The vLLM version this environment has, which a run record names."""
    version = getattr(import_vllm(), "__version__", None)
    if not isinstance(version, str) or not version:
        raise WorkerError("failed", "vLLM does not report its version")
    return version


def load(req):
    """Load the model under vLLM, or raise `WorkerError` saying what is missing."""
    try:
        import torch
    except ImportError as exc:
        raise WorkerError("unavailable", "torch is not installed in the vLLM environment") from exc
    if not torch.cuda.is_available():
        raise WorkerError("unavailable", "torch sees no CUDA device on this machine")
    vllm = import_vllm()
    try:
        return vllm.LLM(
            model=req["model"],
            dtype="bfloat16",
            seed=req["seed"],
            enable_prefix_caching=False,
            trust_remote_code=False,
            max_model_len=req["max_model_len"],
            gpu_memory_utilization=req["gpu_memory_utilization"],
        )
    except Exception as exc:
        raise WorkerError("failed", f"vLLM could not load {req['model']}: {type(exc).__name__}: {exc}") from exc


def collect(outputs, expected):
    """Check vLLM's outputs and turn each into the reply shape, in the order given.

    A mismatch in count, a repeated request id, a reply with other than one completion, or a finish
    reason that is neither `stop` nor `length` all raise, because any of them means the replies cannot
    be matched to their prompts or their finish cannot be told.
    """
    if len(outputs) != expected:
        raise WorkerError(
            "failed",
            f"vLLM returned {len(outputs)} outputs for {expected} prompts, so the replies cannot "
            f"be matched to their prompts",
        )
    seen = set()
    result = []
    for out in outputs:
        request_id = str(out.request_id)
        if request_id in seen:
            raise WorkerError("failed", f"vLLM returned request id {request_id} twice")
        seen.add(request_id)
        if len(out.outputs) != 1:
            raise WorkerError(
                "failed",
                f"request {request_id} returned {len(out.outputs)} completions, one was asked for",
            )
        completion = out.outputs[0]
        if completion.finish_reason == "stop":
            truncated = False
        elif completion.finish_reason == "length":
            truncated = True
        else:
            raise WorkerError(
                "failed",
                f"request {request_id} finished with reason {completion.finish_reason!r}, which is "
                f"neither a stop token nor the token budget",
            )
        result.append(
            {
                "request_id": request_id,
                "token_ids": [int(t) for t in completion.token_ids],
                "truncated": truncated,
            }
        )
    return result


def generate(llm, req):
    """Greedy replies for the token ids in `req`, built on the model's own sampling defaults."""
    prompts = req["prompts"]
    params = llm.get_default_sampling_params()
    params.temperature = 0.0
    params.max_tokens = req["max_new"]
    params.stop_token_ids = sorted(req["stop_ids"])
    params.seed = req["seed"]
    inputs = [{"prompt_token_ids": ids} for ids in prompts]
    try:
        outputs = llm.generate(inputs, params, use_tqdm=False)
    except Exception as exc:
        raise WorkerError("failed", f"generate failed: {type(exc).__name__}: {exc}") from exc
    return collect(outputs, len(prompts))


def parse_request(raw):
    """One request line as a dict, or a `WorkerError` when it is not a JSON object."""
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise WorkerError("failed", "a request must be a JSON object")
    return parsed


def answer(req, llm):
    """The reply to one request, and the model that stays loaded after it."""
    op = req.get("op")
    if op == "version":
        return {"op": "version", "vllm": vllm_version()}, llm
    if op == "load":
        return {"op": "ready"}, load(req)
    if op == "generate":
        if llm is None:
            raise WorkerError("failed", "generate was asked before the model was loaded")
        return {"op": "result", "outputs": generate(llm, req)}, llm
    raise WorkerError("failed", f"unknown request {op!r}")


def serve(lines, protocol):
    """Answer each request line on `protocol` until a quit request or the end of input."""
    llm = None
    for raw in lines:
        req = {}
        try:
            req = parse_request(raw)
            if req.get("op") == "quit":
                return 0
            reply, llm = answer(req, llm)
        except WorkerError as exc:
            reply = {"op": "error", "kind": exc.kind, "reason": exc.reason}
        except Exception as exc:
            reply = {"op": "error", "kind": "failed", "reason": f"{type(exc).__name__}: {exc}"}
        reply["id"] = req.get("id")
        protocol.write(json.dumps(reply) + "\n")
        protocol.flush()
    return 0


def main():
    protocol = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return serve(sys.stdin, protocol)


if __name__ == "__main__":
    sys.exit(main())
