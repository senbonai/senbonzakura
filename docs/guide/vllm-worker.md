# Running benchmark replies through vLLM

vLLM is an optional way to generate the benchmark replies on a cloud GPU. It is faster than the
transformers path on long replies, and it runs in its own process, from its own Python environment,
so the engine's own dependencies do not change.

This guide is for a cloud GPU machine. It does not work on a laptop, and it does not need to.

## What you need

- A Linux machine with an NVIDIA GPU and a driver that supports CUDA 13. A host driver on CUDA 12.8
  makes vLLM refuse to start with a message about the driver being too old.
- A card with enough memory for the model and its cache. On an 8 GB card vLLM may refuse to start at
  its defaults, with a message about no memory for the cache blocks. Use a larger card for vLLM.
- Python 3.12 and `uv`. The engine's own `uv` version works here too.

## Why it is a separate environment

vLLM pins its own versions of torch and transformers. The engine pins a newer transformers than the
newest vLLM accepts, so the two cannot be installed together. The engine therefore starts a worker
process, written in `tools/vllm/worker.py`, with the Python of a separate environment. The worker
imports vLLM, and the engine talks to it over a line protocol. Rendering the prompts, choosing the
stop tokens and reading the replies all stay in the engine, so the replies are built the same way
the transformers path builds them.

## How the worker starts

The engine has already initialised CUDA by the time it starts the worker, and a process forked from
one cannot initialise CUDA again. So the worker starts fresh, with the `spawn` method: the engine sets
`VLLM_WORKER_MULTIPROC_METHOD=spawn` in the worker's environment, unless you have already set that
variable yourself, in which case your value is used. Before it starts the worker, the engine also
collects garbage and empties its own CUDA cache, so a model it loaded for an earlier set does not
take memory from vLLM. If that release fails, the run stops with the reason and no worker starts.

## Setting it up

From the root of a source checkout of the engine:

```sh
uv venv --python 3.12 "$HOME/sbz-vllm"
uv pip sync --python "$HOME/sbz-vllm/bin/python" --require-hashes tools/vllm/requirements.txt
```

The requirements file pins vLLM 0.36.0, which was published on 25 December 2026, and every package it
needs, with hashes. Apart from vLLM itself, the file was compiled against an index cut at 18 December
2026. vLLM 0.36.0 was taken before it was seven days old because it fixes security advisories.

Then point the engine at the environment's Python:

```sh
export SBZ_VLLM_PYTHON="$HOME/sbz-vllm/bin/python"
```

## Checking it works

This starts the worker, asks it to quit, and checks that it exits cleanly. It loads no model and needs
no GPU:

```sh
echo '{"op": "quit", "id": "check"}' | "$SBZ_VLLM_PYTHON" tools/vllm/worker.py; echo "exit $?"
```

The line printed is `exit 0`. Anything else means the worker did not start, and its own message is
above it.

## When something goes wrong

| What you see | What it means | What to do |
|---|---|---|
| `no vLLM environment is set` | `SBZ_VLLM_PYTHON` is not set | Set it, as above |
| `is set to ..., which is not an executable Python` | The path is wrong, or the environment was not created | Check the path and the setup steps |
| `vLLM is not installed in the vLLM environment` | The requirements were not installed into this environment | Run the install command again |
| `torch sees no CUDA device on this machine` | The machine has no GPU, or the driver is missing | Run on a GPU machine |
| `vLLM is installed but failed to import` | The installed build does not match the driver | Check the driver version, then reinstall |
| `vLLM could not load ...` | The model did not fit, or the path is wrong | Check the memory and the model folder |
| `exited while ... (exit code N)` | The worker died | Its own output is above on stderr |
| `did not answer ... within N seconds` | The worker stopped responding | The run is stopped and the worker is killed; look at its output above |

## After a run

The engine kills the worker when a run fails or is cancelled, and asks it to quit when the run ends.
If a worker survives anyway, which should not happen, `nvidia-smi` shows it as a Python process still
holding GPU memory. Stop it by its process id before the next run.
