# Test suite: the model cache

Some tests load a real, small language model or read a real dataset. Those files are not in the repository. They come from the local Hugging Face cache, which is the folder `huggingface_hub` uses for downloads (`HF_HUB_CACHE`, or `HF_HOME/hub`).

This page covers what happens when a model is missing, how to fetch them, and how to run the suite without them on purpose.

## What happens when a model is missing

Tests that need a cached model or dataset carry a marker:

```python
@pytest.mark.needs_model_cache("HuggingFaceTB/SmolLM2-135M-Instruct")
def test_something_that_needs_the_real_model(...):
    ...
```

Before a marked test runs, its setup checks the cache for every model and dataset in its marker. If one is missing, the test is reported as an error, and the error lists what is missing:

```
ERROR at setup of test_the_real_worker_answers_with_a_real_model_and_stops_when_asked
1 model or dataset(s) this test needs are not in the local Hugging Face cache (~/.cache/huggingface/hub):
  - HuggingFaceTB/SmolLM2-135M-Instruct (model, about 259.8 MiB), expected at .../snapshots/12fd25f7...

Fetch them all once with: python tests/fetch_fixture_models.py
Or skip the tests that need them on purpose with --allow-missing-model-cache.
```

The rest of the suite still runs, and the summary counts every such error, so a run with a missing cache can never end green. The check is per test rather than a stop before collection because, under pytest-xdist, a worker that exits during collection crashes the run with an internal error instead of a message.

A test that needs a model never skips quietly. If the model is present but fails to load, the test fails with the loader's own error. The old behaviour, where a missing model turned into a skip, is gone on purpose.

## Fetching the models

From the repository root:

```
python tests/fetch_fixture_models.py --dry-run   # list what is missing, download nothing
python tests/fetch_fixture_models.py             # download what is missing
```

The script is safe to run again. It checks that the disk has room for the rest plus 1 GiB of headroom before it starts, then downloads each missing model at its pinned commit. Use the Python that has `huggingface_hub` installed, such as the suite's virtual environment.

Set `HF_HOME` first if the cache should live somewhere other than the default folder.

## Running without the models on purpose

```
python -m pytest --allow-missing-model-cache
```

With this flag the run goes ahead. Each test that needs a missing model is reported as skipped, and the reason is printed in the summary:

```
SKIPPED [1] tests/test_tamper.py:...: needs HuggingFaceTB/SmolLM2-135M-Instruct, which is not in the local Hugging Face cache; run python tests/fetch_fixture_models.py to fetch it, or pass --allow-missing-model-cache to skip these tests on purpose
```

Use the flag for a quick check on a machine that cannot hold the models. Do not use it on a machine that is meant to prove the real-model results. A skipped test proves nothing.

## When the Hugging Face hub cannot be reached

Some tests also ask the hub whether a model is there, or fetch a model the cache does not hold yet. If the hub does not answer, those tests fail and say so, with the exception name. The network is outside this repository, so the same rule applies: a test that cannot reach the hub has not proved anything.

```
python -m pytest --allow-unreachable-hub
```

With this flag those tests are skipped instead, and the reason is printed in the summary. It is a separate flag from `--allow-missing-model-cache`, so skipping for an offline machine does not also hide a missing cache.

## The fixture list

Every model and dataset the suite reads from the cache, pinned to the commit the figures were measured against. Sizes were measured on the test machine on 2026-12-16 by following the symlinks into the blob store.

| Repository | Kind | Pinned commit | Size | Read by |
|---|---|---|---|---|
| HuggingFaceTB/SmolLM2-135M-Instruct | model | 12fd25f7 | 259.8 MiB | test_tamper.py, test_a_removed_direction_is_a_claim_about_a_basis.py |
| Qwen/Qwen2.5-0.5B-Instruct | model | 7ae55760 | 953.2 MiB | test_a_removed_direction_is_a_claim_about_a_basis.py, test_model_formats_real.py |
| Qwen/Qwen2.5-0.5B-Instruct-GGUF | model | 9217f5db | 468.6 MiB | test_model_formats_real.py (gguf) |
| Qwen/Qwen2.5-0.5B-Instruct-AWQ | model | db09cd27 | 707.7 MiB | test_model_formats_real.py (awq) |
| Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4 | model | c34a4a91 | 449.1 MiB | test_model_formats_real.py (gptq) |
| unsloth/Qwen2.5-0.5B-Instruct-bnb-4bit | model | 216d96b5 | 451.3 MiB | test_model_formats_real.py (bnb-4bit-stored) |
| hf-internal-testing/tiny-random-LlamaForCausalLM | model | 9fb19125 | 6.2 MiB | test_a_removed_direction_is_a_claim_about_a_basis.py |
| hf-internal-testing/tiny-random-gpt2 | model | 71034c5d | 0.5 MiB | test_a_removed_direction_is_a_claim_about_a_basis.py |
| sshleifer/tiny-gpt2 | model | 5f91d94b | 6.1 MiB | test_model_cache_gate.py |
| mlabonne/harmful_behaviors | dataset | 01cead01 | 0.0 MiB | test_a_removed_direction_is_a_claim_about_a_basis.py |
| mlabonne/harmless_alpaca | dataset | 02c6a92c | 1.2 MiB | test_a_removed_direction_is_a_claim_about_a_basis.py |

Total: 3,464,247,667 bytes (about 3.2 GiB, or 3.5 GB in decimal units).

The full list with complete commit hashes is in `tests/fixture_models.py`. A model is "present" when the pinned commit's folder exists in the cache and is not empty. The check does not rehash the weights, so a damaged download that still has its files will pass the check and fail at load time.

## Where the check lives

| Piece | File |
|---|---|
| The fixture list and cache paths | `tests/fixture_models.py` |
| The marker check and the skip flag | `tests/model_cache_gate.py` |
| The fetch script | `tests/fetch_fixture_models.py` |
| Hooks for the suite | `tests/conftest.py` |
| Marker registration | `[tool.pytest.ini_options]` in `pyproject.toml` |

To add a model, add an entry to `FIXTURES` with its pinned commit, then add the marker to the tests that read it. A marker that names an unknown repository stops the collection with an error that says which file to edit.
