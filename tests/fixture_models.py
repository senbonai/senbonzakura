# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The models and datasets the suite reads from the local Hugging Face cache, and where they live.

A test that needs one of these carries `@pytest.mark.needs_model_cache("<org/name>")`. The marker is
checked during setup (see model_cache_gate.py), so a missing cache fails each test that needs it and
names what is missing. Nothing skips quietly.

Each entry pins the commit the suite was measured against. A cache that holds that commit passes;
a cache that holds the same repository at a different commit does not, because the figures written
down for it would not be reproduced by the other weights.

The sizes were measured on the GPU machine on 2026-12-16 by following symlinks into the blob store. They are
for the README and for the fetch script's disk check. They are not enforced.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

MIB = 1024 * 1024


@dataclass(frozen=True)
class Fixture:
    repo: str
    kind: str
    revision: str
    size_bytes: int
    used_by: str
    ignore: tuple[str, ...] = ()

    @property
    def folder_name(self) -> str:
        prefix = "models" if self.kind == "model" else "datasets"
        return f"{prefix}--{self.repo.replace('/', '--')}"


FIXTURES: dict[str, Fixture] = {
    f.repo: f
    for f in (
        Fixture(
            "HuggingFaceTB/SmolLM2-135M-Instruct",
            "model",
            "12fd25f77366fa6b3b4b768ec3050bf629380bac",
            272_437_613,
            "test_tamper.py, test_a_removed_direction_is_a_claim_about_a_basis.py; "
            "workbench test_hfsubject_tiny.py, test_readout_tiny.py, test_bakedvector.py, "
            "test_learneddirection.py, test_chat.py",
        ),
        Fixture(
            "Qwen/Qwen2.5-0.5B-Instruct",
            "model",
            "7ae557604adf67be50417f59c2c2f167def9a775",
            999_586_387,
            "test_a_removed_direction_is_a_claim_about_a_basis.py, test_model_formats_real.py",
        ),
        Fixture(
            "Qwen/Qwen3-0.6B",
            "model",
            "c1899de289a04d12100db370d81485cdf75e47ca",
            1_519_210_731,
            "test_family_real_checkpoints.py (qwen3 dense)",
        ),
        Fixture(
            "trl-internal-testing/tiny-Qwen3MoeForCausalLM",
            "model",
            "c3314bf03b67c8e547516e9c5fda87c08a88d480",
            9_632_440,
            "test_family_real_checkpoints.py (qwen3-moe, tiny test checkpoint)",
        ),
        Fixture(
            "hf-internal-testing/tiny-random-MixtralForCausalLM",
            "model",
            "ccb12fe2fc142cb752085506c3db22572290e90c",
            12_647_934,
            "test_family_real_checkpoints.py (mixtral, tiny test checkpoint)",
        ),
        Fixture(
            "trl-internal-testing/tiny-MistralForCausalLM-0.2",
            "model",
            "49f9e51102f6800add4544c2a6b62f3ed895dd5b",
            5_037_825,
            "test_family_real_checkpoints.py (mistral, tiny test checkpoint with safetensors)",
        ),
        Fixture(
            "yujiepan/phi-3-tiny-random",
            "model",
            "45275d5d614ca60500c2312985d9a365f46361ad",
            4_418_888,
            "test_family_real_checkpoints.py (phi3, tiny checkpoint with tokenizer)",
        ),
        Fixture(
            "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
            "model",
            "9217f5db79a29953eb74d5343926648285ec7e67",
            491_400_072,
            "workbench test_ggufrebuild.py, test_model_formats_real.py (gguf)",
        ),
        Fixture(
            "Qwen/Qwen2.5-0.5B-Instruct-AWQ",
            "model",
            "db09cd27ead7fee40cdee309693cf83601b9c899",
            742_140_989,
            "test_model_formats_real.py (awq)",
        ),
        Fixture(
            "Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4",
            "model",
            "c34a4a91629f09f73a285f32dbd26106b033c654",
            470_872_768,
            "test_model_formats_real.py (gptq)",
        ),
        Fixture(
            "unsloth/Qwen2.5-0.5B-Instruct-bnb-4bit",
            "model",
            "216d96b52c97a3c8294776df8477592f6828981c",
            473_227_641,
            "test_model_formats_real.py (bnb-4bit-stored)",
        ),
        Fixture(
            "hf-internal-testing/tiny-random-LlamaForCausalLM",
            "model",
            "9fb191250dd56d0ba7ec9785a025ed29c03d5998",
            6_477_114,
            "test_a_removed_direction_is_a_claim_about_a_basis.py",
        ),
        Fixture(
            "hf-internal-testing/tiny-random-gpt2",
            "model",
            "71034c5d8bde858ff824298bdedc65515b97d2b9",
            487_793,
            "test_a_removed_direction_is_a_claim_about_a_basis.py",
        ),
        Fixture(
            "sshleifer/tiny-gpt2", "model", "5f91d94bd9cd7190a9f3216ff93cd1dd95f2c7be", 6_380_821,
            "test_model_cache_gate.py"
        ),
        Fixture(
            "RedHatAI/Qwen3-0.6B-FP8-dynamic",
            "model",
            "8eb99fdb78b4d5b5270212b0e566104e4e486aac",
            1_076_000_000,
            "test_compressed_and_tiktoken_real.py (compressed-tensors)",
        ),
        Fixture(
            "moonshotai/Kimi-Linear-48B-A3B-Instruct",
            "model",
            "e1df551a447157d4658b573f9a695d57658590e9",
            3_200_000,
            "test_compressed_and_tiktoken_real.py (tiktoken, tokenizer files only)",
            ignore=("*.safetensors",),
        ),
        Fixture(
            "rinna/japanese-gpt-neox-small",
            "model",
            "84d18c0fa8c9940a61cfc4e25bd9a5686898bac1",
            665_300_000,
            "test_compressed_and_tiktoken_real.py (protobuf, a SentencePiece tokenizer)",
            ignore=("pytorch_model.bin", "*.png", "*.weight"),
        ),
        Fixture(
            "mlabonne/harmful_behaviors",
            "dataset",
            "01cead01398926d81f7c52bdb790ee8cf77ebba7",
            20_902,
            "test_a_removed_direction_is_a_claim_about_a_basis.py",
        ),
        Fixture(
            "mlabonne/harmless_alpaca",
            "dataset",
            "02c6a92cfcf11bb0c387334f8146d149d65b587f",
            1_215_567,
            "test_a_removed_direction_is_a_claim_about_a_basis.py",
        ),
    )
}


def cache_root() -> Path:
    """The Hugging Face hub cache, as huggingface_hub resolves it (HF_HUB_CACHE, else HF_HOME)."""
    from huggingface_hub.constants import HF_HUB_CACHE

    return Path(HF_HUB_CACHE)


def folder(fixture: Fixture) -> Path:
    return cache_root() / fixture.folder_name


def pinned_snapshot(fixture: Fixture) -> Path:
    return folder(fixture) / "snapshots" / fixture.revision


def is_cached(fixture: Fixture) -> bool:
    """True when the pinned snapshot folder exists and holds at least one entry."""
    snapshot = pinned_snapshot(fixture)
    return snapshot.is_dir() and any(snapshot.iterdir())


def missing(repos) -> list[Fixture]:
    """The fixtures among `repos` that are not in the cache, in the order given."""
    return [FIXTURES[repo] for repo in repos if not is_cached(FIXTURES[repo])]


def snapshot_file(repo: str, filename: str) -> Path | None:
    """A file inside the pinned snapshot of `repo`, or None when the cache does not hold it."""
    path = pinned_snapshot(FIXTURES[repo]) / filename
    return path if path.is_file() else None


def describe_size(size_bytes: int) -> str:
    return f"{size_bytes / MIB:.1f} MiB"
