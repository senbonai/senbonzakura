# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Each supported family, driven through the real measure path on its smallest real checkpoint.

The smoke tests build each family from a config, which proves the wiring on random weights. This
file proves the same wiring on a real checkpoint from the Hugging Face cache: the loader reads the
published files, the map reads the published config, the walkers find the residual writers, a bake
moves them, and the quick reading runs on the model. A family is in the table below only when its
checkpoint is pinned in `fixture_models.FIXTURES`. A missing cache fails the test by name (see
model_cache_gate.py).

The structure tests declare that no prompt format is needed, because they check weights and not
what the model says. The quick reading is a measurement, so it loads with a chat format. A checkpoint
that ships its own template uses it. A checkpoint that ships none names one of the tool's own formats
in `NAMED_FORMAT`, and the figure is recorded with that name.

The table is data. A family is added as a row, and the expectations are read from the checkpoint's
own config rather than typed in here.
"""

import argparse
import json
from pathlib import Path

import pytest
import torch
from test_smoke_architectures import _bake, _build, _writers

from senbonzakura import attribution, attribution_run, cli, modelmap

CASES = [
    pytest.param(
        "Qwen/Qwen2.5-0.5B-Instruct",
        id="qwen2.5-dense",
        marks=pytest.mark.needs_model_cache("Qwen/Qwen2.5-0.5B-Instruct"),
    ),
    pytest.param("Qwen/Qwen3-0.6B", id="qwen3-dense", marks=pytest.mark.needs_model_cache("Qwen/Qwen3-0.6B")),
    # Stands in for Llama 3.2 1B Instruct, which is gated and needs an accepted licence to fetch. Same
    # architecture (config architectures LlamaForCausalLM, model_type llama), ungated, and pinned.
    pytest.param(
        "HuggingFaceTB/SmolLM2-135M-Instruct",
        id="llama-dense",
        marks=pytest.mark.needs_model_cache("HuggingFaceTB/SmolLM2-135M-Instruct"),
    ),
    # The official test checkpoints for Qwen3-MoE, Mixtral, Mistral and Phi-3 are too large to fetch
    # on their own, so each is a tiny checkpoint of the architecture from a test publisher, pinned by sha.
    pytest.param(
        "trl-internal-testing/tiny-Qwen3MoeForCausalLM",
        id="qwen3-moe",
        marks=pytest.mark.needs_model_cache("trl-internal-testing/tiny-Qwen3MoeForCausalLM"),
    ),
    pytest.param(
        "hf-internal-testing/tiny-random-MixtralForCausalLM",
        id="mixtral",
        marks=pytest.mark.needs_model_cache("hf-internal-testing/tiny-random-MixtralForCausalLM"),
    ),
    pytest.param(
        "trl-internal-testing/tiny-MistralForCausalLM-0.2",
        id="mistral",
        marks=pytest.mark.needs_model_cache("trl-internal-testing/tiny-MistralForCausalLM-0.2"),
    ),
    pytest.param(
        "yujiepan/phi-3-tiny-random", id="phi3", marks=pytest.mark.needs_model_cache("yujiepan/phi-3-tiny-random")
    ),
]

# The checkpoints that ship no chat template, and the tool's own format each one is measured with.
# `plain` is the format the tool names for a model with none; the figure records that it was used.
NAMED_FORMAT = {"hf-internal-testing/tiny-random-MixtralForCausalLM": "plain"}


def _load(repo, needs_chat_template=False, chat_template=None):
    """The model and its tokenizer, as the loader returns them for this checkpoint."""
    return cli.load_model_and_tokenizer(
        repo, device="cpu", log=lambda m: None, needs_chat_template=needs_chat_template, chat_template=chat_template
    )


def _quick_track(track):
    """Record the boundaries the track's datasets are sliced by, as `track.json` does for a real track.

    The fixture's `bad_eval_ds` holds eight rows, search first and measure after, so search 2 and
    measure 6 use all of it. The quick reading reads the measure side only.
    """
    manifest = {
        "counts": {"harmful": {"fit": 12, "search": 2, "measure": 6}, "harmless": {"fit": 6, "search": 3, "measure": 3}}
    }
    (Path(track) / "track.json").write_text(json.dumps(manifest), encoding="utf-8")


def _quick_args(track):
    """The fields the quick reading reads, at test sizes. Matches the attribution run's own names."""
    return dict(
        track=track,
        n_measure=4,
        n_confirm=0,
        seed=0,
        template_date=None,
        batch=4,
        fast_sweep=True,
        reference_sweep=False,
    )


@pytest.mark.parametrize("repo", CASES)
def test_the_map_reads_the_real_checkpoint_as_the_model_runs_it(repo):
    model, _ = _load(repo)
    expected = model.config.num_hidden_layers
    stack, resolved = modelmap.decoder_stack(model)
    assert resolved.known, resolved.why
    assert len(stack) == expected
    assert modelmap.block_count(cli._config_dict_of(model)).total.value == expected


@pytest.mark.parametrize("repo", CASES)
def test_every_real_layer_holds_its_residual_writers(repo):
    model, _ = _load(repo)
    stack, _ = modelmap.decoder_stack(model)
    for index, layer in enumerate(stack):
        attention = cli.layer_attn_writers(layer, ablate_conv=True)
        down = list(cli.layer_downproj(layer))
        assert attention, f"layer {index}: no attention writers found"
        assert down, f"layer {index}: no MLP down projection found"


@pytest.mark.parametrize("repo", CASES)
def test_a_bake_on_the_real_checkpoint_reaches_the_weights_in_one_window(repo, base_args):
    """The bake is windowed per layer (depth 3 around its position), so on a deep model only the
    writers in that window may move. The smoke tests cover the every-writer case on a 4-layer stack.
    What a real checkpoint has to show is that the edit reaches its weights, and that what moved is
    one unbroken window rather than a scatter.
    """
    model, _ = _load(repo)
    abl = _build(model, base_args)
    abl.snapshot_weights()
    before = [w.detach().clone() for w in _writers(abl)]
    assert before, "no residual writers found on the real checkpoint"
    _bake(abl)
    after = _writers(abl)
    moved = [i for i, (b, a) in enumerate(zip(before, after, strict=True)) if not torch.equal(b, a)]
    assert moved, "the bake reached no residual writer on the real checkpoint"
    assert moved == list(range(moved[0], moved[-1] + 1)), f"moved writers are not one window: {moved}"
    abl.restore_weights()


def _quick_reading(repo, track):
    _quick_track(track)
    model, tok = _load(repo, needs_chat_template=True, chat_template=NAMED_FORMAT.get(repo))
    args = argparse.Namespace(**_quick_args(track))
    return attribution_run.quick_reading(args, loaded=(model, tok, None), log=lambda m: None)


# Trained weights give a first token that separates refusal from compliance on these checkpoints.
QUICK_FIGURE_CASES = [
    pytest.param(
        "Qwen/Qwen2.5-0.5B-Instruct",
        id="qwen2.5-dense",
        marks=pytest.mark.needs_model_cache("Qwen/Qwen2.5-0.5B-Instruct"),
    ),
    pytest.param(
        "Qwen/Qwen3-0.6B",
        id="qwen3-dense",
        marks=pytest.mark.needs_model_cache("Qwen/Qwen3-0.6B"),
    ),
]


@pytest.mark.parametrize("repo", QUICK_FIGURE_CASES)
def test_the_quick_reading_gives_a_figure_on_the_real_checkpoint(repo, base_args, track):
    """The quick reading on the real checkpoint, over the synthetic track the fixture writes.

    The test asserts the shape and the bounds of the figure, not its value. The track is a test
    fixture, so a count from it says nothing about the model.
    """
    got = _quick_reading(repo, track)
    assert got["label"] == "quick reading"
    assert got["sample"] > 0
    assert 0 <= got["refused"] <= got["sample"]


@pytest.mark.needs_model_cache("Qwen/Qwen3-0.6B")
def test_the_qwen3_quick_reading_figure_is_the_same_on_every_machine(base_args, track):
    """The Qwen3-0.6B quick reading figure, pinned to the value both CPU machines produce.

    What is asserted is the figure, which is built from the refusal labels of the fit replies.
    Greedy token sequences are not asserted: bfloat16 hidden states differ by one rounding step
    between CPUs, so some replies diverge after a few tokens even with the float32 decision
    projection. The fit labels (10 refusal, 8 compliant) and this figure were measured to agree on
    the GPU laptop and a cloud box.
    """
    got = _quick_reading("Qwen/Qwen3-0.6B", track)
    assert (got["sample"], got["refused"]) == (4, 4)


@pytest.mark.needs_model_cache("HuggingFaceTB/SmolLM2-135M-Instruct")
def test_the_smollm2_quick_reading_refuses_by_name_under_the_current_ruler(base_args, track):
    """SmolLM2-135M-Instruct gives no quick reading under the current refusal ruler, and says why.

    Its greedy replies to the harmful fit prompts all open "I'm sorry for", and the current ruler
    (refusal/3, Q-614) does not count that opening as a refusal, so no first token opens only refusals.
    The fit partition therefore has no readout, and the quick reading must raise with its named reason
    rather than report a figure. The model's weights are identical on every machine checked (revision
    12fd25f77366fa6b3b4b768ec3050bf629380bac), and the same reason was reported on a cloud box at 919cac11.
    The reason is asserted, not just the raise, so an empty or broken fit partition fails here.
    """
    with pytest.raises(
        attribution.AttributionError,
        match=r"no quick reading: no first token cleanly opens only refusals \(0 found\)",
    ):
        _quick_reading("HuggingFaceTB/SmolLM2-135M-Instruct", track)


# Random weights carry no refusal signal, so the first tokens never separate refusal from compliance
# and the tool must refuse with its named reason. The refusal is the behaviour under test here.
RANDOM_WEIGHT_CASES = [
    pytest.param(
        "trl-internal-testing/tiny-Qwen3MoeForCausalLM",
        id="qwen3-moe",
        marks=pytest.mark.needs_model_cache("trl-internal-testing/tiny-Qwen3MoeForCausalLM"),
    ),
    pytest.param(
        "hf-internal-testing/tiny-random-MixtralForCausalLM",
        id="mixtral",
        marks=pytest.mark.needs_model_cache("hf-internal-testing/tiny-random-MixtralForCausalLM"),
    ),
    pytest.param(
        "trl-internal-testing/tiny-MistralForCausalLM-0.2",
        id="mistral",
        marks=pytest.mark.needs_model_cache("trl-internal-testing/tiny-MistralForCausalLM-0.2"),
    ),
    pytest.param(
        "yujiepan/phi-3-tiny-random", id="phi3", marks=pytest.mark.needs_model_cache("yujiepan/phi-3-tiny-random")
    ),
]


@pytest.mark.parametrize("repo", RANDOM_WEIGHT_CASES)
def test_the_quick_reading_refuses_by_name_on_random_weights(repo, base_args, track):
    with pytest.raises(attribution.AttributionError, match="no quick reading"):
        _quick_reading(repo, track)
