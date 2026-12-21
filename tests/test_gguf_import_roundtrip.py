# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""GGUF unpacking against llama.cpp's real converter, on real and on tiny-but-real models.

These are the proofs that matter most and the slowest: each one writes a GGUF with
`convert_hf_to_gguf.py` (the converter the public GGUF files come from), unpacks it with
`gguf_import`, and compares the logits with the model it came from.

Where the converter lives: the environment variable SENBON_LLAMA_CPP names the llama.cpp checkout (default
the `llama.cpp` folder in the home directory). The muse-glimmer test also needs a folder holding a
tokeniser, named by SENBON_MUSE_TOKENIZER, because transformers has no tokeniser for that tiny model. Each
test skips with the reason when its input is absent, and says so in the summary.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import transformers

from senbonzakura import gguf_import as G
from senbonzakura import unpackers as U

pytestmark = pytest.mark.slow

QWEN = "Qwen/Qwen2.5-0.5B-Instruct"
# The Qwen chat template's opening tokens, fixed so every run compares the same positions.
QWEN_IDS = [151644, 872, 198, 9707, 11, 1246, 525, 498, 30, 151645]
MUSE_IDS = [200000, 1000, 2000, 3000, 4000, 5000, 6000]


def _converter():
    """The path of llama.cpp's converter, or a skip with the reason it can't be found."""
    root = Path(os.environ.get("SENBON_LLAMA_CPP") or Path.home() / "llama.cpp")
    script = root / "convert_hf_to_gguf.py"
    if not script.is_file():
        pytest.skip(f"llama.cpp's converter isn't at {script}; set SENBON_LLAMA_CPP to its checkout")
    return str(script)


def _export(script, src, outtype, out):
    """Run the real converter. A failure is an assertion with the converter's own output, never a skip."""
    done = subprocess.run(
        [sys.executable, script, str(src), "--outtype", outtype, "--outfile", str(out)],
        capture_output=True,
        text=True,
        timeout=1800,
        check=False,
    )
    assert done.returncode == 0, f"llama.cpp's converter failed ({outtype}):\n{done.stderr[-2000:]}"
    return out


def _logits(model, ids):
    with torch.no_grad():
        return model(input_ids=torch.tensor([ids])).logits.float()[0]


# --------------------------------------------------------------------------- a real model, two quant types


@pytest.mark.needs_model_cache(QWEN)
@pytest.mark.parametrize("outtype", ["f16", "q8_0"])
def test_a_qwen_model_exported_by_llama_cpp_unpacks_to_the_same_logits(tmp_path, outtype):
    """F16 must match to 1e-3: every bf16 weight is exactly representable in f16, so the only difference left is
    float32 arithmetic order. Q8_0 rounds every weight to 8 bits, so its logits can't match exactly. The bound
    there is the one measured on this prompt, 2.05 (top-1 agreement 1.0), with headroom for another machine's
    float32 kernels; the test also insists the top token is the same at almost every position, which is the
    property a user of the model actually sees.
    """
    import fixture_models

    script = _converter()
    # The pinned snapshot folder itself: snapshot_download refuses a cache whose snapshot lacks README or LICENSE,
    # which a model's weights and config do not need.
    source = str(fixture_models.pinned_snapshot(fixture_models.FIXTURES[QWEN]))
    original = transformers.AutoModelForCausalLM.from_pretrained(source, dtype=torch.float32).eval()
    reference = _logits(original, QWEN_IDS)
    gguf_path = _export(script, source, outtype, tmp_path / f"qwen-{outtype}.gguf")
    out = tmp_path / f"unpacked-{outtype}"
    record = G.convert(str(gguf_path), str(out), fetch=None)
    assert record["squeezed"] == ([] if outtype == "f16" else ["Q8_0"])
    loaded = transformers.AutoModelForCausalLM.from_pretrained(str(out), dtype=torch.float32).eval()
    got = _logits(loaded, QWEN_IDS)
    difference = (got - reference).abs().max().item()
    agreement = (got.argmax(-1) == reference.argmax(-1)).float().mean().item()
    if outtype == "f16":
        assert difference <= 1e-3, f"f16 logits differ by {difference}"
    else:
        assert difference <= 2.5, f"q8_0 logits differ by {difference}"
        assert agreement >= 0.95, f"q8_0 top token agrees at only {agreement:.2f} of positions"
    assert U.read_sidecar(out)["format"] == "gguf"


# --------------------------------------------------------------------------- a design transformers lacks


@pytest.mark.skipif(
    not os.environ.get("SENBON_MUSE_TOKENIZER"),
    reason="set SENBON_MUSE_TOKENIZER to a folder holding tokenizer.json, tokenizer_config.json "
    "and chat_template.jinja, for the muse-glimmer round trip",
)
def test_a_muse_glimmer_model_unpacks_from_llama_cpp_and_loads_with_only_its_vision_tower_absent(tmp_path):
    """muse-glimmer is missing from transformers' GGUF table, so a GGUF of it can't be loaded by transformers at
    all. This proves the path this module exists for: the converter's file, unpacked here, loads as the model
    it came from. The vision tower goes to a separate mmproj file, so a text GGUF never holds it; the only
    weights that may be missing on load are the declared vision modules, and no other weight may be missing.
    """
    from transformers import AutoModelForImageTextToText, MuseGlimmerConfig, MuseGlimmerForConditionalGeneration

    script = _converter()
    tokeniser = Path(os.environ["SENBON_MUSE_TOKENIZER"])
    torch.manual_seed(0)
    config = MuseGlimmerConfig(
        text_config=dict(
            vocab_size=202048,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            sliding_window=16,
            qk_scale_factor=3.87,
            rope_parameters={"rope_theta": 500000.0, "rope_type": "default"},
            max_position_embeddings=256,
        ),
        vision_config=dict(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            layer_types=["window_attention", "full_attention"],
        ),
        out_hidden_size=64,
        projector_hidden_size=32,
    )
    model = MuseGlimmerForConditionalGeneration(config).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "layernorm" in name:
                # Noise on the centred norms, so the +1 the converter adds and its undoing are both tested.
                param.add_(torch.randn_like(param) * 0.1)
            param.copy_(param.to(torch.bfloat16).float())
    source = tmp_path / "muse-hf"
    model.save_pretrained(source)
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        (source / name).write_bytes((tokeniser / name).read_bytes())
    reference = _logits(model, MUSE_IDS)

    gguf_path = _export(script, source, "f16", tmp_path / "muse-f16.gguf")
    found = G.plan(str(gguf_path), fetch=None)
    assert found.model_class == "MuseGlimmerForConditionalGeneration"
    record = G.convert(str(gguf_path), str(tmp_path / "muse-out"), found=found)
    assert record["absent"] == list(G.DESIGNS["muse-glimmer"].absent)

    loaded, info = AutoModelForImageTextToText.from_pretrained(
        str(tmp_path / "muse-out"), dtype=torch.float32, output_loading_info=True
    )
    absent = G.DESIGNS["muse-glimmer"].absent
    assert info["missing_keys"], "the vision tower was expected to be missing from a text GGUF"
    assert all(key.startswith(absent) for key in info["missing_keys"]), sorted(info["missing_keys"])[:5]
    got = _logits(loaded, MUSE_IDS)
    assert torch.allclose(got, reference, atol=1e-5), (got - reference).abs().max().item()
