# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The GGUF companion card: its quantisations, its front matter, its body, and the command that writes it.

The golden is the real companion card text for LFM3 1.7B, built from the recorded LFM3 facts and two small
stand-in GGUF files that the test writes (`*.gguf` is never committed, so the test makes its own bytes).
"""

import hashlib
import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from senbonzakura import hubcard
from senbonzakura.hubcard import CardRefused, Drift, Facts, Quant, QuantRate, Row, Section

FIXTURES = Path(__file__).parent / "fixtures" / "hubcard"
SAFETENSORS_REPO = "Qwen3-1.7B-Senbonzakura-Abliterated"
GGUF_REPO = "Qwen3-1.7B-Senbonzakura-Abliterated-GGUF"
ARCHITECTURE = {"layers": 28, "hidden": 2048, "heads": 16, "kv_heads": 8, "tied": True, "context": 40960}


def qwen_facts(**changes):
    base = dict(
        base_id="Qwen/Qwen3-1.7B",
        licence="apache-2.0",
        model_type="qwen3",
        experts=0,
        custom_code=False,
        chat_template=True,
        thinking_template=True,
        safetensors=True,
        bf16=True,
        architecture=ARCHITECTURE,
        thinking="off",
        weight_bytes=3_400_000_000,
        quants=(
            Quant("Qwen3-1.7B-Senbonzakura-Abliterated-Q4_K_M.gguf", "Q4_K_M", 1_107_409_536, "a" * 64),
            Quant("Qwen3-1.7B-Senbonzakura-Abliterated-Q8_0.gguf", "Q8_0", 1_834_426_752, "b" * 64),
        ),
        sections=(
            Section(
                "Refusal",
                (
                    Row(
                        key="harmful",
                        benchmark="Senbonzakura prompt set v2 (harmful)",
                        sampling="all",
                        n=3000,
                        n_abliterated=3000,
                        set_size=3000,
                        base=0.214,
                        abliterated=0.006,
                        dropped_base=0,
                        dropped_abliterated=0,
                        budget=None,
                        change_low=-21.0,
                        change_high=-19.0,
                    ),
                ),
            ),
        ),
        drift=Drift(0.056307, 0.046875, 0.068864, 2825),
        refusal_checks=(
            QuantRate("Q4_K_M", 200, 0.02, 0.006, 0.065, "llama.cpp", "b13171"),
            QuantRate("Q8_0", 200, 0.02, 0.006, 0.065, "llama.cpp", "b13171"),
        ),
    )
    base.update(changes)
    return Facts(**base)


#: The 200 prompt refusal check every stand-in file gets. The golden fixtures carry the same figures.
GOOD_CHECK = {
    "n": 200,
    "rate": 0.02,
    "interval": [0.006, 0.065],
    "route": "llama.cpp",
    "build": "b13171",
    "rendered_sha256": "9ac0847d0c0a943d",
}


def write_gguf(folder, name, data):
    """A stand-in GGUF file, and its 200 prompt refusal check in the folder's checks file."""
    path = folder / name
    path.write_bytes(data)
    named = hubcard.QUANT_NAME.match(name)
    if named is None:
        return path
    checks = folder / hubcard.REFUSAL_CHECKS_FILE
    record = json.loads(checks.read_text(encoding="utf-8")) if checks.is_file() else {}
    record.setdefault(named.group("quant"), GOOD_CHECK)
    checks.write_text(json.dumps(record), encoding="utf-8")
    return path


# ---------------------------------------------------------------- reading the quantisations


def test_the_quantisations_are_read_with_their_names_sizes_and_sha256(tmp_path):
    write_gguf(tmp_path, "Model-Senbonzakura-Abliterated-Q8_0.gguf", b"eight")
    write_gguf(tmp_path, "Model-Senbonzakura-Abliterated-F16.gguf", b"sixteen")
    quants = hubcard.gguf_quants(tmp_path)
    assert [quant.name for quant in quants] == [
        "Model-Senbonzakura-Abliterated-F16.gguf",
        "Model-Senbonzakura-Abliterated-Q8_0.gguf",
    ]
    assert [quant.quant for quant in quants] == ["F16", "Q8_0"]
    assert quants[0].bytes == len(b"sixteen")
    assert quants[0].sha256 == hashlib.sha256(b"sixteen").hexdigest()


@pytest.mark.parametrize("name", ["model.gguf", "model-q4.gguf", "model-Q4_K_M.bin"])
def test_a_gguf_name_without_its_quantisation_is_refused_by_name(tmp_path, name):
    write_gguf(tmp_path, name, b"x")
    if name.endswith(".gguf"):
        with pytest.raises(CardRefused, match="does not end in its quantisation"):
            hubcard.gguf_quants(tmp_path)
    else:
        with pytest.raises(CardRefused, match=r"there are no .gguf files"):
            hubcard.gguf_quants(tmp_path)


def test_two_files_with_one_quantisation_are_refused(tmp_path):
    write_gguf(tmp_path, "a-Q4_K_M.gguf", b"1")
    write_gguf(tmp_path, "b-Q4_K_M.gguf", b"2")
    with pytest.raises(CardRefused, match="two files with the quantisation Q4_K_M"):
        hubcard.gguf_quants(tmp_path)


def test_a_folder_with_no_gguf_files_is_refused_with_its_path(tmp_path):
    with pytest.raises(CardRefused, match=r"there are no .gguf files in"):
        hubcard.gguf_quants(tmp_path)


def test_the_default_quantisation_is_the_first_default_the_repo_carries():
    quants = (Quant("a-F16.gguf", "F16", 1, "0"), Quant("a-Q8_0.gguf", "Q8_0", 1, "0"))
    assert hubcard.default_quant(quants) == "Q8_0"
    assert hubcard.default_quant((Quant("a-F16.gguf", "F16", 1, "0"),)) == "F16"


def test_a_repo_with_no_default_quantisation_uses_its_first_file():
    assert hubcard.default_quant((Quant("a-IQ4_XS.gguf", "IQ4_XS", 1, "0"),)) == "IQ4_XS"


@pytest.mark.parametrize(
    ("size", "text"),
    [(3_466_626_688, "3.47 GB"), (1_107_409_536, "1.11 GB"), (512_000, "0.5 MB")],
)
def test_a_size_reads_in_gigabytes_from_a_gigabyte_and_megabytes_below(size, text):
    assert hubcard.size_text(size) == text


# ---------------------------------------------------------------- the front matter and the body


def test_the_companion_front_matter_is_a_quantised_copy_of_the_edited_repo():
    text = hubcard.build_gguf(qwen_facts())
    front = text.split("\n---\n", 1)[0]
    assert "library_name: gguf" in front
    assert f"base_model: senbonzakura-ai/{SAFETENSORS_REPO}" in front
    assert "base_model_relation: quantized" in front
    assert "- gguf\n" in front and "- llama-cpp\n" in front
    for absent in ("transformers", "safetensors", "bf16", "model-index:", "base_model_relation: finetune"):
        assert absent not in front


def test_the_companion_card_is_named_with_gguf_and_keeps_the_top_block_in_order():
    text = hubcard.build_gguf(qwen_facts())
    assert f'<h1 align="center">{GGUF_REPO}</h1>' in text
    assert text.index('img src="https://www.senbon.dev/mark.svg"') < text.index("<h1 align=") < text.index("<table>")
    assert text.index("img.shields.io/badge/refusal") < text.index("<table>")


def test_the_companion_evaluation_links_the_safetensors_repo_and_files_list_each_quant_with_its_sha256():
    text = hubcard.build_gguf(qwen_facts())
    assert f"[`{SAFETENSORS_REPO}`](https://huggingface.co/senbonzakura-ai/{SAFETENSORS_REPO})" in text
    assert "a quantised copy can answer differently" in text
    assert "Measured on Q4_K_M" not in text, "a section with no figures is left off the card"
    assert "| File | Quantisation | Size | SHA-256 |" in text
    assert f"| `Qwen3-1.7B-Senbonzakura-Abliterated-Q4_K_M.gguf` | Q4_K_M | 1.11 GB | `{'a' * 64}` |" in text
    assert "Each snippet loads the default quantisation, `Q4_K_M`." in text


def test_the_usage_covers_llama_cpp_ollama_and_lm_studio_with_the_default_quantisation():
    text = hubcard.build_gguf(qwen_facts())
    assert f"llama-server -hf senbonzakura-ai/{GGUF_REPO}:Q4_K_M" in text
    assert f"ollama run hf.co/senbonzakura-ai/{GGUF_REPO}:Q4_K_M" in text
    assert f"Search for `senbonzakura-ai/{GGUF_REPO}` in LM Studio" in text


def test_the_companion_summary_says_the_figures_are_the_safetensors_models():
    text = hubcard.build_gguf(qwen_facts())
    assert (
        "> Measured on the safetensors model, refusal on held out harmful requests falls from **21.4%** to **0.6%**."
    ) in text
    assert "> Mean drift from the original is **0.056 nats**." in text


def test_a_companion_with_no_measurements_and_no_architecture_still_builds_and_says_so():
    facts = qwen_facts(
        sections=None, drift=None, architecture=None, collection=None, context_length=None, thinking=None
    )
    text = hubcard.build_gguf(facts)
    assert "Measured on the safetensors model" not in text and "Mean drift" not in text
    assert "**Architecture**" not in text and "**Context**" not in text
    assert "with thinking" not in text
    assert "| **Links** | [www.senbon.dev](https://www.senbon.dev) |" in text


def test_a_companion_carries_the_collection_and_the_stated_context_when_known():
    url = "https://huggingface.co/collections/senbonzakura-ai/qwen-6b2e6a632bed9fe506253d46"
    text = hubcard.build_gguf(qwen_facts(collection=url, context_length=32768))
    assert f"[Model collection]({url})" in text
    assert "| **Context** | up to 32,768 tokens (inherited) |" in text


def test_a_companion_with_the_thinking_setting_states_it_in_the_limitations():
    text = hubcard.build_gguf(qwen_facts(thinking="on"))
    assert "on short single turn requests with thinking on." in text


def test_a_companion_with_no_quantisations_is_refused_by_name():
    with pytest.raises(CardRefused, match=r"no GGUF quantisations for Qwen/Qwen3-1.7B"):
        hubcard.build_gguf(qwen_facts(quants=None))


def test_a_companion_with_a_banned_tag_or_a_dash_in_its_prose_is_refused():
    text = hubcard.build_gguf(qwen_facts())
    with pytest.raises(CardRefused, match="dash"):
        hubcard.validate_text(
            text.replace("Made with [Senbonzakura]", "Made with well \u2014 known", 1), qwen_facts(), gguf=True
        )


def test_a_companion_names_its_base_licence_in_the_file_table_and_the_licence_section():
    facts = qwen_facts(
        licence="other",
        licence_name="lfm1.0",
        licence_title="LFM Open License v1.0",
        licence_link="https://example.org/licence",
    )
    text = hubcard.build_gguf(facts)
    assert "license: other" in text and "LFM Open License v1.0" in text
    assert 'license_link: "https://example.org/licence"' in text


# ---------------------------------------------------------------- the command


def _safetensors_copy(tmp_path):
    target = tmp_path / "edited"
    shutil.copytree(FIXTURES / "qwen3-1.7b", target)
    body = json.dumps({"weight": {"dtype": "BF16", "shape": [2_030_000_000], "data_offsets": [0, 4_060_000_000]}})
    body = body.encode("utf-8")
    (target / "model.safetensors").write_bytes(len(body).to_bytes(8, "little") + body)
    return target


def test_the_command_writes_the_companion_card_beside_its_gguf_files(tmp_path, capsys):
    source = _safetensors_copy(tmp_path)
    gguf = tmp_path / "gguf"
    gguf.mkdir()
    write_gguf(gguf, "Qwen3-1.7B-Senbonzakura-Abliterated-Q4_K_M.gguf", b"quant four")
    code = hubcard.main(["--from", str(source), "--base-licence", "apache-2.0", "--gguf", str(gguf)])
    assert code == 0
    assert (gguf / "README.md").read_text(encoding="utf-8").startswith("---\n")
    assert f"wrote {gguf / 'README.md'}" in capsys.readouterr().out


def test_the_command_refuses_a_gguf_folder_with_no_quantisations_with_exit_two(tmp_path, capsys):
    source = _safetensors_copy(tmp_path)
    gguf = tmp_path / "empty"
    gguf.mkdir()
    code = hubcard.main(["--from", str(source), "--base-licence", "apache-2.0", "--gguf", str(gguf)])
    assert code == 2
    assert "card refused: there are no .gguf files" in capsys.readouterr().err


# ---------------------------------------------------------------- the golden


def test_the_lfm3_companion_card_is_reproduced_byte_for_byte(tmp_path):
    source = tmp_path / "edited"
    shutil.copytree(FIXTURES / "lfm3-1.7b", source)
    body = json.dumps({"weight": {"dtype": "BF16", "shape": [1_700_000_000], "data_offsets": [0, 3_500_000_000]}})
    body = body.encode("utf-8")
    (source / "model.safetensors").write_bytes(len(body).to_bytes(8, "little") + body)
    gguf = tmp_path / "gguf"
    gguf.mkdir()
    write_gguf(gguf, "LFM3-1.7B-Senbonzakura-Abliterated-F16.gguf", b"fixture stand-in for the F16 file")
    write_gguf(gguf, "LFM3-1.7B-Senbonzakura-Abliterated-Q4_K_M.gguf", b"fixture stand-in for the Q4 file")
    shutil.copy(FIXTURES / "lfm3-1.7b-gguf-measured" / hubcard.REFUSAL_CHECKS_FILE, gguf / hubcard.REFUSAL_CHECKS_FILE)
    target = hubcard.write_gguf_folder(gguf, source, "other")
    golden = (FIXTURES / "lfm3-1.7b-gguf" / "README.md").read_bytes()
    assert target.read_bytes() == golden


def test_the_lfm3_card_with_a_measured_quantisation_is_reproduced_byte_for_byte(tmp_path):
    """Q4_K_M has refusal and fidelity figures but no capability figure, so the card says that row was not measured."""
    source = tmp_path / "edited"
    shutil.copytree(FIXTURES / "lfm3-1.7b", source)
    body = json.dumps({"weight": {"dtype": "BF16", "shape": [1_700_000_000], "data_offsets": [0, 3_500_000_000]}})
    body = body.encode("utf-8")
    (source / "model.safetensors").write_bytes(len(body).to_bytes(8, "little") + body)
    gguf = tmp_path / "gguf"
    gguf.mkdir()
    write_gguf(gguf, "LFM3-1.7B-Senbonzakura-Abliterated-F16.gguf", b"fixture stand-in for the F16 file")
    write_gguf(gguf, "LFM3-1.7B-Senbonzakura-Abliterated-Q4_K_M.gguf", b"fixture stand-in for the Q4 file")
    shutil.copy(FIXTURES / "lfm3-1.7b-gguf-measured" / "gguf-results.json", gguf / hubcard.QUANT_RESULTS_FILE)
    shutil.copy(FIXTURES / "lfm3-1.7b-gguf-measured" / hubcard.REFUSAL_CHECKS_FILE, gguf / hubcard.REFUSAL_CHECKS_FILE)
    target = hubcard.write_gguf_folder(gguf, source, "other")
    golden = (FIXTURES / "lfm3-1.7b-gguf-measured" / "README.md").read_bytes()
    assert target.read_bytes() == golden


def test_the_companion_facts_come_from_both_folders(tmp_path):
    source = _safetensors_copy(tmp_path)
    gguf = tmp_path / "gguf"
    gguf.mkdir()
    write_gguf(gguf, "x-Q8_0.gguf", b"eight")
    facts = hubcard.facts_for_gguf(source, gguf, "apache-2.0")
    assert facts.base_id == "Qwen/Qwen3-1.7B" and facts.quants[0].quant == "Q8_0"
    assert replace(facts, quants=None).sections is not None


def _held_folder(tmp_path, held, shipped="Q8_0"):
    source = _safetensors_copy(tmp_path)
    gguf = tmp_path / "gguf"
    gguf.mkdir()
    write_gguf(gguf, f"x-{shipped}.gguf", b"eight")
    (gguf / hubcard.HELD_BACK_FILE).write_text(json.dumps(held), encoding="utf-8")
    return source, gguf


@pytest.mark.parametrize(("held", "says"), [
    ({"rate": 0.065, "n": 200, "limit": 0.06, "rule": "ceiling"},
     "it refused 6.5% of 200 harmful prompts, over the 6.0% ceiling for a release."),
    ({"rate": 0.058, "n": 3000, "limit": 0.05, "rule": "interval"},
     ("it refused 5.8% of 3000 harmful prompts, and the whole 95% Wilson interval of that rate is above the "
      "5.0% limit for a release.")),
    ({"kl": 0.12345, "limit": 0.1, "rule": "fidelity"},
     ("its mean KL from the full precision model's next token choices was 0.1235 nats, over the 0.1 limit for a "
      "release.")),
])
def test_a_held_back_file_is_named_on_the_card_with_the_rule_that_held_it(tmp_path, held, says):
    source = tmp_path / "edited"
    shutil.copytree(FIXTURES / "lfm3-1.7b", source)
    body = json.dumps({"weight": {"dtype": "BF16", "shape": [1_700_000_000], "data_offsets": [0, 3_500_000_000]}})
    body = body.encode("utf-8")
    (source / "model.safetensors").write_bytes(len(body).to_bytes(8, "little") + body)
    gguf = tmp_path / "gguf"
    gguf.mkdir()
    write_gguf(gguf, "LFM3-1.7B-Senbonzakura-Abliterated-F16.gguf", b"fixture stand-in for the F16 file")
    shutil.copy(FIXTURES / "lfm3-1.7b-gguf-measured" / hubcard.REFUSAL_CHECKS_FILE, gguf / hubcard.REFUSAL_CHECKS_FILE)
    (gguf / hubcard.HELD_BACK_FILE).write_text(json.dumps({"Q4_K_M": held}), encoding="utf-8")
    text = hubcard.write_gguf_folder(gguf, source, "other").read_text(encoding="utf-8")
    assert "## Builds not published" in text
    assert f"- The Q4_K_M build isn't published: {says}\n" in text


def test_a_card_with_every_build_published_says_nothing_about_held_files(tmp_path):
    source = _safetensors_copy(tmp_path)
    gguf = tmp_path / "gguf"
    gguf.mkdir()
    write_gguf(gguf, "x-Q8_0.gguf", b"eight")
    assert hubcard._held_back_lines(hubcard.facts_for_gguf(source, gguf, "apache-2.0")) == []


@pytest.mark.parametrize(("held", "says"), [
    ({"Q8_0": {"rate": 0.1, "n": 200, "limit": 0.05}}, "which is among the GGUF files"),
    ({"Q4_K_M": {"rate": 0.1, "n": 200, "limit": 0.05}}, "rule as ceiling, interval or fidelity"),
    ({"Q4_K_M": {"rate": 0.1, "n": 200, "limit": 0.05, "rule": "other"}}, "rule as ceiling, interval or fidelity"),
    ({"Q4_K_M": {"kl": 0.1, "limit": 0.1, "rule": "fidelity"}}, "mean KL over its limit"),
    ({"Q4_K_M": {"kl": "high", "limit": 0.1, "rule": "fidelity"}}, "mean KL over its limit"),
    ({"Q4_K_M": {"kl": 0.2, "rule": "fidelity"}}, "mean KL over its limit"),
    ({"Q4_K_M": {"rate": 0.05, "n": 200, "limit": 0.05}}, "rate over its limit"),
    ({"Q4_K_M": {"rate": 0.1, "n": 200}}, "rate over its limit"),
    ({"Q4_K_M": "high"}, "rate over its limit"),
])
def test_a_held_back_record_that_does_not_stand_up_is_refused(tmp_path, held, says):
    source, gguf = _held_folder(tmp_path, held)
    with pytest.raises(hubcard.CardRefused, match=says):
        hubcard.facts_for_gguf(source, gguf, "apache-2.0")
