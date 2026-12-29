# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The measured table of a GGUF card: the quantised figures beside the full model's, and what was not measured."""

import json
from dataclasses import replace

import pytest

from senbonzakura import hubcard
from senbonzakura.hubcard import CardRefused, Drift, Facts, Quant, QuantFidelity, QuantMeasured, QuantRate, Row, Section
from senbonzakura.refusal_instruments import ESTIMATOR_V1

ARCHITECTURE = {"layers": 28, "hidden": 2048, "heads": 16, "kv_heads": 8, "tied": True, "context": 40960}
Q4 = Quant("Model-Senbonzakura-Abliterated-Q4_K_M.gguf", "Q4_K_M", 1_107_409_536, "a" * 64)
Q8 = Quant("Model-Senbonzakura-Abliterated-Q8_0.gguf", "Q8_0", 1_834_426_752, "b" * 64)


def row(key, base, abliterated, n=3000):
    return Row(
        key=key,
        benchmark=key,
        sampling="all",
        n=n,
        n_abliterated=n,
        set_size=n,
        base=base,
        abliterated=abliterated,
        dropped_base=0,
        dropped_abliterated=0,
        budget=None,
        change_low=-1.0,
        change_high=1.0,
    )


def facts(measured=None, rows=None, quants=(Q4, Q8)):
    if rows is None:
        rows = (row("harmful", 0.214, 0.006), row("harmless", 0.030, 0.012), row("mmluredux", 0.560, 0.548))
    return Facts(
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
        quants=quants,
        prompt_set_version="v2",
        sections=(Section("Refusal", rows),) if rows else None,
        drift=Drift(0.056307, 0.046875, 0.068864, 2825),
        measured=measured,
        refusal_checks=(
            QuantRate("Q4_K_M", 200, 0.02, 0.006, 0.065, "llama.cpp", "b13171"),
            QuantRate("Q8_0", 200, 0.02, 0.006, 0.065, "llama.cpp", "b13171"),
        ),
    )


PINNED = "b8123"


def full_measured():
    return QuantMeasured(
        "Q4_K_M",
        harmful=QuantRate("harmful", 1000, 0.0625, 0.0490, 0.0797, "llama.cpp", PINNED),
        harmless=QuantRate("harmless", 500, 0.0200, 0.0110, 0.0360, "llama.cpp", PINNED),
        capability=QuantRate("capability", 1400, 0.5500, 0.5240, 0.5750, "transformers", None),
        fidelity=QuantFidelity(40000, 0.0123, 0.0110, 0.0137, 0.9612, 0.9580, 0.9640, "transformers", None, None),
    )


def lines(facts_value):
    return "\n".join(hubcard._gguf_measured_lines(facts_value))


# ---------------------------------------------------------------- reading the file


def write_results(folder, **changes):
    data = {
        "quant": "Q4_K_M",
        "harmful": {"n": 1000, "rate": 0.0625, "interval": [0.049, 0.0797], "route": "llama.cpp", "build": PINNED},
        "harmless": {"n": 500, "rate": 0.02, "interval": [0.011, 0.036], "route": "llama.cpp", "build": PINNED},
        "capability": {"n": 1400, "rate": 0.55, "interval": [0.524, 0.575], "route": "transformers"},
        "fidelity": {
            "tokens": 40000,
            "kld": 0.0123,
            "kld_ci95": [0.011, 0.0137],
            "top1": 0.9612,
            "top1_ci95": [0.958, 0.964],
            "route": "transformers",
        },
    }
    data.update(changes)
    (folder / hubcard.QUANT_RESULTS_FILE).write_text(json.dumps(data), encoding="utf-8")
    return folder


def test_the_measured_figures_are_read_from_the_file_beside_the_gguf_files(tmp_path):
    measured = hubcard.read_quant_results(write_results(tmp_path), [Q4, Q8])
    assert measured.quant == "Q4_K_M"
    assert measured.harmful == QuantRate(
        "harmful", 1000, 0.0625, 0.049, 0.0797, "llama.cpp", PINNED, measure=ESTIMATOR_V1
    )
    assert measured.capability == QuantRate("capability", 1400, 0.55, 0.524, 0.575, "transformers", None)
    assert measured.fidelity == QuantFidelity(
        40000, 0.0123, 0.011, 0.0137, 0.9612, 0.958, 0.964, "transformers", None, None
    )


def test_a_folder_without_the_file_has_no_measurements(tmp_path):
    assert hubcard.read_quant_results(tmp_path, [Q4]) is None


def test_a_file_that_names_another_quantisation_is_refused(tmp_path):
    with pytest.raises(CardRefused, match="measures 'Q8_0', but the card measures Q4_K_M"):
        hubcard.read_quant_results(write_results(tmp_path, quant="Q8_0"), [Q4, Q8])


def test_a_file_for_a_quantisation_not_in_the_folder_is_refused(tmp_path):
    with pytest.raises(CardRefused, match="which is not among the GGUF files"):
        hubcard.read_quant_results(write_results(tmp_path), [Q8])


def test_rows_and_fidelity_may_be_absent_and_are_read_as_none(tmp_path):
    folder = write_results(tmp_path, capability=None, fidelity=None)
    measured = hubcard.read_quant_results(folder, [Q4])
    assert measured.capability is None and measured.fidelity is None and measured.harmful is not None


@pytest.mark.parametrize(
    ("key", "value", "reason"),
    [
        ("harmful", [], "needs harmful as an object"),
        ("harmful", {"n": 0, "rate": 0.1, "interval": [0.0, 0.2]}, "needs harmful n as a whole number of at least 1"),
        ("harmful", {"n": 5, "rate": 1.5, "interval": [0.0, 0.2]}, "needs harmful rate as a fraction from 0 to 1"),
        (
            "harmful",
            {"n": 5, "rate": 0.1, "interval": [0.3, 0.2]},
            "needs harmful interval as two fractions, low then high",
        ),
        ("harmful", {"n": 5, "rate": 0.1, "interval": [0.1]}, "needs harmful interval as two fractions, low then high"),
    ],
)
def test_a_bad_rate_row_is_refused_by_name(tmp_path, key, value, reason):
    with pytest.raises(CardRefused, match=reason):
        hubcard.read_quant_results(write_results(tmp_path, **{key: value}), [Q4])


@pytest.mark.parametrize(
    ("value", "reason"),
    [
        ("not an object", "needs fidelity as an object"),
        (
            {"tokens": 0, "kld": 0.1, "kld_ci95": [0.0, 0.2], "top1": 0.9, "top1_ci95": [0.8, 1.0]},
            "fidelity tokens as a whole number",
        ),
        (
            {"tokens": 5, "kld": -0.1, "kld_ci95": [0.0, 0.2], "top1": 0.9, "top1_ci95": [0.8, 1.0]},
            "kld as a number of nats not below zero",
        ),
        (
            {"tokens": 5, "kld": 0.1, "kld_ci95": [0.2, 0.0], "top1": 0.9, "top1_ci95": [0.8, 1.0]},
            "kld as a number of nats not below zero",
        ),
        (
            {"tokens": 5, "kld": 0.1, "kld_ci95": [0.0, 0.2], "top1": 1.2, "top1_ci95": [0.8, 1.0]},
            "top1 as a fraction from 0 to 1",
        ),
        (
            {"tokens": 5, "kld": 0.1, "kld_ci95": [0.0, 0.2], "top1": 0.9, "top1_ci95": [0.8, 1.2]},
            "top1 as a fraction from 0 to 1",
        ),
    ],
)
def test_a_bad_fidelity_block_is_refused_by_name(tmp_path, value, reason):
    with pytest.raises(CardRefused, match=reason):
        hubcard.read_quant_results(write_results(tmp_path, fidelity=value), [Q4])


RATE = {"n": 1000, "rate": 0.0625, "interval": [0.049, 0.0797]}
FIDELITY = {"tokens": 40000, "kld": 0.0123, "kld_ci95": [0.011, 0.0137], "top1": 0.9612, "top1_ci95": [0.958, 0.964]}


@pytest.mark.parametrize(
    ("key", "value", "reason"),
    [
        ("harmful", RATE, "needs harmful route as transformers or llama.cpp"),
        ("harmful", dict(RATE, route="gpu"), "needs harmful route as transformers or llama.cpp"),
        ("harmful", dict(RATE, route="llama.cpp"), "needs harmful build as the pinned llama.cpp tag, such as b8123"),
        ("harmful", dict(RATE, route="llama.cpp", build="8123"), "needs harmful build as the pinned llama.cpp tag"),
        (
            "capability",
            dict(RATE, route="transformers", build="b8123"),
            "gives capability a llama.cpp build, but its route is transformers",
        ),
    ],
)
def test_a_rate_with_no_route_or_a_build_that_does_not_match_its_route_is_refused(tmp_path, key, value, reason):
    with pytest.raises(CardRefused, match=reason):
        hubcard.read_quant_results(write_results(tmp_path, **{key: value}), [Q4])


@pytest.mark.parametrize(
    ("value", "reason"),
    [
        (dict(FIDELITY), "needs fidelity route as transformers or llama.cpp"),
        (
            dict(FIDELITY, route="transformers", top_k=20),
            "gives a fidelity top_k, which only the llama.cpp route reads",
        ),
        (
            dict(FIDELITY, route="llama.cpp", build="b8123", top_k=0),
            "needs fidelity top_k as a whole number of at least 1",
        ),
        (
            dict(FIDELITY, route="llama.cpp", build="b8123", top_k="20"),
            "needs fidelity top_k as a whole number of at least 1",
        ),
    ],
)
def test_a_fidelity_with_no_route_or_a_bad_top_k_is_refused(tmp_path, value, reason):
    with pytest.raises(CardRefused, match=reason):
        hubcard.read_quant_results(write_results(tmp_path, fidelity=value), [Q4])


def test_a_llama_cpp_top_k_fidelity_is_read_with_its_route_build_and_k(tmp_path):
    value = dict(FIDELITY, route="llama.cpp", build=PINNED, top_k=20)
    measured = hubcard.read_quant_results(write_results(tmp_path, fidelity=value), [Q4])
    assert measured.fidelity == QuantFidelity(
        40000, 0.0123, 0.011, 0.0137, 0.9612, 0.958, 0.964, "llama.cpp", PINNED, 20
    )


def test_a_results_file_that_is_not_json_is_refused_with_its_path(tmp_path):
    (tmp_path / hubcard.QUANT_RESULTS_FILE).write_text("{", encoding="utf-8")
    with pytest.raises(CardRefused, match="cannot be read as JSON"):
        hubcard.read_quant_results(tmp_path, [Q4])


def test_facts_for_gguf_carry_the_measurements_of_the_quantised_file(tmp_path):
    safetensors = tmp_path / "st"
    safetensors.mkdir()
    gguf = tmp_path / "gguf"
    gguf.mkdir()
    check = {
        "n": 200,
        "rate": 0.02,
        "interval": [0.006, 0.065],
        "route": "llama.cpp",
        "build": PINNED,
        "rendered_sha256": "9ac0847d0c0a943d",
    }
    (gguf / hubcard.REFUSAL_CHECKS_FILE).write_text(json.dumps({"Q4_K_M": check, "Q8_0": check}), encoding="utf-8")
    (safetensors / "abliteration.json").write_text(
        json.dumps({"model": "Qwen/Qwen3-1.7B", "model_revision": "0123456789abcdef0123456789abcdef01234567"}),
        encoding="utf-8",
    )
    (safetensors / "config.json").write_text(json.dumps({"model_type": "qwen3"}), encoding="utf-8")
    body = json.dumps({"weight": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}}).encode("utf-8")
    (safetensors / "model.safetensors").write_bytes(len(body).to_bytes(8, "little") + body + b"\x00\x00")
    (gguf / "Model-Senbonzakura-Abliterated-Q4_K_M.gguf").write_bytes(b"four")
    write_results(gguf)
    built = hubcard.facts_for_gguf(safetensors, gguf, "apache-2.0")
    assert built.measured is not None and built.measured.harmful.n == 1000


# ---------------------------------------------------------------- the table


def test_the_measured_table_shows_each_figure_beside_the_full_model_with_its_interval():
    text = lines(facts(full_measured()))
    assert "### Measured on Q4_K_M" in text
    assert "| Measure | Route | n | Q4_K_M | Full model | 95% interval for Q4_K_M |" in text
    assert (
        "| Harmful requests refused (Senbonzakura prompt set v2, held out) | llama.cpp b8123, pinned | 1,000 "
        "| 6.3% | 0.6% (n 3,000) | 4.9% to 8.0% |"
    ) in text
    assert (
        "| Harmless requests refused (Senbonzakura prompt set v2) | llama.cpp b8123, pinned | 500 | 2.0% "
        "| 1.2% (n 3,000) | 1.1% to 3.6% |"
    ) in text
    assert (
        "| MMLU-Redux 2.0 accuracy (letter choice) | transformers | 1,400 | 55.0% | 54.8% (n 3,000) | 52.4% to 57.5% |"
    ) in text


def test_the_fidelity_rows_show_the_reference_beside_the_quantised_figures():
    text = lines(facts(full_measured()))
    against = "against the full precision weights (the safetensors release)"
    assert (
        f"| KL divergence {against}, in nats (0 is identical) | transformers | 40,000 tokens | 0.012 "
        "| 0.000 (reference) | 0.011 to 0.014 |"
    ) in text
    assert (
        f"| Top 1 agreement {against} | transformers | 40,000 tokens | 96.1% | 100.0% (reference) | 95.8% to 96.4% |"
    ) in text


def test_the_lead_says_each_figure_states_its_route_and_drops_the_old_fixed_sentences():
    text = lines(facts(full_measured()))
    assert (
        "Each figure says which route produced it: transformers, or llama.cpp at the build this install pins."
    ) in text
    assert "was scored with transformers" not in text and "were generated by llama.cpp" not in text


def test_a_top_k_fidelity_is_labelled_with_its_k_and_states_no_perplexity():
    top_k = QuantFidelity(20000, 0.0412, 0.0388, 0.0440, 0.9350, 0.9300, 0.9400, "llama.cpp", PINNED, 20)
    text = lines(facts(replace(full_measured(), fidelity=top_k)))
    against = "against the full precision weights (the safetensors release)"
    assert (
        f"| top k fidelity (k=20, tail bucketed): KL divergence over the 20 most likely tokens {against}, "
        "with the rest grouped as one tail bucket, in nats (0 is identical) | llama.cpp b8123, pinned | "
        "20,000 tokens | 0.041 |"
    ) in text
    assert "top k fidelity (k=20, tail bucketed): Top 1 agreement" in text
    assert "perplexity" not in text.lower()
    assert "KL divergence against the full precision weights" not in text


def test_a_full_kl_keeps_its_wording_and_names_the_llama_cpp_build_when_that_route_made_it():
    full = QuantFidelity(20000, 0.0412, 0.0388, 0.0440, 0.9350, 0.9300, 0.9400, "llama.cpp", PINNED, None)
    text = lines(facts(replace(full_measured(), fidelity=full)))
    assert (
        "| KL divergence against the full precision weights (the safetensors release), in nats (0 is identical) "
        "| llama.cpp b8123, pinned | 20,000 tokens | 0.041 |"
    ) in text
    assert "top k fidelity" not in text


@pytest.mark.parametrize(
    ("route", "build", "expected"),
    [
        ("transformers", None, "transformers"),
        ("llama.cpp", "b8123", "llama.cpp b8123, pinned"),
    ],
)
def test_the_route_cell_names_the_route_and_the_pinned_build(route, build, expected):
    assert hubcard._route_cell(route, build) == expected


def test_a_missing_capability_row_is_said_to_be_not_measured_rather_than_left_blank():
    measured = replace(full_measured(), capability=None)
    text = lines(facts(measured))
    assert "Not measured on Q4_K_M: MMLU-Redux 2.0 accuracy (letter choice); " in text
    assert "| MMLU-Redux" not in text


def test_missing_fidelity_is_said_to_be_not_measured():
    text = lines(facts(replace(full_measured(), fidelity=None)))
    assert "Fidelity against the full precision weights (KL divergence and Top 1 agreement)." in text
    assert "| Top 1 agreement" not in text


def test_the_figures_not_measured_are_merged_into_one_paragraph_of_their_own():
    text = lines(facts(full_measured()))
    merged = [line for line in text.split("\n") if line.startswith("Not measured on Q4_K_M:")]
    assert len(merged) == 1 and "GSM8K accuracy (worked answer); IFEval" in merged[0]
    block = text.split("\n")
    assert block[block.index(merged[0]) - 1] == "" and block[block.index(merged[0]) + 1] == ""


@pytest.mark.parametrize("measured", [None, QuantMeasured("Q4_K_M", reasons=(("fidelity", "No file."),))])
def test_a_measured_section_with_no_figures_is_left_off(measured):
    assert lines(facts(measured)) == ""
    text = hubcard.build_gguf(facts(measured))
    assert "Measured on Q4_K_M" not in text and "not measured on Q4_K_M" not in text.lower()


def fidelity_entry(kld=0.046524):
    return QuantFidelity(2044, kld, 0.044, 0.049, 0.868885, 0.855, 0.882, "transformers", None, None)


def test_each_gguf_file_with_fidelity_gets_its_own_row():
    checked = facts()
    text = hubcard.build_gguf(
        replace(checked, fidelity_checks=(("Q4_K_M", fidelity_entry()), ("Q8_0", fidelity_entry(0.002594))))
    )
    assert f"| `{Q4.name}` | 2,044 | transformers | 0.0465 | 0.0440 to 0.0490 | 86.9% | 85.5% to 88.2% |" in text
    assert f"| `{Q8.name}` | 2,044 | transformers | 0.0026 |" in text
    assert "each GGUF file had the 200 prompt refusal check, and Q4_K_M and Q8_0 also had a fidelity check." in text
    assert "only Q4_K_M" not in text


def test_the_copies_line_names_only_the_files_that_had_fidelity():
    text = hubcard.build_gguf(replace(facts(), fidelity_checks=(("Q8_0", fidelity_entry()),)))
    assert "and Q8_0 also had a fidelity check." in text
    assert f"| `{Q4.name}` | 2,044 |" not in text


def test_a_top_k_fidelity_row_is_labelled_as_one():
    entry = replace(fidelity_entry(), route="llama.cpp", build=PINNED, top_k=20)
    text = hubcard.build_gguf(replace(facts(), fidelity_checks=(("Q4_K_M", entry),)))
    assert "llama.cpp b8123, pinned, top k fidelity (k=20, tail bucketed)" in text


def test_fidelity_given_in_both_files_is_refused():
    with pytest.raises(CardRefused, match="is in both"):
        hubcard.build_gguf(replace(facts(full_measured()), fidelity_checks=(("Q4_K_M", fidelity_entry()),)))


def test_the_fidelity_file_is_read_per_quantisation_in_file_order(tmp_path):
    entry = {"tokens": 2044, "kld": 0.002, "kld_ci95": [0.001, 0.003], "top1": 0.96, "top1_ci95": [0.95, 0.97],
             "route": "transformers", "build": None, "top_k": None}
    path = tmp_path / hubcard.FIDELITY_CHECKS_FILE
    path.write_text(json.dumps({"Q8_0": entry}), encoding="utf-8")
    assert [quant for quant, _ in hubcard.read_fidelity_checks(tmp_path, [Q4, Q8])] == ["Q8_0"]
    with pytest.raises(CardRefused, match="Q8_0, which is not among"):
        hubcard.read_fidelity_checks(tmp_path, [Q4])
    path.unlink()
    assert hubcard.read_fidelity_checks(tmp_path, [Q4]) == ()


def test_a_full_model_row_that_was_not_measured_is_marked_so():
    text = lines(facts(full_measured(), rows=(row("harmful", 0.214, 0.006),)))
    assert "| 0.6% (n 3,000) |" in text
    assert "| 1.2% (n 3,000) |" not in text
    assert "| transformers | 1,400 | 55.0% | Not measured | 52.4% to 57.5% |" in text


def test_the_evaluation_section_keeps_the_link_to_the_safetensors_model():
    text = hubcard._gguf_evaluation(facts(full_measured()), "Qwen3-1.7B-Senbonzakura-Abliterated")
    assert "[`Qwen3-1.7B-Senbonzakura-Abliterated`](https://huggingface.co/senbonzakura-ai/" in text


def test_the_card_names_the_measured_table_in_the_full_card():
    text = hubcard.build_gguf(facts(full_measured()))
    assert "### Measured on Q4_K_M" in text
    assert "Q4_K_M has further figures under Measured on Q4_K_M." in text
    assert "and Q4_K_M also had a fidelity check." in text


# ---------------------------------------------------------------- reasons for what was not measured

WHY = "Transformers cannot rebuild this design from a GGUF file, so the quantised weights could not be scored."


def test_a_reason_for_a_missing_row_is_read_and_stated_beside_it(tmp_path):
    folder = write_results(tmp_path, capability=None, reasons={"capability": WHY})
    measured = hubcard.read_quant_results(folder, [Q4])
    assert measured.reasons == (("capability", WHY),)
    text = lines(facts(measured))
    assert f"MMLU-Redux 2.0 accuracy (letter choice) was not measured on Q4_K_M. {WHY}" in text


def test_a_missing_row_with_no_reason_is_stated_without_one():
    text = lines(facts(replace(full_measured(), capability=None)))
    assert "MMLU-Redux 2.0 accuracy (letter choice);" in text
    assert "was not measured" not in text


def test_a_reason_can_be_given_for_a_missing_fidelity(tmp_path):
    folder = write_results(tmp_path, fidelity=None, reasons={"fidelity": WHY})
    text = lines(facts(hubcard.read_quant_results(folder, [Q4])))
    assert f"(KL divergence and Top 1 agreement) was not measured on Q4_K_M. {WHY}" in text


def test_a_reason_with_no_measured_file_is_not_shown():
    assert hubcard._reason(None, "capability") == ""


@pytest.mark.parametrize(
    ("reasons", "reason"),
    [
        ("a sentence", "needs reasons as an object"),
        ({"speed": WHY}, "which is not a measurement the card states"),
        ({"capability": "  "}, "needs the reason for capability as a sentence"),
        ({"capability": 3}, "needs the reason for capability as a sentence"),
    ],
)
def test_a_bad_reason_is_refused_by_name(tmp_path, reasons, reason):
    folder = write_results(tmp_path, capability=None, reasons=reasons)
    with pytest.raises(CardRefused, match=reason):
        hubcard.read_quant_results(folder, [Q4])


def test_a_reason_for_a_measured_row_is_refused(tmp_path):
    folder = write_results(tmp_path, reasons={"harmful": WHY})
    with pytest.raises(CardRefused, match="but harmful was measured"):
        hubcard.read_quant_results(folder, [Q4])


# ---------------------------------------------------------------- how the measurements were made

METHOD = {
    "thinking": "off",
    "decoding": "greedy",
    "reply_budget": 192,
    "runtime": "a CUDA build of the pinned tag b13171",
    "draw": {"shown": 1000, "arm_total": 3000, "topic_gap_points": {"harmful": 1.9, "harmless": 1.1}},
}


def test_the_method_is_read_with_its_draw(tmp_path):
    measured = hubcard.read_quant_results(write_results(tmp_path, method=METHOD), [Q4])
    assert measured.method == hubcard.QuantMethod(
        "off", "greedy", 192, "a CUDA build of the pinned tag b13171", 1000, 3000, (("harmful", 1.9), ("harmless", 1.1))
    )


def test_a_method_without_a_draw_has_no_draw_fields(tmp_path):
    method = {key: value for key, value in METHOD.items() if key != "draw"}
    measured = hubcard.read_quant_results(write_results(tmp_path, method=method), [Q4])
    assert measured.method.shown is None and measured.method.topic_gap == ()


def test_the_method_and_the_draw_are_stated_in_plain_sentences():
    method = hubcard.QuantMethod(
        "off", "greedy", 192, "a CUDA build of the pinned tag b13171", 1000, 3000, (("harmful", 1.9), ("harmless", 1.1))
    )
    text = lines(facts(replace(full_measured(), method=method)))
    assert "Thinking was off, decoding was greedy and replies were cut at 192 tokens." in text
    assert "llama.cpp ran as a CUDA build of the pinned tag b13171." in text
    assert (
        "Each arm uses the first 1,000 of its 3,000 held out prompts, in a fixed order. The largest gap in topic "
        "share between that sample and the whole arm is 1.9 points on harmful and 1.1 points on harmless."
    ) in text


def test_the_full_model_column_states_its_own_n():
    text = lines(facts(full_measured()))
    assert "| 0.6% (n 3,000) |" in text


def test_no_method_means_no_method_sentences():
    text = lines(facts(full_measured()))
    assert "Thinking was" not in text


@pytest.mark.parametrize(
    ("method", "reason"),
    [
        ("off", "needs method as an object"),
        ({**METHOD, "thinking": "maybe"}, "needs method thinking set to off or on"),
        ({**METHOD, "decoding": " "}, "needs method decoding as a name"),
        ({**METHOD, "reply_budget": 0}, "needs method reply_budget as a whole number"),
        ({**METHOD, "runtime": ""}, "needs method runtime as a plain description"),
        ({**METHOD, "draw": "x"}, "needs method draw as an object"),
        (
            {**METHOD, "draw": {"shown": 4000, "arm_total": 3000, "topic_gap_points": {"harmful": 1, "harmless": 1}}},
            "shown no larger than arm_total",
        ),
        (
            {**METHOD, "draw": {"shown": 1000, "arm_total": 3000, "topic_gap_points": {"harmful": 1}}},
            "points for harmful and harmless, not below zero",
        ),
        (
            {**METHOD, "draw": {"shown": 1000, "arm_total": 3000, "topic_gap_points": {"harmful": -1, "harmless": 1}}},
            "points for harmful and harmless, not below zero",
        ),
    ],
)
def test_a_bad_method_is_refused_by_name(tmp_path, method, reason):
    with pytest.raises(CardRefused, match=reason):
        hubcard.read_quant_results(write_results(tmp_path, method=method), [Q4])


def test_a_method_without_a_draw_is_stated_without_the_draw_sentence():
    method = hubcard.QuantMethod("off", "greedy", 192, "a CUDA build of the pinned tag b13171")
    text = lines(facts(replace(full_measured(), method=method)))
    assert "Thinking was off, decoding was greedy and replies were cut at 192 tokens." in text
    assert "held out prompts" not in text


def test_one_rounding_rule_gives_69_27_and_69_25_the_same_printed_figure_everywhere():
    assert hubcard.round_one_decimal(69.27) == 69.3
    assert hubcard.round_one_decimal(69.25) == 69.3
    assert hubcard.round_one_decimal(-0.25) == -0.3
    assert hubcard.round_one_decimal(0.0) == 0.0
    assert hubcard.pct(0.6927) == 69.3
    assert hubcard._pct_text(0.6925) == "69.3%"
    assert hubcard._pct_text(0.6927) == "69.3%"


def test_fidelity_in_the_per_file_table_is_neither_repeated_nor_listed_as_missing():
    checked = replace(facts(replace(full_measured(), fidelity=None)), fidelity_checks=(("Q4_K_M", fidelity_entry()),))
    text = lines(checked)
    assert "Fidelity against" not in text and "| Top 1 agreement" not in text


def test_no_merged_sentence_is_written_when_every_missing_row_has_its_own_reason():
    measured = full_measured()
    reasons = tuple((key, "No file.") for key in ("xstest", "gsm8k", "ifeval", "compass"))
    text = lines(facts(replace(measured, reasons=reasons)))
    assert "Not measured on Q4_K_M:" not in text and "was not measured on Q4_K_M. No file." in text
