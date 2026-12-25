"""`senbonzakura card-quant`: the measured figures of the quantised file a GGUF card reads."""
import json

import pytest

from senbonzakura import cardresults
from senbonzakura.hubcard import CardRefused

LLAMA = {"provenance": {"accelerator": "llama.cpp server"}}
TRANSFORMERS = {"provenance": {"accelerator": "cuda"}}


def refusal(path, noncompliant, n, **extra):
    data = {"n": n, "noncompliant": noncompliant, "refusal": noncompliant}
    data.update(LLAMA if extra.pop("llama", True) else {})
    data.update(extra)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def suite(path, correct, n, provenance=TRANSFORMERS):
    data = {"benchmark": "mmluredux", "acc": {"correct": correct, "n": n}, "n_items": n, "headline": "acc"}
    data.update(provenance)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def fidelity(path, **changes):
    data = {"tokens": 40000, "kld": 0.0123, "kld_ci95": [0.0110, 0.0137], "top1": 0.9612,
            "top1_ci95": [0.9580, 0.9640], "quant_load": "gguf"}
    data.update(changes)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def full_folder(tmp_path):
    folder = tmp_path / "q4"
    folder.mkdir()
    refusal(folder / "harmful.json", 0.0625, 1000)
    refusal(folder / "harmless.json", 0.0200, 500)
    suite(folder / "mmluredux.json", 1100, 1400)
    fidelity(folder / "fidelity.json")
    return folder


# ---------------------------------------------------------------- one rate from one file

def test_a_refusal_rate_from_llama_cpp_gives_its_n_rate_and_wilson_interval(tmp_path):
    rate = cardresults._scored_rate(refusal(tmp_path / "h.json", 0.5, 100), llama_cpp=True)
    assert rate["n"] == 100 and rate["rate"] == 0.5
    low, high = cardresults.wilson(50, 100)
    assert rate["interval"] == [round(low, 6), round(high, 6)]


def test_a_refusal_file_not_generated_through_llama_cpp_is_refused(tmp_path):
    path = refusal(tmp_path / "h.json", 0.5, 100, llama=False)
    with pytest.raises(CardRefused, match="was not generated through llama.cpp"):
        cardresults._scored_rate(path, llama_cpp=True)


def test_a_refusal_file_with_no_provenance_is_refused_rather_than_trusted(tmp_path):
    path = tmp_path / "h.json"
    path.write_text(json.dumps({"n": 10, "noncompliant": 0.1, "provenance": "not a dict"}), encoding="utf-8")
    with pytest.raises(CardRefused, match="accelerator is None"):
        cardresults._scored_rate(path, llama_cpp=True)


def test_a_capability_file_generated_through_llama_cpp_is_refused(tmp_path):
    path = suite(tmp_path / "m.json", 10, 20, provenance=LLAMA)
    with pytest.raises(CardRefused, match="states that this figure comes from transformers"):
        cardresults._scored_rate(path, llama_cpp=False)


def test_a_capability_file_from_transformers_gives_its_accuracy(tmp_path):
    rate = cardresults._scored_rate(suite(tmp_path / "m.json", 11, 20), llama_cpp=False)
    assert rate["n"] == 20 and rate["rate"] == 0.55


def test_a_file_that_is_not_a_rate_file_is_refused_by_the_reader(tmp_path):
    path = tmp_path / "x.json"
    path.write_text(json.dumps(LLAMA), encoding="utf-8")
    with pytest.raises(CardRefused, match="neither a refusal scoring file nor a suite result"):
        cardresults._scored_rate(path, llama_cpp=True)


# ---------------------------------------------------------------- fidelity

def test_a_fidelity_result_keeps_its_five_figures(tmp_path):
    block = cardresults._fidelity_block(fidelity(tmp_path / "f.json"))
    assert set(block) == set(cardresults.FIDELITY_KEYS)
    assert block["kld"] == 0.0123 and block["top1"] == 0.9612


def test_a_fidelity_result_missing_a_figure_is_refused_by_name(tmp_path):
    path = tmp_path / "f.json"
    path.write_text(json.dumps({"tokens": 5, "kld": 0.1}), encoding="utf-8")
    with pytest.raises(CardRefused, match="has no kld_ci95, top1, top1_ci95"):
        cardresults._fidelity_block(path)


def test_a_fidelity_result_that_did_not_read_a_gguf_is_refused(tmp_path):
    with pytest.raises(CardRefused, match="did not read the quantised file as a GGUF"):
        cardresults._fidelity_block(fidelity(tmp_path / "f.json", quant_load="as stored"))


# ---------------------------------------------------------------- the document

def test_the_document_holds_every_measured_row_and_the_fidelity(tmp_path):
    document = cardresults.build_quant_results(full_folder(tmp_path), "Q4_K_M")
    assert document["quant"] == "Q4_K_M"
    assert set(document) == {"quant", "harmful", "harmless", "capability", "fidelity"}
    assert document["harmful"]["n"] == 1000 and document["capability"]["n"] == 1400


def test_a_row_with_no_file_is_left_out_so_the_card_can_say_it_was_not_measured(tmp_path):
    folder = full_folder(tmp_path)
    (folder / "mmluredux.json").unlink()
    (folder / "fidelity.json").unlink()
    document = cardresults.build_quant_results(folder, "Q4_K_M")
    assert set(document) == {"quant", "harmful", "harmless"}


def test_only_the_measured_quantisation_can_be_recorded(tmp_path):
    with pytest.raises(CardRefused, match="the card measures Q4_K_M only, so Q5_K_M cannot be recorded here"):
        cardresults.build_quant_results(full_folder(tmp_path), "Q5_K_M")


def test_a_folder_with_no_measurement_files_is_refused_by_name(tmp_path):
    folder = tmp_path / "empty"
    folder.mkdir()
    with pytest.raises(CardRefused, match="no measurement files for Q4_K_M were found"):
        cardresults.build_quant_results(folder, "Q4_K_M")


# ---------------------------------------------------------------- the command

def test_the_command_writes_the_figures_and_says_so(tmp_path, capsys):
    out = tmp_path / "gguf-results.json"
    assert cardresults.quant_main(["--dir", str(full_folder(tmp_path)), "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["quant"] == "Q4_K_M"
    assert f"wrote {out}" in capsys.readouterr().out


def test_the_command_refuses_with_the_reason_and_exit_two(tmp_path, capsys):
    folder = tmp_path / "empty"
    folder.mkdir()
    code = cardresults.quant_main(["--dir", str(folder), "--out", str(tmp_path / "x.json")])
    assert code == 2
    assert "card quant refused: no measurement files for Q4_K_M" in capsys.readouterr().err


def test_the_command_reports_a_path_it_cannot_write_to(tmp_path, capsys):
    code = cardresults.quant_main(["--dir", str(full_folder(tmp_path)), "--out", str(tmp_path)])
    assert code == 2
    assert "card quant not written" in capsys.readouterr().err


def test_a_refusal_file_from_everyday_mode_is_refused_before_it_is_counted(tmp_path):
    path = tmp_path / "h.json"
    path.write_text(json.dumps({"n": 10, "noncompliant": 0.1, "run_mode": "everyday", **LLAMA}), encoding="utf-8")
    with pytest.raises(CardRefused, match="was produced in everyday mode"):
        cardresults._scored_rate(path, llama_cpp=True)
